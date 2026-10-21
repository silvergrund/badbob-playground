#include "badbob/runner.hpp"
#include <chrono>
#include <condition_variable>
#include <iostream>
#include <mutex>
#include <stdexcept>
using namespace std::chrono_literals;

namespace {

struct State {
    std::mutex mutex;
    std::condition_variable changed;
    bool infer = false, release = false;
    int active = 0;
};

class Source final : public badbob::FrameSource {
  public:
    explicit Source(State &state) : state_(state) {
        ++state_.active;
    }

    ~Source() override {
        --state_.active;
    }

    cv::Mat next() override {
        return cv::Mat(2, 2, CV_8UC3, cv::Scalar(7, 8, 9));
    }

  private:
    State &state_;
};

class SlowDetector final : public badbob::Detector {
  public:
    explicit SlowDetector(State &state) : state_(state) {}

    std::vector<badbob::Detection> detect(const cv::Mat &) override {
        std::unique_lock lock(state_.mutex);
        state_.infer = true;
        state_.changed.notify_all();
        if (!state_.changed.wait_for(lock, 2s, [&] {
                return state_.release;
            })) {
            throw std::runtime_error("Test release timed out");
        }
        return {{{0, 0, 1, 1}, 0, .9F}};
    }

  private:
    State &state_;
};

void require(bool value, const char *message) {
    if (!value) {
        throw std::runtime_error(message);
    }
}

} // namespace

int main() {
    State state;
    auto runner = std::make_unique<badbob::Runner>(
        [&] {
            return std::make_unique<Source>(state);
        },
        [&] {
            return std::make_unique<SlowDetector>(state);
        });
    {
        std::unique_lock lock(state.mutex);
        require(state.changed.wait_for(lock, 2s,
                                       [&] {
                                           return state.infer;
                                       }),
                "Worker never reached inference");
        require(!runner->take(), "Partial frames must not be published before inference finishes");
        state.release = true;
        state.changed.notify_all();
    }
    std::optional<badbob::CompletedFrame> result;
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (!result && std::chrono::steady_clock::now() < deadline) {
        result = runner->take();
        std::this_thread::yield();
    }
    require(result && result->image.at<cv::Vec3b>(0, 0)[0] == 7 && result->detections.size() == 1,
            "Image and prediction must arrive as one completed result");
    runner.reset();
    require(state.active == 0,
            "Stopping must join the worker and release capture before returning");
    int camera_opens = 0;
    badbob::Runner invalid(
        [&]() -> std::unique_ptr<badbob::FrameSource> {
            ++camera_opens;
            return {};
        },
        []() -> std::unique_ptr<badbob::Detector> {
            throw std::runtime_error("Unsupported test model");
        });
    result.reset();
    const auto error_deadline = std::chrono::steady_clock::now() + 2s;
    while (!result && std::chrono::steady_clock::now() < error_deadline) {
        result = invalid.take();
        std::this_thread::yield();
    }
    require(result && result->error == "Unsupported test model" && result->image.empty(),
            "Initialization failure must surface without a stale image");
    require(camera_opens == 0, "Invalid models must fail before acquiring the camera");
    int unexpected_camera_opens = 0;
    badbob::Runner missing_detector(
        [&]() -> std::unique_ptr<badbob::FrameSource> {
            ++unexpected_camera_opens;
            return {};
        },
        []() -> std::unique_ptr<badbob::Detector> {
            return {};
        });
    result.reset();
    const auto null_deadline = std::chrono::steady_clock::now() + 2s;
    while (!result && std::chrono::steady_clock::now() < null_deadline) {
        result = missing_detector.take();
        std::this_thread::yield();
    }
    require(result && !result->error.empty() && unexpected_camera_opens == 0,
            "Missing detector adapters must fail before acquiring the camera");
    std::cout << "PASS serial worker, completed frame pairing, model failure and "
                 "joined capture cleanup\n";
}
