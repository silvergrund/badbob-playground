#pragma once
#include "interfaces.hpp"
#include "latest_result.hpp"
#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <thread>

namespace badbob {

struct CompletedFrame {
    cv::Mat image;
    std::vector<Detection> detections;
    std::string error;
};

class Runner {
  public:
    using SourceFactory = std::function<std::unique_ptr<FrameSource>()>;
    using DetectorFactory = std::function<std::unique_ptr<Detector>()>;
    Runner(SourceFactory source, DetectorFactory detector);
    ~Runner();
    Runner(const Runner &) = delete;
    Runner &operator=(const Runner &) = delete;

    std::optional<CompletedFrame> take() {
        return result_.take();
    }

  private:
    void run(SourceFactory source, DetectorFactory detector) noexcept;

    // Declared before worker_: alive until after its explicit stop/join.
    std::atomic_bool stopped_{false};
    LatestResult<CompletedFrame> result_;
    std::thread worker_;
};

} // namespace badbob
