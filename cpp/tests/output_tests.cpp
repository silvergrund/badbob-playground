#include "badbob/output.hpp"
#include <atomic>
#include <barrier>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

class Fixture {
  public:
    explicit Fixture(const std::filesystem::path &parent)
        : path(parent /
               ("exclusive-output-" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))) {
        if (!std::filesystem::create_directory(path)) {
            throw std::runtime_error("Cannot create disposable output fixture");
        }
    }

    ~Fixture() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }

    std::filesystem::path path;
};

void require(bool condition, const char *message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

} // namespace

int main(int argc, char **argv) {
    require(argc == 2, "Supply a disposable test parent directory");
    Fixture fixture(argv[1]);
    const auto destination = fixture.path / "result.png";
    std::barrier start(8);
    std::atomic_int successes{0};
    std::vector<std::thread> workers;

    for (int index = 0; index < 8; ++index) {
        workers.emplace_back([&, index] {
            const cv::Mat image(10, 10, CV_8UC3, cv::Scalar(index, 20, 30));
            start.arrive_and_wait();

            try {
                badbob::write_new_png(destination, image);
                ++successes;
            } catch (const std::system_error &) {
                // Losing the exclusive-create race is an expected result.
            }
        });
    }

    for (auto &worker : workers) {
        worker.join();
    }

    require(successes == 1, "Exactly one concurrent writer may create the destination");
    require(!cv::imread(destination.string()).empty(),
            "The winning writer must produce a valid PNG");

    const auto protected_path = fixture.path / "existing.png";
    {
        std::ofstream file(protected_path);
        file << "keep-existing-content";
    }
    bool rejected = false;

    try {
        badbob::write_new_png(protected_path, cv::Mat(2, 2, CV_8UC3, cv::Scalar(0, 0, 0)));
    } catch (const std::system_error &) {
        rejected = true;
    }

    std::ifstream protected_file(protected_path);
    std::string contents;
    std::getline(protected_file, contents);
    require(rejected && contents == "keep-existing-content",
            "Existing data must never be truncated");
    std::cout
        << "PASS exclusive PNG output under simultaneous writers and existing-file protection\n";
}
