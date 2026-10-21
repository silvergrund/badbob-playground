#include "badbob/opencv_detector.hpp"
#include "badbob/output.hpp"
#include "badbob/runner.hpp"
#include "badbob/window_events.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

struct Options {
    std::filesystem::path model, labels, image, output;
    std::optional<int> camera;
};

Options parse(int argc, char **argv) {
    std::map<std::string_view, std::string> values;

    for (int i = 1; i < argc; i += 2) {
        const std::string_view key = argv[i];

        if (key != "--model" && key != "--labels" && key != "--image" && key != "--output" &&
            key != "--camera") {
            throw std::invalid_argument("Unknown option");
        }

        if (i + 1 >= argc || !values.emplace(key, argv[i + 1]).second) {
            throw std::invalid_argument("Missing or duplicate option");
        }
    }

    Options result{
        values["--model"], values["--labels"], values["--image"], values["--output"], {}};

    if (values.contains("--camera")) {
        const auto &value = values.at("--camera");
        int index = -1;
        const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), index);

        if (error != std::errc{} || end != value.data() + value.size() || index < 0 ||
            index > 100) {
            throw std::invalid_argument("Camera index must be an integer from 0 to 100");
        }

        result.camera = index;
    }

    if (result.model.empty() || result.labels.empty() ||
        result.camera.has_value() == !result.image.empty()) {
        throw std::invalid_argument(
            "Specify --model, --labels and exactly one of --camera or --image");
    }

    if (result.camera && !result.output.empty()) {
        throw std::invalid_argument("--output is for --image only");
    }

    if (!result.camera &&
        (result.output.extension() != ".png" || std::filesystem::exists(result.output))) {
        throw std::invalid_argument("Offline --output must be a new .png file; "
                                    "existing files are never overwritten");
    }

    return result;
}

class Camera final : public badbob::FrameSource {
  public:
    explicit Camera(int index) {
        if (!capture_.open(index)) {
            throw std::runtime_error(
                "Cannot open camera; check permission, index and other applications");
        }
    }

    cv::Mat next() override {
        cv::Mat image;

        if (!capture_.read(image) || image.empty()) {
            throw std::runtime_error("Camera disconnected or frame acquisition failed");
        }

        return image;
    }

  private:
    cv::VideoCapture capture_; // RAII closes capture on the owning worker.
};

void annotate(cv::Mat &image, const std::vector<badbob::Detection> &detections,
              const std::vector<std::string> &labels) {
    const cv::Scalar cream(210, 239, 242), teal(157, 159, 70);

    for (const auto &item : detections) {
        const auto &b = item.box;
        const int x = static_cast<int>(b.x), y = static_cast<int>(b.y);
        const int right = std::min(image.cols - 1, static_cast<int>(std::ceil(b.x + b.width)));
        const int bottom = std::min(image.rows - 1, static_cast<int>(std::ceil(b.y + b.height)));
        cv::rectangle(image, {x, y}, {right, bottom}, teal, 2);
        const std::string label =
            labels.at(item.label) + " " + std::to_string(static_cast<int>(item.score * 100)) + "%";
        cv::putText(image, label, {x, std::max(16, y - 7)}, cv::FONT_HERSHEY_SIMPLEX, .55, cream, 1,
                    cv::LINE_AA);
    }
}

class Window {
  public:
    Window() {
        cv::namedWindow(name, cv::WINDOW_NORMAL);
    }

    ~Window() {
        try {
            cv::destroyWindow(name);
        } catch (...) {
        }
    }

    static constexpr auto name = "BadBob Playground / C++";
};

void run_image(const Options &options, const std::vector<std::string> &labels) {
    auto image = cv::imread(options.image.string(), cv::IMREAD_COLOR);

    if (image.empty()) {
        throw std::invalid_argument("Cannot decode input image");
    }

    badbob::OpenCVDetector detector(options.model, labels.size());
    const auto detections = detector.detect(image);
    annotate(image, detections, labels);

    badbob::write_new_png(options.output, image);

    std::cout << detections.size() << " detections; wrote " << options.output << '\n';
}

std::optional<double> read_window_property(badbob::WindowProperty property) {
    const int flag =
        property == badbob::WindowProperty::Autosize ? cv::WND_PROP_AUTOSIZE : cv::WND_PROP_VISIBLE;

    try {
        return cv::getWindowProperty(Window::name, flag);
    } catch (const cv::Exception &) {
        return std::nullopt;
    }
}

void show_result(badbob::CompletedFrame result, const std::vector<std::string> &labels) {
    if (!result.error.empty()) {
        throw std::runtime_error(result.error);
    }

    // Display the exact image that produced these detections.
    annotate(result.image, result.detections, labels);
    cv::imshow(Window::name, result.image);
}

void run_camera(const Options &options, const std::vector<std::string> &labels) {
    badbob::Runner runner(
        [index = *options.camera] {
            return std::make_unique<Camera>(index);
        },
        [model = options.model, count = labels.size()] {
            return std::make_unique<badbob::OpenCVDetector>(model, count);
        });

    Window window;
    badbob::WindowEvents events(read_window_property);

    if (!events.supports_close_detection()) {
        std::cerr << "This backend cannot report window closure. "
                     "Press Q or Escape while the window is open to stop.\n";
    }

    while (events.is_open(cv::waitKey(15))) {
        if (auto result = runner.take()) {
            show_result(std::move(*result), labels);
        }
    }
}

} // namespace

int main(int argc, char **argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << "badbob-camera --model detector.onnx --labels labels.txt "
                     "(--camera 0 | --image frame.png --output result.png)\n"
                     "Input: RGB float32 [1,3,640,640], letterbox 114, scale 1/255.\n"
                     "Output: float32 [1,4+C,N], center XYWH and class probabilities.\n";
        return 0;
    }

    try {
        const auto options = parse(argc, argv);
        const auto labels = badbob::read_labels(options.labels);

        if (options.camera) {
            run_camera(options, labels);
            return 0;
        }

        run_image(options, labels);
    } catch (const std::exception &error) {
        std::cerr << "BadBob: " << error.what()
                  << "\nRun with --help for the supported model contract.\n";
        return 1;
    }
}
