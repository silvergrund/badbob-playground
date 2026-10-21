#include "badbob/detection.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

void require(bool condition, std::string_view message) {
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

template <class F> void rejects(F action) {
    try {
        action();
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("Invalid detector input was accepted");
}

void geometry() {
    const auto t = badbob::letterbox({1280, 720});
    require(t.resized.width == 640 && t.resized.height == 360 && t.top == 140,
            "Letterbox must preserve aspect ratio");
    const auto b = badbob::unproject({160, 230, 320, 180}, t);
    require(b.x == 320 && b.y == 180 && b.width == 640 && b.height == 360,
            "Pixel boxes must map back exactly");
    const auto clipped = badbob::unproject({-100, -100, 1000, 1000}, t);
    require(clipped.x == 0 && clipped.y == 0 && clipped.width == 1280 && clipped.height == 720,
            "Clip before converting to display pixels");
    const auto odd = badbob::letterbox({333, 1000});
    require(odd.resized.width == 213 && odd.left == 213,
            "Odd padding uses actual rounded dimensions");
    const auto full = badbob::unproject({213, 0, 213, 640}, odd);
    require(std::abs(full.width - 333) < 1e-9 && full.height == 1000,
            "Undo rounded horizontal and vertical scales independently");
    rejects([] {
        (void)badbob::letterbox({0, 10});
    });
}

void probabilities_and_nms() {
    // Channel-major [1,6,3]: two overlapping class0 boxes; same region class1
    // survives.
    const std::vector<float> values{320, 322, 320, 320, 322, 320, 100, 100, 100,
                                    100, 100, 100, .9F, .8F, .1F, .1F, .2F, .95F};
    const auto boxes = badbob::decode(values, 2, 3, badbob::letterbox({640, 640}));
    require(boxes.size() == 2, "Suppress overlapping boxes within a class only");
    require(boxes[0].label == 1 && boxes[1].label == 0, "Sort deterministically by confidence");
    require(boxes[1].box.x == 270 && boxes[1].box.y == 270, "Decode center XYWH as top-left XYWH");
    auto invalid = values;
    invalid[12] = std::numeric_limits<float>::quiet_NaN();
    rejects([&] {
        (void)badbob::decode(invalid, 2, 3, badbob::letterbox({640, 640}));
    });
    invalid = values;
    invalid[12] = 1.1F;
    rejects([&] {
        (void)badbob::decode(invalid, 2, 3, badbob::letterbox({640, 640}));
    });
    rejects([&] {
        (void)badbob::decode(values, 1, 3, badbob::letterbox({640, 640}));
    });
    rejects([&] {
        (void)badbob::decode(values, 2, 3, badbob::letterbox({640, 640}), -1);
    });
    require(badbob::decode(values, 2, 3, badbob::letterbox({640, 640}), .99F).empty(),
            "Confidence threshold filters candidates");
}

} // namespace

int main() {
    try {
        geometry();
        probabilities_and_nms();
        std::cout << "PASS geometry, rounding, clipping, decoder, class-aware NMS, "
                     "malformed values\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
