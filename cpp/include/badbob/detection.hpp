#pragma once
#include <cstddef>
#include <span>
#include <vector>

namespace badbob {

struct Size {
    int width;
    int height;
};

struct Box {
    double x;
    double y;
    double width;
    double height;
};

struct Detection {
    Box box;
    std::size_t label;
    float score;
};

struct Letterbox {
    Size original;
    Size resized;
    int left;
    int top;
    int edge;
};

Letterbox letterbox(Size size, int edge = 640);
Box unproject(Box box, const Letterbox &transform);
std::vector<Detection> decode(std::span<const float> tensor, std::size_t classes,
                              std::size_t candidates, const Letterbox &transform,
                              float confidence = 0.25F, float overlap = 0.45F);

} // namespace badbob
