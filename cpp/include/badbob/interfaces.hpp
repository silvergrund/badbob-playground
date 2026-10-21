#pragma once
#include "detection.hpp"
#include <opencv2/core/mat.hpp>
#include <vector>

namespace badbob {

class FrameSource {
  public:
    virtual ~FrameSource() = default;
    // A nonempty owned BGR frame, or an exception on terminal failure.
    virtual cv::Mat next() = 0;
};

class Detector {
  public:
    virtual ~Detector() = default;
    virtual std::vector<Detection> detect(const cv::Mat &image) = 0;
};

} // namespace badbob
