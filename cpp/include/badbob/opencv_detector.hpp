#pragma once
#include "interfaces.hpp"
#include <filesystem>
#include <opencv2/dnn.hpp>
#include <string>

namespace badbob {

std::vector<std::string> read_labels(const std::filesystem::path &path);

class OpenCVDetector final : public Detector {
  public:
    OpenCVDetector(const std::filesystem::path &model, std::size_t classes);
    std::vector<Detection> detect(const cv::Mat &image) override;

  private:
    cv::dnn::Net network_;
    std::size_t classes_;
    std::vector<cv::String> outputs_;
};

} // namespace badbob
