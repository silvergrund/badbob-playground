#pragma once
#include <filesystem>
#include <opencv2/core/mat.hpp>

namespace badbob {

// Create a new PNG. Concurrent writers cannot replace an existing destination.
void write_new_png(const std::filesystem::path &path, const cv::Mat &image);

} // namespace badbob
