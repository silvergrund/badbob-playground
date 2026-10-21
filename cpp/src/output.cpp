#include "badbob/output.hpp"
#include <cerrno>
#include <cstdio>
#include <memory>
#include <opencv2/imgcodecs.hpp>
#include <span>
#include <stdexcept>
#include <system_error>
#include <vector>

namespace badbob {

namespace {

using File = std::unique_ptr<std::FILE, decltype(&std::fclose)>;

File create_output(const std::filesystem::path &path) {
    std::FILE *stream = nullptr;

#ifdef _WIN32
    const int error = ::_wfopen_s(&stream, path.c_str(), L"wbx");
#else
    stream = std::fopen(path.c_str(), "wbx");
    const int error = errno;
#endif

    if (!stream) {
        throw std::system_error(error, std::generic_category(), "Cannot create a new output file");
    }

    return File(stream, &std::fclose);
}

void write_exclusive(const std::filesystem::path &path, std::span<const unsigned char> bytes) {
    auto file = create_output(path);

    if (std::fwrite(bytes.data(), 1, bytes.size(), file.get()) != bytes.size()) {
        throw std::system_error(errno ? errno : static_cast<int>(std::errc::io_error),
                                std::generic_category(), "Incomplete output write");
    }

    // Close explicitly on success so a failed flush is reported. RAII covers exceptions.
    if (std::fclose(file.release()) != 0) {
        throw std::system_error(errno ? errno : static_cast<int>(std::errc::io_error),
                                std::generic_category(), "Cannot finish the output file");
    }
}

} // namespace

void write_new_png(const std::filesystem::path &path, const cv::Mat &image) {
    std::vector<unsigned char> bytes;

    if (!cv::imencode(".png", image, bytes)) {
        throw std::runtime_error("Cannot encode the output image");
    }

    write_exclusive(path, bytes);
}

} // namespace badbob
