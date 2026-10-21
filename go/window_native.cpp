// Original MIT code by Johan Silvergrund. HighGUI errors belong to each call.
#include "window_native.h"
#include <cstdio>
#include <exception>
#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>

namespace {

BBWindowStatus failure(const std::exception &error) {
    BBWindowStatus status{};
    status.failed = 1;
    std::snprintf(status.message, sizeof(status.message), "%s", error.what());
    return status;
}

} // namespace

BBWindowStatus bb_window_open(const char *name) {
    try {
        cv::namedWindow(name, cv::WINDOW_AUTOSIZE);
        return {};
    } catch (const std::exception &error) {
        return failure(error);
    }
}

BBWindowStatus bb_window_show(const char *name, void *matrix) {
    try {
        cv::imshow(name, *static_cast<cv::Mat *>(matrix));
        return {};
    } catch (const std::exception &error) {
        return failure(error);
    }
}

BBWindowStatus bb_window_poll(void) {
    try {
        BBWindowStatus status{};
        status.value = cv::waitKey(10);
        return status;
    } catch (const std::exception &error) {
        return failure(error);
    }
}

BBWindowStatus bb_window_visible(const char *name) {
    try {
        BBWindowStatus status{};
        status.value = cv::getWindowProperty(name, cv::WND_PROP_VISIBLE);
        return status;
    } catch (const std::exception &error) {
        return failure(error);
    }
}

BBWindowStatus bb_window_close(const char *name) {
    try {
        cv::destroyWindow(name);
        return {};
    } catch (const std::exception &error) {
        return failure(error);
    }
}
