#include "badbob/window_events.hpp"
#include <cmath>
#include <utility>

namespace badbob {

WindowEvents::WindowEvents(PropertyReader reader) : read_(std::move(reader)) {
    // GTK can report AUTOSIZE for an existing window but does not support VISIBLE.
    for (const auto property : {WindowProperty::Autosize, WindowProperty::Visible}) {
        const auto value = read_(property);

        if (value && std::isfinite(*value) && *value >= 0) {
            property_ = property;
            return;
        }
    }
}

bool WindowEvents::is_open(int key) const {
    if (key == 27 || key == 'q' || key == 'Q') {
        return false;
    }

    if (!property_) {
        return true; // This backend requires the documented keyboard exit.
    }

    const auto value = read_(*property_);

    if (!value || !std::isfinite(*value) || *value < 0) {
        return false;
    }

    return *property_ == WindowProperty::Autosize || *value > 0;
}

} // namespace badbob
