#include "badbob/window_events.hpp"
#include <iostream>
#include <stdexcept>

namespace {

void require(bool condition, const char *message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

} // namespace

int main() {
    using badbob::WindowProperty;
    std::optional<double> autosize = 0.0;
    badbob::WindowEvents gtk([&](WindowProperty property) {
        return property == WindowProperty::Autosize ? autosize : std::optional<double>{-1.0};
    });

    require(gtk.supports_close_detection() && gtk.is_open(-1),
            "GTK's unsupported visibility must not close an existing normal window");
    autosize.reset();
    require(!gtk.is_open(-1),
            "An unavailable previously supported property means the window closed");

    double visible = 1.0;
    badbob::WindowEvents visibility_only([&](WindowProperty property) {
        return std::optional<double>{property == WindowProperty::Visible ? visible : -1.0};
    });

    require(visibility_only.is_open(-1), "Supported visible windows remain open");
    visible = 0;
    require(!visibility_only.is_open(-1), "A supported visible=false result means closed");

    badbob::WindowEvents unsupported([](WindowProperty) {
        return std::optional<double>{-1.0};
    });
    require(!unsupported.supports_close_detection() && unsupported.is_open(-1),
            "Unsupported properties require keyboard fallback, not immediate exit");
    require(!unsupported.is_open('q') && !unsupported.is_open('Q') && !unsupported.is_open(27),
            "Q and Escape must stop even when the backend cannot report window closure");
    std::cout << "PASS GTK property fallback, closure transitions and keyboard exit\n";
}
