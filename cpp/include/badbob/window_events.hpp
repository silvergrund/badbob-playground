#pragma once
#include <functional>
#include <optional>

namespace badbob {

enum class WindowProperty { Autosize, Visible };

class WindowEvents {
  public:
    using PropertyReader = std::function<std::optional<double>(WindowProperty)>;

    explicit WindowEvents(PropertyReader reader);
    bool is_open(int key) const;

    bool supports_close_detection() const {
        return property_.has_value();
    }

  private:
    PropertyReader read_;
    std::optional<WindowProperty> property_;
};

} // namespace badbob
