#pragma once
#include <mutex>
#include <optional>
#include <utility>

namespace badbob {

// One completed result, never a growing frame queue. Producers transfer
// ownership.
template <class T> class LatestResult {
  public:
    void publish(T value) {
        std::lock_guard lock(mutex_);
        value_ = std::move(value);
    }

    std::optional<T> take() {
        std::lock_guard lock(mutex_);
        auto value = std::move(value_);
        value_.reset();
        return value;
    }

  private:
    std::mutex mutex_;
    std::optional<T> value_;
};

} // namespace badbob
