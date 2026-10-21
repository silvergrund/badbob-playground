#include "badbob/latest_result.hpp"
#include <iostream>
#include <memory>
#include <stdexcept>
#include <thread>

int main() {
    badbob::LatestResult<std::unique_ptr<int>> slot;
    std::thread producer([&] {
        for (int i = 0; i < 10000; ++i) {
            slot.publish(std::make_unique<int>(i));
        }
    });
    producer.join();
    auto value = slot.take();
    if (!value || **value != 9999 || slot.take()) {
        throw std::runtime_error(
            "Slot must replace stale results and transfer ownership exactly once");
    }
    std::cout << "PASS bounded latest-result replacement and move-only ownership\n";
}
