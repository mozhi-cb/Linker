#include "linker.hpp"

#include <cassert>
#include <stdexcept>
#include <vector>

int main() {
    const linker::Matrix left(2, 2, {1.0f, 2.0f, 3.0f, 4.0f});
    const linker::Matrix right(2, 1, {5.0f, 6.0f});
    const auto result = left.matmul(right);
    assert(result.rows() == 2 && result.cols() == 1);
    assert(result.values()[0] == 17.0f);
    assert(result.values()[1] == 39.0f);

    bool rejected = false;
    try {
        left.matmul(linker::Matrix(3, 1, {1.0f, 2.0f, 3.0f}));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);
}
