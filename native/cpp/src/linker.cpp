#include "linker.hpp"
#include "linker.h"

#include <cstddef>
#include <limits>
#include <utility>

namespace linker {

Matrix::Matrix(std::int32_t rows, std::int32_t cols, std::vector<float> values)
    : rows_(rows), cols_(cols), values_(std::move(values)) {
    if (rows <= 0 || cols <= 0 ||
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) != values_.size()) {
        throw std::invalid_argument("matrix dimensions do not match its data");
    }
}

Matrix Matrix::matmul(const Matrix& other) const {
    if (cols_ != other.rows_) {
        throw std::invalid_argument("matrix multiplication shape mismatch");
    }
    std::vector<float> output(static_cast<std::size_t>(rows_) * other.cols_);
    const auto status = linker_matmul_f32(values_.data(), other.values_.data(), output.data(),
                                          rows_, cols_, other.cols_);
    if (status != LINKER_OK) {
        throw std::runtime_error("Linker C matrix kernel failed");
    }
    return Matrix(rows_, other.cols_, std::move(output));
}

} // namespace linker
