#ifndef LINKER_HPP
#define LINKER_HPP

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace linker {

class Matrix {
public:
    Matrix(std::int32_t rows, std::int32_t cols, std::vector<float> values);

    std::int32_t rows() const noexcept { return rows_; }
    std::int32_t cols() const noexcept { return cols_; }
    const std::vector<float>& values() const noexcept { return values_; }

    Matrix matmul(const Matrix& other) const;

private:
    std::int32_t rows_;
    std::int32_t cols_;
    std::vector<float> values_;
};

} // namespace linker

#endif
