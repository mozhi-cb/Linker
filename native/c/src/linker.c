#include "linker.h"

#include <limits.h>

linker_status linker_matmul_f32(const float *a, const float *b, float *out,
                                int32_t rows, int32_t inner, int32_t cols) {
    if (a == 0 || b == 0 || out == 0 || rows <= 0 || inner <= 0 || cols <= 0 ||
        rows > INT32_MAX / inner || inner > INT32_MAX / cols ||
        rows > INT32_MAX / cols) {
        return LINKER_INVALID_ARGUMENT;
    }
    for (int32_t i = 0; i < rows; ++i) {
        for (int32_t j = 0; j < cols; ++j) {
            float sum = 0.0f;
            for (int32_t k = 0; k < inner; ++k) {
                sum += a[i * inner + k] * b[k * cols + j];
            }
            out[i * cols + j] = sum;
        }
    }
    return LINKER_OK;
}
