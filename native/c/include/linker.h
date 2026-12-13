#ifndef LINKER_H
#define LINKER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum linker_status {
    LINKER_OK = 0,
    LINKER_INVALID_ARGUMENT = 1,
    LINKER_SHAPE_MISMATCH = 2,
    LINKER_OUT_OF_MEMORY = 3
} linker_status;

/* Row-major float32 matrix multiply: out[rows, cols] = a[rows, inner] * b[inner, cols]. */
linker_status linker_matmul_f32(const float *a, const float *b, float *out,
                                int32_t rows, int32_t inner, int32_t cols);

#ifdef __cplusplus
}
#endif

#endif
