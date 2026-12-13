#define _GNU_SOURCE
#define _POSIX_C_SOURCE 200809L
#include "linker.h"

#include <limits.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#if defined(__aarch64__)
#include <arm_neon.h>
#if defined(__linux__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif
#endif

static void matmul_scalar_tiled(const float *a, const float *b, float *out,
                                int32_t rows, int32_t inner, int32_t cols) {
    const int32_t block = 32;
    memset(out, 0, (size_t)rows * (size_t)cols * sizeof(*out));
    for (int32_t ii = 0; ii < rows; ii += block) {
        const int32_t i_end = ii + block < rows ? ii + block : rows;
        for (int32_t kk = 0; kk < inner; kk += block) {
            const int32_t k_end = kk + block < inner ? kk + block : inner;
            for (int32_t jj = 0; jj < cols; jj += block) {
                const int32_t j_end = jj + block < cols ? jj + block : cols;
                for (int32_t i = ii; i < i_end; ++i) {
                    for (int32_t k = kk; k < k_end; ++k) {
                        const float av = a[(size_t)i * (size_t)inner + (size_t)k];
                        const float *b_row = b + (size_t)k * (size_t)cols;
                        float *out_row = out + (size_t)i * (size_t)cols;
                        for (int32_t j = jj; j < j_end; ++j)
                            out_row[j] += av * b_row[j];
                    }
                }
            }
        }
    }
}

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2")))
static void matmul_avx2(const float *a, const float *b, float *out,
                        int32_t rows, int32_t inner, int32_t cols) {
    for (int32_t i = 0; i < rows; ++i) {
        int32_t j = 0;
        for (; j + 8 <= cols; j += 8) {
            __m256 acc = _mm256_setzero_ps();
            for (int32_t k = 0; k < inner; ++k) {
                const __m256 bv = _mm256_loadu_ps(b + (size_t)k * (size_t)cols + (size_t)j);
                const __m256 av = _mm256_set1_ps(a[(size_t)i * (size_t)inner + (size_t)k]);
                acc = _mm256_add_ps(acc, _mm256_mul_ps(av, bv));
            }
            _mm256_storeu_ps(out + (size_t)i * (size_t)cols + (size_t)j, acc);
        }
        for (; j < cols; ++j) {
            float sum = 0.0f;
            for (int32_t k = 0; k < inner; ++k)
                sum += a[(size_t)i * (size_t)inner + (size_t)k] *
                       b[(size_t)k * (size_t)cols + (size_t)j];
            out[(size_t)i * (size_t)cols + (size_t)j] = sum;
        }
    }
}

static int cpu_has_avx2(void) {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") != 0;
}
#else
static int cpu_has_avx2(void) { return 0; }
#endif

#if defined(__aarch64__)
static void matmul_neon(const float *a, const float *b, float *out,
                        int32_t rows, int32_t inner, int32_t cols) {
    for (int32_t i = 0; i < rows; ++i) {
        int32_t j = 0;
        for (; j + 4 <= cols; j += 4) {
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (int32_t k = 0; k < inner; ++k) {
                const float32x4_t bv = vld1q_f32(b + (size_t)k * (size_t)cols + (size_t)j);
                acc = vmlaq_n_f32(acc, bv, a[(size_t)i * (size_t)inner + (size_t)k]);
            }
            vst1q_f32(out + (size_t)i * (size_t)cols + (size_t)j, acc);
        }
        for (; j < cols; ++j) {
            float sum = 0.0f;
            for (int32_t k = 0; k < inner; ++k)
                sum += a[(size_t)i * (size_t)inner + (size_t)k] *
                       b[(size_t)k * (size_t)cols + (size_t)j];
            out[(size_t)i * (size_t)cols + (size_t)j] = sum;
        }
    }
}

static int cpu_has_neon(void) {
#if defined(__linux__) && defined(HWCAP_ASIMD)
    return (getauxval(AT_HWCAP) & HWCAP_ASIMD) != 0;
#else
    /* Advanced SIMD is mandatory in the AArch64 architecture profile. */
    return 1;
#endif
}
#else
static int cpu_has_neon(void) { return 0; }
#endif

const char *linker_cpu_backend(void) {
    if (cpu_has_avx2()) return "avx2";
    if (cpu_has_neon()) return "neon";
    return "scalar";
}

static int memory_ranges_overlap(const void *left, size_t left_bytes,
                                 const void *right, size_t right_bytes) {
    uintptr_t l = (uintptr_t)left, r = (uintptr_t)right;
    if (l > UINTPTR_MAX - left_bytes || r > UINTPTR_MAX - right_bytes)
        return 1;
    return l < r + right_bytes && r < l + left_bytes;
}

linker_status linker_matmul_f32(const float *a, const float *b, float *out,
                                int32_t rows, int32_t inner, int32_t cols) {
    if (a == NULL || b == NULL || out == NULL || rows <= 0 || inner <= 0 || cols <= 0 ||
        rows > INT32_MAX / inner || inner > INT32_MAX / cols ||
        rows > INT32_MAX / cols) {
        return LINKER_INVALID_ARGUMENT;
    }
    size_t a_bytes = (size_t)rows * (size_t)inner * sizeof(float);
    size_t b_bytes = (size_t)inner * (size_t)cols * sizeof(float);
    size_t out_bytes = (size_t)rows * (size_t)cols * sizeof(float);
    float *temporary = NULL;
    float *destination = out;
    if (memory_ranges_overlap(a, a_bytes, out, out_bytes) ||
        memory_ranges_overlap(b, b_bytes, out, out_bytes)) {
        temporary = (float *)malloc(out_bytes);
        if (!temporary)
            return LINKER_OUT_OF_MEMORY;
        destination = temporary;
    }
#if defined(__aarch64__)
    if (cpu_has_neon()) {
        matmul_neon(a, b, destination, rows, inner, cols);
    } else
#endif
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx2()) {
        matmul_avx2(a, b, destination, rows, inner, cols);
    } else
#endif
    {
        matmul_scalar_tiled(a, b, destination, rows, inner, cols);
    }
    if (temporary) {
        memcpy(out, temporary, out_bytes);
        free(temporary);
    }
    return LINKER_OK;
}
