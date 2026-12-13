#define _POSIX_C_SOURCE 200809L
#include "linker.h"
#include "linker_tensor.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_seconds(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static unsigned int rng_state = 0x12345678u;
static float random_value(void) {
    rng_state = rng_state * 1664525u + 1013904223u;
    return ((float)(rng_state >> 8) / 16777216.0f) - 0.5f;
}

static void scalar_reference(const float *a, const float *b, float *out,
                             size_t rows, size_t inner, size_t cols) {
    for (size_t i = 0; i < rows; ++i)
        for (size_t j = 0; j < cols; ++j) {
            double sum = 0.0;
            for (size_t k = 0; k < inner; ++k)
                sum += (double)a[i * inner + k] * b[k * cols + j];
            out[i * cols + j] = (float)sum;
        }
}

static int run_case(size_t n, size_t iterations) {
    const size_t rows = n, inner = n, cols = n;
    const size_t count = n * n;
    float *a = (float *)malloc(count * sizeof(float));
    float *b = (float *)malloc(count * sizeof(float));
    float *out = (float *)malloc(count * sizeof(float));
    float *reference = (float *)malloc(count * sizeof(float));
    if (!a || !b || !out || !reference) {
        free(a); free(b); free(out); free(reference);
        fprintf(stderr, "allocation failed for %zu x %zu benchmark\n", n, n);
        return 0;
    }
    for (size_t i = 0; i < count; ++i) { a[i] = random_value(); b[i] = random_value(); }
    scalar_reference(a, b, reference, rows, inner, cols);
    if (linker_matmul_f32(a, b, out, (int32_t)rows, (int32_t)inner, (int32_t)cols) != LINKER_OK) {
        fprintf(stderr, "native matmul rejected benchmark shape %zu\n", n);
        free(a); free(b); free(out); free(reference);
        return 0;
    }
    for (size_t i = 0; i < count; ++i) {
        float tolerance = 2e-5f * (1.0f + fabsf(reference[i]));
        if (!isfinite(out[i]) || fabsf(out[i] - reference[i]) > tolerance) {
            fprintf(stderr, "reference mismatch at element %zu, n=%zu\n", i, n);
            free(a); free(b); free(out); free(reference);
            return 0;
        }
    }
    for (size_t warm = 0; warm < 2; ++warm)
        (void)linker_matmul_f32(a, b, out, (int32_t)rows, (int32_t)inner, (int32_t)cols);
    const double start = now_seconds();
    for (size_t i = 0; i < iterations; ++i)
        (void)linker_matmul_f32(a, b, out, (int32_t)rows, (int32_t)inner, (int32_t)cols);
    const double elapsed = now_seconds() - start;
    volatile double checksum = 0.0;
    for (size_t i = 0; i < count; i += count / 16 + 1) checksum += out[i];
    double gflops = elapsed > 0.0 ?
        (2.0 * (double)rows * inner * cols * iterations / elapsed) / 1e9 : 0.0;
    printf("backend=%s n=%zu iterations=%zu elapsed_s=%.6f effective_GFLOP/s=%.3f checksum=%.8g\n",
           linker_cpu_backend(), n, iterations, elapsed, gflops, (double)checksum);
    free(a); free(b); free(out); free(reference);
    return 1;
}

int main(void) {
#if defined(__aarch64__)
    const char *arch = "aarch64";
#elif defined(__x86_64__)
    const char *arch = "x86_64";
#else
    const char *arch = "other";
#endif
    printf("compiler=%s architecture=%s; single-process warm-cache timings; scalar-reference checked\n",
           __VERSION__, arch);
    if (!run_case(32, 2000) || !run_case(128, 100) || !run_case(512, 4))
        return 1;
    return 0;
}
