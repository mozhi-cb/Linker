#ifndef LINKER_TENSOR_H
#define LINKER_TENSOR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LINKER_TENSOR_MAX_DIMS 8
#define LINKER_TENSOR_MAX_ELEMENTS (16u * 1024u * 1024u)

typedef struct linker_tensor linker_tensor;

typedef enum linker_tensor_status {
    LINKER_TENSOR_OK = 0,
    LINKER_TENSOR_INVALID_ARGUMENT = 1,
    LINKER_TENSOR_SHAPE_ERROR = 2,
    LINKER_TENSOR_OUT_OF_MEMORY = 3,
    LINKER_TENSOR_NUMERIC_ERROR = 4,
    LINKER_TENSOR_NOT_DIFFERENTIABLE = 5
} linker_tensor_status;

typedef enum linker_binary_op {
    LINKER_OP_ADD = 0,
    LINKER_OP_SUB = 1,
    LINKER_OP_MUL = 2,
    LINKER_OP_DIV = 3
} linker_binary_op;

typedef enum linker_unary_op {
    LINKER_OP_RELU = 0,
    LINKER_OP_SIGMOID = 1,
    LINKER_OP_TANH = 2,
    LINKER_OP_SOFTMAX = 3,
    LINKER_OP_GELU = 4,
    LINKER_OP_SILU = 5,
    LINKER_OP_EXP = 6,
    LINKER_OP_LOG = 7,
    LINKER_OP_SQRT = 8,
    LINKER_OP_RECIPROCAL = 9,
    LINKER_OP_LOG_SOFTMAX = 10
} linker_unary_op;

/* All tensors own row-major float32 storage. Rank zero is a scalar. */
linker_tensor *linker_tensor_new(const float *data, size_t rank,
                                 const size_t *shape, int requires_grad,
                                 int is_parameter, char *error, size_t error_cap);
linker_tensor *linker_tensor_zeros(size_t rank, const size_t *shape,
                                   int requires_grad, int is_parameter,
                                   char *error, size_t error_cap);
linker_tensor *linker_tensor_retain(linker_tensor *tensor);
void linker_tensor_release(linker_tensor *tensor);

size_t linker_tensor_rank(const linker_tensor *tensor);
size_t linker_tensor_dim(const linker_tensor *tensor, size_t axis);
size_t linker_tensor_numel(const linker_tensor *tensor);
const float *linker_tensor_data(const linker_tensor *tensor);
const float *linker_tensor_grad(const linker_tensor *tensor);
int linker_tensor_requires_grad(const linker_tensor *tensor);
int linker_tensor_is_parameter(const linker_tensor *tensor);

linker_tensor *linker_tensor_binary(const linker_tensor *a, const linker_tensor *b,
                                    linker_binary_op op, char *error, size_t error_cap);
linker_tensor *linker_tensor_matmul(const linker_tensor *a, const linker_tensor *b,
                                    char *error, size_t error_cap);
linker_tensor *linker_tensor_unary(const linker_tensor *input, linker_unary_op op,
                                   char *error, size_t error_cap);
linker_tensor *linker_tensor_layer_norm(const linker_tensor *input,
                                        const linker_tensor *scale,
                                        const linker_tensor *bias, float epsilon,
                                        char *error, size_t error_cap);
linker_tensor *linker_tensor_rms_norm(const linker_tensor *input,
                                      const linker_tensor *scale, float epsilon,
                                      char *error, size_t error_cap);
linker_tensor *linker_tensor_mse(const linker_tensor *prediction,
                                 const linker_tensor *target,
                                 char *error, size_t error_cap);
linker_tensor *linker_tensor_cross_entropy(const linker_tensor *logits,
                                           const linker_tensor *targets,
                                           char *error, size_t error_cap);
linker_tensor *linker_tensor_linear(const linker_tensor *input,
                                    const linker_tensor *weight,
                                    const linker_tensor *bias,
                                    char *error, size_t error_cap);
linker_tensor *linker_tensor_reshape(const linker_tensor *input, size_t rank,
                                     const size_t *shape, char *error, size_t error_cap);
linker_tensor *linker_tensor_slice(const linker_tensor *input, size_t axis,
                                   size_t start, size_t stop, size_t step,
                                   char *error, size_t error_cap);
linker_tensor *linker_tensor_transpose(const linker_tensor *input,
                                       char *error, size_t error_cap);
linker_tensor *linker_tensor_sum(const linker_tensor *input,
                                 char *error, size_t error_cap);

/* Discrete operations. Results are leaf tensors and never require grad. */
linker_tensor *linker_tensor_one_hot(const linker_tensor *ids, size_t classes,
                                     char *error, size_t error_cap);
linker_tensor *linker_tensor_argmax(const linker_tensor *input,
                                    char *error, size_t error_cap);

/* Promote an existing tensor (for example one loaded from an MZT/1 file) to
 * a trainable parameter, allocating its gradient buffer when needed. */
linker_tensor_status linker_tensor_mark_parameter(linker_tensor *tensor,
                                                  char *error, size_t error_cap);
/* In-place global-norm gradient clipping on one tensor. */
linker_tensor_status linker_tensor_clip_grad_norm(linker_tensor *parameter,
                                                  float max_norm,
                                                  char *error, size_t error_cap);
/* Adam and AdamW (decoupled weight decay) updates with per-tensor state. */
linker_tensor_status linker_tensor_adam_step(linker_tensor *parameter,
                                             float learning_rate,
                                             char *error, size_t error_cap);
linker_tensor_status linker_tensor_adamw_step(linker_tensor *parameter,
                                              float learning_rate,
                                              float weight_decay,
                                              char *error, size_t error_cap);

/* MZT/1 serialization: b"MZT1" + u32 LE rank + rank x u32 LE dims + f32 LE
 * row-major payload. Loaded tensors are leaves; mark them as parameters
 * explicitly with linker_tensor_mark_parameter. */
linker_tensor *linker_tensor_from_file(const char *path,
                                       char *error, size_t error_cap);
linker_tensor_status linker_tensor_to_file(const linker_tensor *tensor,
                                           const char *path,
                                           char *error, size_t error_cap);
linker_tensor_status linker_tensor_get(const linker_tensor *tensor,
                                       const size_t *indices, size_t index_count,
                                       float *value, char *error, size_t error_cap);

linker_tensor_status linker_tensor_backward(linker_tensor *output,
                                           char *error, size_t error_cap);
linker_tensor_status linker_tensor_zero_grad(linker_tensor *tensor,
                                             char *error, size_t error_cap);
linker_tensor_status linker_tensor_sgd_step(linker_tensor *parameter, float learning_rate,
                                            char *error, size_t error_cap);

/* Diagnostics used by tests and benchmarks. */
size_t linker_tensor_live_count(void);
const char *linker_cpu_backend(void);

#ifdef __cplusplus
}
#endif
#endif
