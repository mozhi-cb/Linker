#include "linker_tensor.h"
#include "linker.h"

#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LINKER_GRAPH_NODE_LIMIT 1000000u
#define LINKER_HANDLE_ELEMENTS LINKER_TENSOR_MAX_ELEMENTS

typedef enum tensor_node_op {
    NODE_LEAF = 0,
    NODE_ADD,
    NODE_SUB,
    NODE_MUL,
    NODE_DIV,
    NODE_MATMUL,
    NODE_RELU,
    NODE_SIGMOID,
    NODE_TANH,
    NODE_SOFTMAX,
    NODE_GELU,
    NODE_SILU,
    NODE_EXP,
    NODE_LOG,
    NODE_SQRT,
    NODE_RECIPROCAL,
    NODE_LOG_SOFTMAX,
    NODE_MSE,
    NODE_CROSS_ENTROPY,
    NODE_RESHAPE,
    NODE_SLICE,
    NODE_LAYER_NORM,
    NODE_RMS_NORM,
    NODE_TRANSPOSE,
    NODE_SUM
} tensor_node_op;

struct linker_tensor {
    _Atomic size_t references;
    size_t rank;
    size_t shape[LINKER_TENSOR_MAX_DIMS];
    size_t numel;
    float *data;
    float *grad;
    int requires_grad;
    int is_parameter;
    tensor_node_op op;
    struct linker_tensor *left;
    struct linker_tensor *right;
    struct linker_tensor *third;
    struct linker_tensor *release_next;
    uint64_t visit_mark;
    size_t work_index;
    size_t slice_axis;
    size_t slice_start;
    size_t slice_step;
    float epsilon;
    float *adam_m;
    float *adam_v;
    uint32_t adam_steps;
};

static _Atomic size_t live_tensors = 0;
static _Atomic uint64_t backward_generation = 1;

static void set_error(char *error, size_t cap, const char *message) {
    if (error && cap)
        snprintf(error, cap, "%s", message ? message : "tensor error");
}

static int shape_numel(size_t rank, const size_t *shape, size_t *numel,
                       char *error, size_t error_cap) {
    size_t n = 1;
    if (rank > LINKER_TENSOR_MAX_DIMS || (rank && !shape)) {
        set_error(error, error_cap, "tensor rank exceeds supported dimensions");
        return 0;
    }
    for (size_t i = 0; i < rank; ++i) {
        if (shape[i] == 0 || shape[i] > SIZE_MAX / n) {
            set_error(error, error_cap, "tensor shape contains an invalid dimension");
            return 0;
        }
        n *= shape[i];
        if (n > LINKER_HANDLE_ELEMENTS) {
            set_error(error, error_cap, "tensor exceeds the maximum element count");
            return 0;
        }
    }
    *numel = n;
    return 1;
}

static linker_tensor *tensor_alloc(size_t rank, const size_t *shape, int requires_grad,
                                   int is_parameter, char *error, size_t error_cap) {
    size_t numel;
    if (!shape_numel(rank, shape, &numel, error, error_cap))
        return NULL;
    linker_tensor *tensor = (linker_tensor *)calloc(1, sizeof(*tensor));
    if (!tensor) {
        set_error(error, error_cap, "out of memory allocating tensor");
        return NULL;
    }
    tensor->data = (float *)malloc(numel * sizeof(*tensor->data));
    if (!tensor->data) {
        free(tensor);
        set_error(error, error_cap, "out of memory allocating tensor data");
        return NULL;
    }
    if (requires_grad) {
        tensor->grad = (float *)calloc(numel, sizeof(*tensor->grad));
        if (!tensor->grad) {
            free(tensor->data);
            free(tensor);
            set_error(error, error_cap, "out of memory allocating tensor gradients");
            return NULL;
        }
    }
    atomic_init(&tensor->references, 1);
    tensor->rank = rank;
    tensor->numel = numel;
    if (rank)
        memcpy(tensor->shape, shape, rank * sizeof(*shape));
    tensor->requires_grad = requires_grad != 0;
    tensor->is_parameter = is_parameter != 0;
    tensor->op = NODE_LEAF;
    atomic_fetch_add_explicit(&live_tensors, 1, memory_order_relaxed);
    return tensor;
}

linker_tensor *linker_tensor_new(const float *data, size_t rank, const size_t *shape,
                                 int requires_grad, int is_parameter,
                                 char *error, size_t error_cap) {
    size_t numel;
    if (!data || !shape_numel(rank, shape, &numel, error, error_cap)) {
        if (!data)
            set_error(error, error_cap, "tensor data must not be null");
        return NULL;
    }
    linker_tensor *tensor = tensor_alloc(rank, shape, requires_grad, is_parameter,
                                         error, error_cap);
    if (!tensor)
        return NULL;
    for (size_t i = 0; i < numel; ++i) {
        if (!isfinite(data[i])) {
            linker_tensor_release(tensor);
            set_error(error, error_cap, "tensor data must contain finite float32 values");
            return NULL;
        }
        tensor->data[i] = data[i];
    }
    return tensor;
}

linker_tensor *linker_tensor_zeros(size_t rank, const size_t *shape,
                                   int requires_grad, int is_parameter,
                                   char *error, size_t error_cap) {
    linker_tensor *tensor = tensor_alloc(rank, shape, requires_grad, is_parameter,
                                         error, error_cap);
    if (tensor)
        memset(tensor->data, 0, tensor->numel * sizeof(*tensor->data));
    return tensor;
}

linker_tensor *linker_tensor_retain(linker_tensor *tensor) {
    if (tensor)
        atomic_fetch_add_explicit(&tensor->references, 1, memory_order_relaxed);
    return tensor;
}

void linker_tensor_release(linker_tensor *tensor) {
    if (!tensor || atomic_fetch_sub_explicit(&tensor->references, 1, memory_order_acq_rel) != 1)
        return;
    linker_tensor *pending = tensor;
    while (pending) {
        linker_tensor *current = pending;
        pending = current->release_next;
        linker_tensor *parents[3] = {current->left, current->right, current->third};
        free(current->data);
        free(current->grad);
        free(current->adam_m);
        free(current->adam_v);
        atomic_fetch_sub_explicit(&live_tensors, 1, memory_order_relaxed);
        free(current);
        for (size_t i = 0; i < 3; ++i) {
            linker_tensor *parent = parents[i];
            if (parent && atomic_fetch_sub_explicit(&parent->references, 1,
                                                    memory_order_acq_rel) == 1) {
                parent->release_next = pending;
                pending = parent;
            }
        }
    }
}

size_t linker_tensor_rank(const linker_tensor *tensor) { return tensor ? tensor->rank : 0; }
size_t linker_tensor_dim(const linker_tensor *tensor, size_t axis) {
    return tensor && axis < tensor->rank ? tensor->shape[axis] : 0;
}
size_t linker_tensor_numel(const linker_tensor *tensor) { return tensor ? tensor->numel : 0; }
const float *linker_tensor_data(const linker_tensor *tensor) { return tensor ? tensor->data : NULL; }
const float *linker_tensor_grad(const linker_tensor *tensor) { return tensor ? tensor->grad : NULL; }
int linker_tensor_requires_grad(const linker_tensor *tensor) { return tensor && tensor->requires_grad; }
int linker_tensor_is_parameter(const linker_tensor *tensor) { return tensor && tensor->is_parameter; }
size_t linker_tensor_live_count(void) { return atomic_load_explicit(&live_tensors, memory_order_relaxed); }

static linker_tensor *result_tensor(size_t rank, const size_t *shape, int requires_grad,
                                    tensor_node_op op, linker_tensor *left,
                                    linker_tensor *right, char *error, size_t error_cap) {
    linker_tensor *out = tensor_alloc(rank, shape, requires_grad, 0, error, error_cap);
    if (!out)
        return NULL;
    out->op = op;
    if (requires_grad) {
        out->left = linker_tensor_retain(left);
        out->right = linker_tensor_retain(right);
    }
    return out;
}

static void make_strides(size_t rank, const size_t *shape, size_t *strides) {
    size_t stride = 1;
    for (size_t i = rank; i > 0; --i) {
        strides[i - 1] = stride;
        stride *= shape[i - 1];
    }
}

static size_t broadcast_offset(size_t flat, const linker_tensor *tensor,
                               size_t out_rank, const size_t *out_shape,
                               const size_t *out_strides) {
    size_t in_strides[LINKER_TENSOR_MAX_DIMS] = {0};
    make_strides(tensor->rank, tensor->shape, in_strides);
    const size_t lead = out_rank - tensor->rank;
    size_t offset = 0;
    for (size_t axis = 0; axis < out_rank; ++axis) {
        size_t coordinate = (flat / out_strides[axis]) % out_shape[axis];
        if (axis >= lead && tensor->shape[axis - lead] != 1)
            offset += coordinate * in_strides[axis - lead];
    }
    return offset;
}

static int broadcast_shape(const linker_tensor *a, const linker_tensor *b,
                           size_t *rank_out, size_t *shape_out,
                           char *error, size_t error_cap) {
    size_t rank = a->rank > b->rank ? a->rank : b->rank;
    size_t lead_a = rank - a->rank;
    size_t lead_b = rank - b->rank;
    for (size_t i = 0; i < rank; ++i) {
        size_t ad = i < lead_a ? 1 : a->shape[i - lead_a];
        size_t bd = i < lead_b ? 1 : b->shape[i - lead_b];
        if (ad != bd && ad != 1 && bd != 1) {
            set_error(error, error_cap, "tensor shapes are not broadcast-compatible");
            return 0;
        }
        shape_out[i] = ad > bd ? ad : bd;
    }
    *rank_out = rank;
    return 1;
}

linker_tensor *linker_tensor_binary(const linker_tensor *a, const linker_tensor *b,
                                    linker_binary_op op, char *error, size_t error_cap) {
    if (!a || !b || op < LINKER_OP_ADD || op > LINKER_OP_DIV) {
        set_error(error, error_cap, "binary tensor operation received invalid input");
        return NULL;
    }
    size_t shape[LINKER_TENSOR_MAX_DIMS] = {0}, rank = 0, numel = 1;
    if (!broadcast_shape(a, b, &rank, shape, error, error_cap) ||
        !shape_numel(rank, shape, &numel, error, error_cap))
        return NULL;
    linker_tensor *out = result_tensor(rank, shape, a->requires_grad || b->requires_grad,
                                        (tensor_node_op)(NODE_ADD + op),
                                        (linker_tensor *)a, (linker_tensor *)b,
                                        error, error_cap);
    if (!out)
        return NULL;
    size_t strides[LINKER_TENSOR_MAX_DIMS] = {0};
    make_strides(rank, shape, strides);
    for (size_t i = 0; i < numel; ++i) {
        float av = a->data[broadcast_offset(i, a, rank, shape, strides)];
        float bv = b->data[broadcast_offset(i, b, rank, shape, strides)];
        switch (op) {
            case LINKER_OP_ADD: out->data[i] = av + bv; break;
            case LINKER_OP_SUB: out->data[i] = av - bv; break;
            case LINKER_OP_MUL: out->data[i] = av * bv; break;
            case LINKER_OP_DIV:
                if (bv == 0.0f) {
                    linker_tensor_release(out);
                    set_error(error, error_cap, "division by zero in tensor operation");
                    return NULL;
                }
                out->data[i] = av / bv;
                break;
        }
        if (!isfinite(out->data[i])) {
            linker_tensor_release(out);
            set_error(error, error_cap, "tensor operation produced a non-finite result");
            return NULL;
        }
    }
    return out;
}

linker_tensor *linker_tensor_matmul(const linker_tensor *a, const linker_tensor *b,
                                    char *error, size_t error_cap) {
    if (!a || !b || a->rank != 2 || b->rank != 2) {
        set_error(error, error_cap, "matmul requires two rank-2 tensors");
        return NULL;
    }
    if (a->shape[1] != b->shape[0]) {
        set_error(error, error_cap, "matmul inner dimensions do not match");
        return NULL;
    }
    size_t shape[2] = {a->shape[0], b->shape[1]};
    linker_tensor *out = result_tensor(2, shape, a->requires_grad || b->requires_grad,
                                        NODE_MATMUL, (linker_tensor *)a,
                                        (linker_tensor *)b, error, error_cap);
    if (!out)
        return NULL;
    if (linker_matmul_f32(a->data, b->data, out->data,
                          (int32_t)a->shape[0], (int32_t)a->shape[1],
                          (int32_t)b->shape[1]) != LINKER_OK) {
        linker_tensor_release(out);
        set_error(error, error_cap, "native matrix kernel rejected the tensor shape");
        return NULL;
    }
    for (size_t i = 0; i < out->numel; ++i) {
        if (!isfinite(out->data[i])) {
            linker_tensor_release(out);
            set_error(error, error_cap, "matmul produced a non-finite result");
            return NULL;
        }
    }
    return out;
}

static tensor_node_op unary_node(linker_unary_op op) {
    switch (op) {
        case LINKER_OP_RELU: return NODE_RELU;
        case LINKER_OP_SIGMOID: return NODE_SIGMOID;
        case LINKER_OP_TANH: return NODE_TANH;
        case LINKER_OP_SOFTMAX: return NODE_SOFTMAX;
        case LINKER_OP_GELU: return NODE_GELU;
        case LINKER_OP_SILU: return NODE_SILU;
        case LINKER_OP_EXP: return NODE_EXP;
        case LINKER_OP_LOG: return NODE_LOG;
        case LINKER_OP_SQRT: return NODE_SQRT;
        case LINKER_OP_RECIPROCAL: return NODE_RECIPROCAL;
        case LINKER_OP_LOG_SOFTMAX: return NODE_LOG_SOFTMAX;
    }
    return NODE_LEAF;
}

linker_tensor *linker_tensor_unary(const linker_tensor *input, linker_unary_op op,
                                   char *error, size_t error_cap) {
    if (!input || op < LINKER_OP_RELU || op > LINKER_OP_LOG_SOFTMAX) {
        set_error(error, error_cap, "unary tensor operation received invalid input");
        return NULL;
    }
    if ((op == LINKER_OP_SOFTMAX || op == LINKER_OP_LOG_SOFTMAX) && input->rank == 0) {
        set_error(error, error_cap, "softmax requires a non-scalar tensor");
        return NULL;
    }
    tensor_node_op node = unary_node(op);
    linker_tensor *out = result_tensor(input->rank, input->shape, input->requires_grad,
                                       node, (linker_tensor *)input, NULL,
                                       error, error_cap);
    if (!out)
        return NULL;
    if (op == LINKER_OP_SOFTMAX || op == LINKER_OP_LOG_SOFTMAX) {
        size_t classes = input->shape[input->rank - 1];
        size_t groups = input->numel / classes;
        for (size_t g = 0; g < groups; ++g) {
            size_t base = g * classes;
            float maximum = input->data[base];
            for (size_t c = 1; c < classes; ++c)
                if (input->data[base + c] > maximum) maximum = input->data[base + c];
            double sum = 0.0;
            for (size_t c = 0; c < classes; ++c)
                sum += exp((double)input->data[base + c] - maximum);
            if (!isfinite(sum) || sum <= 0.0) {
                linker_tensor_release(out);
                set_error(error, error_cap, "softmax normalization failed");
                return NULL;
            }
            double log_partition = log(sum) + maximum;
            for (size_t c = 0; c < classes; ++c) {
                if (op == LINKER_OP_SOFTMAX)
                    out->data[base + c] = (float)(exp((double)input->data[base + c] - maximum) / sum);
                else
                    out->data[base + c] = (float)((double)input->data[base + c] - log_partition);
                if (!isfinite(out->data[base + c])) {
                    linker_tensor_release(out);
                    set_error(error, error_cap, "softmax operation produced a non-finite result");
                    return NULL;
                }
            }
        }
        return out;
    }
    for (size_t i = 0; i < input->numel; ++i) {
        float x = input->data[i];
        float sigmoid;
        switch (op) {
            case LINKER_OP_RELU:
                out->data[i] = x > 0.0f ? x : 0.0f;
                break;
            case LINKER_OP_SIGMOID:
                out->data[i] = x >= 0.0f ? 1.0f / (1.0f + expf(-x)) :
                               expf(x) / (1.0f + expf(x));
                break;
            case LINKER_OP_TANH:
                out->data[i] = tanhf(x);
                break;
            case LINKER_OP_GELU:
                out->data[i] = 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
                break;
            case LINKER_OP_SILU:
                sigmoid = x >= 0.0f ? 1.0f / (1.0f + expf(-x)) :
                          expf(x) / (1.0f + expf(x));
                out->data[i] = x * sigmoid;
                break;
            case LINKER_OP_EXP:
                out->data[i] = expf(x);
                break;
            case LINKER_OP_LOG:
                if (x <= 0.0f) {
                    linker_tensor_release(out);
                    set_error(error, error_cap, "log requires strictly positive inputs");
                    return NULL;
                }
                out->data[i] = logf(x);
                break;
            case LINKER_OP_SQRT:
                if (x < 0.0f || (input->requires_grad && x == 0.0f)) {
                    linker_tensor_release(out);
                    set_error(error, error_cap, "sqrt requires positive inputs when gradients are enabled");
                    return NULL;
                }
                out->data[i] = sqrtf(x);
                break;
            case LINKER_OP_RECIPROCAL:
                if (x == 0.0f) {
                    linker_tensor_release(out);
                    set_error(error, error_cap, "reciprocal is undefined at zero");
                    return NULL;
                }
                out->data[i] = 1.0f / x;
                break;
            case LINKER_OP_SOFTMAX:
            case LINKER_OP_LOG_SOFTMAX:
                break;
        }
        if (!isfinite(out->data[i])) {
            linker_tensor_release(out);
            set_error(error, error_cap, "unary operation produced a non-finite result");
            return NULL;
        }
    }
    return out;
}

static int norm_parameter_shape_matches(const linker_tensor *input,
                                        const linker_tensor *parameter,
                                        char *error, size_t error_cap) {
    if (!parameter) return 1;
    size_t rank = 0, shape[LINKER_TENSOR_MAX_DIMS] = {0};
    if (!broadcast_shape(input, parameter, &rank, shape, error, error_cap)) return 0;
    if (rank != input->rank) {
        set_error(error, error_cap, "normalization parameter must broadcast to the input shape");
        return 0;
    }
    for (size_t i = 0; i < rank; ++i) {
        if (shape[i] != input->shape[i]) {
            set_error(error, error_cap, "normalization parameter must broadcast to the input shape");
            return 0;
        }
    }
    return 1;
}

static linker_tensor *tensor_norm(const linker_tensor *input,
                                  const linker_tensor *scale,
                                  const linker_tensor *bias, float epsilon,
                                  int rms, char *error, size_t error_cap) {
    if (!input || input->rank == 0 || !isfinite(epsilon) || epsilon <= 0.0f) {
        set_error(error, error_cap, "normalization requires a non-scalar input and positive finite epsilon");
        return NULL;
    }
    if (!norm_parameter_shape_matches(input, scale, error, error_cap) ||
        !norm_parameter_shape_matches(input, bias, error, error_cap))
        return NULL;
    size_t width = input->shape[input->rank - 1];
    size_t groups = input->numel / width;
    int requires_grad = input->requires_grad || (scale && scale->requires_grad) ||
                        (bias && bias->requires_grad);
    linker_tensor *out = result_tensor(input->rank, input->shape, requires_grad,
        rms ? NODE_RMS_NORM : NODE_LAYER_NORM, (linker_tensor *)input,
        (linker_tensor *)scale, error, error_cap);
    if (!out) return NULL;
    if (requires_grad && bias)
        out->third = linker_tensor_retain((linker_tensor *)bias);
    out->epsilon = epsilon;
    size_t input_strides[LINKER_TENSOR_MAX_DIMS] = {0};
    make_strides(input->rank, input->shape, input_strides);
    for (size_t group = 0; group < groups; ++group) {
        size_t base = group * width;
        double mean = 0.0, second_moment = 0.0;
        if (!rms) {
            for (size_t j = 0; j < width; ++j) mean += input->data[base + j];
            mean /= (double)width;
        }
        for (size_t j = 0; j < width; ++j) {
            double centered = (double)input->data[base + j] - mean;
            second_moment += rms ? (double)input->data[base + j] * input->data[base + j] :
                                   centered * centered;
        }
        second_moment /= (double)width;
        double inverse_std = 1.0 / sqrt(second_moment + epsilon);
        if (!isfinite(inverse_std)) {
            linker_tensor_release(out);
            set_error(error, error_cap, "normalization statistics are not finite");
            return NULL;
        }
        for (size_t j = 0; j < width; ++j) {
            size_t index = base + j;
            double normalized = ((double)input->data[index] - mean) * inverse_std;
            if (rms) normalized = (double)input->data[index] * inverse_std;
            double gamma = scale ? scale->data[broadcast_offset(index, scale,
                input->rank, input->shape, input_strides)] : 1.0;
            double beta_value = bias ? bias->data[broadcast_offset(index, bias,
                input->rank, input->shape, input_strides)] : 0.0;
            out->data[index] = (float)(normalized * gamma + beta_value);
            if (!isfinite(out->data[index])) {
                linker_tensor_release(out);
                set_error(error, error_cap, "normalization produced a non-finite result");
                return NULL;
            }
        }
    }
    return out;
}

linker_tensor *linker_tensor_layer_norm(const linker_tensor *input,
                                        const linker_tensor *scale,
                                        const linker_tensor *bias, float epsilon,
                                        char *error, size_t error_cap) {
    return tensor_norm(input, scale, bias, epsilon, 0, error, error_cap);
}

linker_tensor *linker_tensor_rms_norm(const linker_tensor *input,
                                      const linker_tensor *scale, float epsilon,
                                      char *error, size_t error_cap) {
    return tensor_norm(input, scale, NULL, epsilon, 1, error, error_cap);
}

linker_tensor *linker_tensor_mse(const linker_tensor *prediction,
                                 const linker_tensor *target,
                                 char *error, size_t error_cap) {
    if (!prediction || !target || prediction->rank != target->rank) {
        set_error(error, error_cap, "MSE requires tensors with equal shapes");
        return NULL;
    }
    for (size_t i = 0; i < prediction->rank; ++i) {
        if (prediction->shape[i] != target->shape[i]) {
            set_error(error, error_cap, "MSE requires tensors with equal shapes");
            return NULL;
        }
    }
    linker_tensor *out = result_tensor(0, NULL,
        prediction->requires_grad || target->requires_grad, NODE_MSE,
        (linker_tensor *)prediction, (linker_tensor *)target, error, error_cap);
    if (!out)
        return NULL;
    double total = 0.0;
    for (size_t i = 0; i < prediction->numel; ++i) {
        double diff = (double)prediction->data[i] - target->data[i];
        total += diff * diff;
    }
    out->data[0] = (float)(total / (double)prediction->numel);
    if (!isfinite(out->data[0])) {
        linker_tensor_release(out);
        set_error(error, error_cap, "MSE produced a non-finite result");
        return NULL;
    }
    return out;
}

linker_tensor *linker_tensor_cross_entropy(const linker_tensor *logits,
                                           const linker_tensor *targets,
                                           char *error, size_t error_cap) {
    /* Both operands fold to [groups, classes]: only the trailing axis is the
     * class axis, any leading axes are batch rows. */
    if (logits && targets && (logits->rank > 2 || targets->rank > 2 ||
                              logits->rank != targets->rank)) {
        size_t logit_classes = logits->rank ? logits->shape[logits->rank - 1] : 0;
        size_t target_classes = targets->rank ? targets->shape[targets->rank - 1] : 0;
        if (logits->rank >= 2 && targets->rank >= 2 && logit_classes == target_classes) {
            size_t logit_groups = 1, target_groups = 1;
            for (size_t i = 0; i + 1 < logits->rank; ++i)
                logit_groups *= logits->shape[i];
            for (size_t i = 0; i + 1 < targets->rank; ++i)
                target_groups *= targets->shape[i];
            if (logit_groups != target_groups) {
                set_error(error, error_cap, "cross entropy requires equal tensor shapes");
                return NULL;
            }
            size_t folded_shape[2] = {logit_groups, logit_classes};
            linker_tensor *folded_logits = linker_tensor_reshape(logits, 2, folded_shape,
                                                                 error, error_cap);
            linker_tensor *folded_targets = targets == logits ?
                linker_tensor_retain(folded_logits) :
                linker_tensor_reshape(targets, 2, folded_shape, error, error_cap);
            if (!folded_logits || !folded_targets) {
                linker_tensor_release(folded_logits);
                linker_tensor_release(folded_targets);
                return NULL;
            }
            linker_tensor *folded_loss = linker_tensor_cross_entropy(folded_logits,
                                                                     folded_targets,
                                                                     error, error_cap);
            linker_tensor_release(folded_logits);
            linker_tensor_release(folded_targets);
            return folded_loss;
        }
    }
    if (!logits || !targets || logits->rank == 0 || logits->rank != targets->rank) {
        set_error(error, error_cap, "cross entropy requires equal non-scalar tensor shapes");
        return NULL;
    }
    for (size_t i = 0; i < logits->rank; ++i) {
        if (logits->shape[i] != targets->shape[i]) {
            set_error(error, error_cap, "cross entropy requires equal tensor shapes");
            return NULL;
        }
    }
    size_t classes = logits->shape[logits->rank - 1];
    size_t groups = logits->numel / classes;
    linker_tensor *out = result_tensor(0, NULL, logits->requires_grad || targets->requires_grad,
        NODE_CROSS_ENTROPY, (linker_tensor *)logits, (linker_tensor *)targets,
        error, error_cap);
    if (!out)
        return NULL;
    double total_loss = 0.0;
    for (size_t g = 0; g < groups; ++g) {
        size_t base = g * classes;
        float maximum = logits->data[base];
        for (size_t c = 1; c < classes; ++c)
            if (logits->data[base + c] > maximum) maximum = logits->data[base + c];
        double sum_exp = 0.0, target_sum = 0.0;
        for (size_t c = 0; c < classes; ++c) {
            sum_exp += exp((double)logits->data[base + c] - maximum);
            float target = targets->data[base + c];
            if (target < 0.0f) {
                linker_tensor_release(out);
                set_error(error, error_cap, "cross entropy targets must be nonnegative distributions");
                return NULL;
            }
            target_sum += target;
        }
        if (!isfinite(sum_exp) || sum_exp <= 0.0 || fabs(target_sum - 1.0) > 1e-3) {
            linker_tensor_release(out);
            set_error(error, error_cap, "cross entropy target rows must sum to one");
            return NULL;
        }
        double log_partition = log(sum_exp) + maximum;
        for (size_t c = 0; c < classes; ++c)
            total_loss += (double)targets->data[base + c] *
                          (log_partition - logits->data[base + c]);
    }
    out->data[0] = (float)(total_loss / groups);
    if (!isfinite(out->data[0])) {
        linker_tensor_release(out);
        set_error(error, error_cap, "cross entropy produced a non-finite result");
        return NULL;
    }
    return out;
}

linker_tensor *linker_tensor_linear(const linker_tensor *input,
                                    const linker_tensor *weight,
                                    const linker_tensor *bias,
                                    char *error, size_t error_cap) {
    if (!input || !weight || input->rank < 2 || weight->rank != 2) {
        set_error(error, error_cap,
                  "linear expects input [batch,in] and weight [in,out]");
        return NULL;
    }
    /* Inputs of rank > 2 keep the leading axis as the batch and flatten every
     * remaining axis into the feature row: [batch, d1,...,dn] -> [batch, in]. */
    if (input->rank > 2) {
        size_t features = 1;
        for (size_t i = 1; i < input->rank; ++i) {
            if (features > LINKER_TENSOR_MAX_ELEMENTS / input->shape[i]) {
                set_error(error, error_cap, "linear input exceeds the maximum element count");
                return NULL;
            }
            features *= input->shape[i];
        }
        if (features != weight->shape[0]) {
            set_error(error, error_cap,
                      "linear expects input [batch,in] and weight [in,out]");
            return NULL;
        }
        size_t folded_shape[2] = {input->shape[0], features};
        linker_tensor *folded = linker_tensor_reshape(input, 2, folded_shape,
                                                      error, error_cap);
        if (!folded)
            return NULL;
        linker_tensor *folded_output = linker_tensor_linear(folded, weight, bias,
                                                            error, error_cap);
        linker_tensor_release(folded);
        return folded_output;
    }
    if (input->shape[1] != weight->shape[0]) {
        set_error(error, error_cap, "linear expects input [batch,in] and weight [in,out]");
        return NULL;
    }
    linker_tensor *product = linker_tensor_matmul(input, weight, error, error_cap);
    if (!product)
        return NULL;
    if (!bias)
        return product;
    linker_tensor *output = linker_tensor_binary(product, bias, LINKER_OP_ADD, error, error_cap);
    linker_tensor_release(product);
    if (!output)
        return NULL;
    if (output->rank != 2 || output->shape[1] != weight->shape[1]) {
        linker_tensor_release(output);
        set_error(error, error_cap, "linear bias must broadcast across the output features");
        return NULL;
    }
    return output;
}

linker_tensor *linker_tensor_reshape(const linker_tensor *input, size_t rank,
                                     const size_t *shape, char *error, size_t error_cap) {
    size_t numel;
    if (!input || !shape_numel(rank, shape, &numel, error, error_cap)) {
        if (!input) set_error(error, error_cap, "reshape requires an input tensor");
        return NULL;
    }
    if (numel != input->numel) {
        set_error(error, error_cap, "reshape must preserve the tensor element count");
        return NULL;
    }
    linker_tensor *out = result_tensor(rank, shape, input->requires_grad, NODE_RESHAPE,
                                       (linker_tensor *)input, NULL, error, error_cap);
    if (!out) return NULL;
    memcpy(out->data, input->data, numel * sizeof(*out->data));
    return out;
}

linker_tensor *linker_tensor_slice(const linker_tensor *input, size_t axis,
                                   size_t start, size_t stop, size_t step,
                                   char *error, size_t error_cap) {
    if (!input || axis >= input->rank || step == 0 || start >= stop ||
        stop > input->shape[axis]) {
        set_error(error, error_cap, "slice requires valid axis, bounds, and positive step");
        return NULL;
    }
    size_t shape[LINKER_TENSOR_MAX_DIMS];
    memcpy(shape, input->shape, input->rank * sizeof(*shape));
    shape[axis] = ((stop - start - 1) / step) + 1;
    linker_tensor *out = result_tensor(input->rank, shape, input->requires_grad, NODE_SLICE,
                                       (linker_tensor *)input, NULL, error, error_cap);
    if (!out) return NULL;
    out->slice_axis = axis;
    out->slice_start = start;
    out->slice_step = step;
    size_t in_strides[LINKER_TENSOR_MAX_DIMS] = {0};
    size_t out_strides[LINKER_TENSOR_MAX_DIMS] = {0};
    make_strides(input->rank, input->shape, in_strides);
    make_strides(out->rank, out->shape, out_strides);
    for (size_t flat = 0; flat < out->numel; ++flat) {
        size_t index = 0;
        for (size_t d = 0; d < out->rank; ++d) {
            size_t coordinate = (flat / out_strides[d]) % out->shape[d];
            if (d == axis) coordinate = start + coordinate * step;
            index += coordinate * in_strides[d];
        }
        out->data[flat] = input->data[index];
    }
    return out;
}

linker_tensor *linker_tensor_transpose(const linker_tensor *input,
                                       char *error, size_t error_cap) {
    if (!input || input->rank != 2) {
        set_error(error, error_cap, "transpose requires a rank-2 tensor");
        return NULL;
    }
    size_t shape[2] = {input->shape[1], input->shape[0]};
    linker_tensor *out = result_tensor(2, shape, input->requires_grad, NODE_TRANSPOSE,
                                       (linker_tensor *)input, NULL, error, error_cap);
    if (!out)
        return NULL;
    for (size_t r = 0; r < out->shape[0]; ++r)
        for (size_t c = 0; c < out->shape[1]; ++c)
            out->data[r * out->shape[1] + c] = input->data[c * input->shape[1] + r];
    return out;
}

linker_tensor *linker_tensor_sum(const linker_tensor *input,
                                 char *error, size_t error_cap) {
    if (!input) {
        set_error(error, error_cap, "sum requires an input tensor");
        return NULL;
    }
    linker_tensor *out = result_tensor(0, NULL, input->requires_grad, NODE_SUM,
                                       (linker_tensor *)input, NULL, error, error_cap);
    if (!out)
        return NULL;
    double total = 0.0;
    for (size_t i = 0; i < input->numel; ++i)
        total += input->data[i];
    out->data[0] = (float)total;
    if (!isfinite(out->data[0])) {
        linker_tensor_release(out);
        set_error(error, error_cap, "sum produced a non-finite result");
        return NULL;
    }
    return out;
}

linker_tensor *linker_tensor_one_hot(const linker_tensor *ids, size_t classes,
                                     char *error, size_t error_cap) {
    if (!ids || ids->rank == 0 || ids->rank >= LINKER_TENSOR_MAX_DIMS ||
        classes == 0 || classes > LINKER_TENSOR_MAX_ELEMENTS) {
        set_error(error, error_cap, "one_hot requires a non-scalar id tensor and a positive class count");
        return NULL;
    }
    size_t shape[LINKER_TENSOR_MAX_DIMS] = {0};
    memcpy(shape, ids->shape, ids->rank * sizeof(*shape));
    shape[ids->rank] = classes;
    linker_tensor *out = tensor_alloc(ids->rank + 1, shape, 0, 0, error, error_cap);
    if (!out)
        return NULL;
    for (size_t i = 0; i < ids->numel; ++i) {
        float value = ids->data[i];
        long long id = (long long)value;
        if (value != (float)id || id < 0 || (size_t)id >= classes) {
            linker_tensor_release(out);
            set_error(error, error_cap, "one_hot ids must be integer-valued and within [0, classes)");
            return NULL;
        }
        float *row = out->data + i * classes;
        for (size_t c = 0; c < classes; ++c)
            row[c] = 0.0f;
        row[(size_t)id] = 1.0f;
    }
    return out;
}

linker_tensor *linker_tensor_argmax(const linker_tensor *input,
                                    char *error, size_t error_cap) {
    if (!input || input->rank == 0) {
        set_error(error, error_cap, "argmax requires a non-scalar tensor");
        return NULL;
    }
    size_t classes = input->shape[input->rank - 1];
    size_t groups = input->numel / classes;
    /* Like linear, leading axes fold into batch rows: output is [groups, 1]. */
    size_t shape[2] = {groups, 1};
    linker_tensor *out = tensor_alloc(2, shape, 0, 0, error, error_cap);
    if (!out)
        return NULL;
    for (size_t g = 0; g < groups; ++g) {
        size_t base = g * classes;
        size_t best = 0;
        for (size_t c = 1; c < classes; ++c)
            if (input->data[base + c] > input->data[base + best])
                best = c;
        out->data[g] = (float)best;
    }
    return out;
}

linker_tensor_status linker_tensor_get(const linker_tensor *tensor,
                                       const size_t *indices, size_t index_count,
                                       float *value, char *error, size_t error_cap) {
    if (!tensor || !value || index_count != tensor->rank ||
        (index_count && !indices)) {
        set_error(error, error_cap, "tensor index rank does not match tensor rank");
        return LINKER_TENSOR_INVALID_ARGUMENT;
    }
    size_t strides[LINKER_TENSOR_MAX_DIMS] = {0};
    make_strides(tensor->rank, tensor->shape, strides);
    size_t offset = 0;
    for (size_t axis = 0; axis < tensor->rank; ++axis) {
        if (indices[axis] >= tensor->shape[axis]) {
            set_error(error, error_cap, "tensor index is out of bounds");
            return LINKER_TENSOR_SHAPE_ERROR;
        }
        offset += indices[axis] * strides[axis];
    }
    *value = tensor->data[offset];
    return LINKER_TENSOR_OK;
}

typedef struct graph_frame {
    linker_tensor *tensor;
    int expanded;
} graph_frame;

typedef struct tensor_work {
    linker_tensor *tensor;
    float *delta;
} tensor_work;

typedef struct graph_vectors {
    graph_frame *stack;
    size_t stack_len, stack_cap;
    linker_tensor **topo;
    size_t topo_len, topo_cap;
} graph_vectors;

static int push_frame(graph_vectors *v, linker_tensor *t, int expanded) {
    if (v->stack_len == v->stack_cap) {
        size_t cap = v->stack_cap ? v->stack_cap * 2 : 64;
        graph_frame *next = (graph_frame *)realloc(v->stack, cap * sizeof(*next));
        if (!next) return 0;
        v->stack = next; v->stack_cap = cap;
    }
    v->stack[v->stack_len++] = (graph_frame){t, expanded};
    return 1;
}

static int push_topo(graph_vectors *v, linker_tensor *t) {
    if (v->topo_len == v->topo_cap) {
        size_t cap = v->topo_cap ? v->topo_cap * 2 : 64;
        if (cap > LINKER_GRAPH_NODE_LIMIT) return 0;
        linker_tensor **next = (linker_tensor **)realloc(v->topo, cap * sizeof(*next));
        if (!next) return 0;
        v->topo = next; v->topo_cap = cap;
    }
    v->topo[v->topo_len++] = t;
    return 1;
}

static size_t binary_input_offset(const linker_tensor *out, const linker_tensor *in,
                                  size_t flat) {
    size_t out_strides[LINKER_TENSOR_MAX_DIMS] = {0};
    size_t in_strides[LINKER_TENSOR_MAX_DIMS] = {0};
    make_strides(out->rank, out->shape, out_strides);
    make_strides(in->rank, in->shape, in_strides);
    size_t lead = out->rank - in->rank, offset = 0;
    for (size_t axis = 0; axis < out->rank; ++axis) {
        size_t coordinate = (flat / out_strides[axis]) % out->shape[axis];
        if (axis >= lead && in->shape[axis - lead] != 1)
            offset += coordinate * in_strides[axis - lead];
    }
    return offset;
}

static void add_delta(tensor_work *works, size_t count, linker_tensor *parent,
                      size_t index, float value) {
    if (!parent || !parent->requires_grad)
        return;
    size_t wi = parent->work_index;
    if (wi < count && works[wi].tensor == parent)
        works[wi].delta[index] += value;
}

linker_tensor_status linker_tensor_backward(linker_tensor *output,
                                           char *error, size_t error_cap) {
    if (!output || !output->requires_grad || !output->grad) {
        set_error(error, error_cap, "backward requires a differentiable output tensor");
        return LINKER_TENSOR_NOT_DIFFERENTIABLE;
    }
    if (output->numel != 1) {
        set_error(error, error_cap, "backward requires a scalar output; reduce the tensor first");
        return LINKER_TENSOR_SHAPE_ERROR;
    }
    graph_vectors graph = {0};
    uint64_t generation = atomic_fetch_add_explicit(&backward_generation, 1, memory_order_relaxed) + 1;
    if (generation == 0)
        generation = atomic_fetch_add_explicit(&backward_generation, 1, memory_order_relaxed) + 1;
    if (!push_frame(&graph, output, 0)) goto oom;
    while (graph.stack_len) {
        graph_frame frame = graph.stack[--graph.stack_len];
        linker_tensor *t = frame.tensor;
        if (frame.expanded) {
            if (!push_topo(&graph, t)) goto oom;
            continue;
        }
        if (t->visit_mark == generation)
            continue;
        t->visit_mark = generation;
        if (graph.topo_len >= LINKER_GRAPH_NODE_LIMIT) goto oom;
        if (!push_frame(&graph, t, 1)) goto oom;
        if (t->third && t->third->requires_grad && t->third->visit_mark != generation &&
            !push_frame(&graph, t->third, 0)) goto oom;
        if (t->right && t->right->requires_grad && t->right->visit_mark != generation &&
            !push_frame(&graph, t->right, 0)) goto oom;
        if (t->left && t->left->requires_grad && t->left->visit_mark != generation &&
            !push_frame(&graph, t->left, 0)) goto oom;
    }
    if (graph.topo_len == 0) {
        free(graph.stack); free(graph.topo);
        set_error(error, error_cap, "backward graph contains no output node");
        return LINKER_TENSOR_INVALID_ARGUMENT;
    }
    tensor_work *works = (tensor_work *)calloc(graph.topo_len, sizeof(*works));
    if (!works) goto oom;
    for (size_t i = 0; i < graph.topo_len; ++i) {
        works[i].tensor = graph.topo[i];
        works[i].tensor->work_index = i;
        if (works[i].tensor->requires_grad) {
            works[i].delta = (float *)calloc(works[i].tensor->numel, sizeof(float));
            if (!works[i].delta) {
                for (size_t j = 0; j < i; ++j) free(works[j].delta);
                free(works);
                goto oom;
            }
        }
    }
    if (!works[graph.topo_len - 1].delta) {
        for (size_t i = 0; i < graph.topo_len; ++i) free(works[i].delta);
        free(works); free(graph.stack); free(graph.topo);
        set_error(error, error_cap, "backward output is not differentiable");
        return LINKER_TENSOR_NOT_DIFFERENTIABLE;
    }
    works[graph.topo_len - 1].delta[0] = 1.0f;
    for (size_t rev = graph.topo_len; rev > 0; --rev) {
        size_t i = rev - 1;
        linker_tensor *t = works[i].tensor;
        float *delta = works[i].delta;
        if (!delta) continue;
        linker_tensor *a = t->left, *b = t->right, *c = t->third;
        if (!a) continue;
        if (t->op >= NODE_ADD && t->op <= NODE_DIV) {
            for (size_t k = 0; k < t->numel; ++k) {
                size_t ai = binary_input_offset(t, a, k);
                size_t bi = binary_input_offset(t, b, k);
                float g = delta[k], av = a->data[ai], bv = b->data[bi];
                switch (t->op) {
                    case NODE_ADD: add_delta(works, graph.topo_len, a, ai, g); add_delta(works, graph.topo_len, b, bi, g); break;
                    case NODE_SUB: add_delta(works, graph.topo_len, a, ai, g); add_delta(works, graph.topo_len, b, bi, -g); break;
                    case NODE_MUL: add_delta(works, graph.topo_len, a, ai, g * bv); add_delta(works, graph.topo_len, b, bi, g * av); break;
                    case NODE_DIV: add_delta(works, graph.topo_len, a, ai, g / bv); add_delta(works, graph.topo_len, b, bi, -g * av / (bv * bv)); break;
                    default: break;
                }
            }
        } else if (t->op == NODE_MATMUL) {
            size_t rows = a->shape[0], inner = a->shape[1], cols = b->shape[1];
            for (size_t r = 0; r < rows; ++r)
                for (size_t k = 0; k < inner; ++k)
                    for (size_t c = 0; c < cols; ++c) {
                        float g = delta[r * cols + c];
                        add_delta(works, graph.topo_len, a, r * inner + k, g * b->data[k * cols + c]);
                        add_delta(works, graph.topo_len, b, k * cols + c, a->data[r * inner + k] * g);
                    }
        } else if (t->op == NODE_RELU || t->op == NODE_SIGMOID ||
                   t->op == NODE_TANH || t->op == NODE_GELU ||
                   t->op == NODE_SILU || t->op == NODE_EXP ||
                   t->op == NODE_LOG || t->op == NODE_SQRT ||
                   t->op == NODE_RECIPROCAL) {
            const float inv_sqrt_two = 0.7071067811865475f;
            const float inv_sqrt_two_pi = 0.3989422804014327f;
            for (size_t k = 0; k < t->numel; ++k) {
                float x = a->data[k], derivative;
                if (t->op == NODE_RELU) derivative = x > 0.0f ? 1.0f : 0.0f;
                else if (t->op == NODE_SIGMOID) derivative = t->data[k] * (1.0f - t->data[k]);
                else if (t->op == NODE_TANH) derivative = 1.0f - t->data[k] * t->data[k];
                else if (t->op == NODE_GELU)
                    derivative = 0.5f * (1.0f + erff(x * inv_sqrt_two)) +
                                 x * inv_sqrt_two_pi * expf(-0.5f * x * x);
                else if (t->op == NODE_SILU) {
                    float sigmoid = x >= 0.0f ? 1.0f / (1.0f + expf(-x)) :
                                    expf(x) / (1.0f + expf(x));
                    derivative = sigmoid + x * sigmoid * (1.0f - sigmoid);
                } else if (t->op == NODE_EXP) derivative = t->data[k];
                else if (t->op == NODE_LOG) derivative = 1.0f / x;
                else if (t->op == NODE_SQRT) derivative = 0.5f / t->data[k];
                else derivative = -t->data[k] * t->data[k];
                add_delta(works, graph.topo_len, a, k, delta[k] * derivative);
            }
        } else if (t->op == NODE_RESHAPE) {
            for (size_t k = 0; k < t->numel; ++k)
                add_delta(works, graph.topo_len, a, k, delta[k]);
        } else if (t->op == NODE_TRANSPOSE) {
            size_t rows = a->shape[0], cols = a->shape[1];
            for (size_t r = 0; r < cols; ++r)
                for (size_t c = 0; c < rows; ++c)
                    add_delta(works, graph.topo_len, a, c * cols + r,
                              delta[r * rows + c]);
        } else if (t->op == NODE_SUM) {
            for (size_t k = 0; k < a->numel; ++k)
                add_delta(works, graph.topo_len, a, k, delta[0]);
        } else if (t->op == NODE_SLICE) {
            size_t out_strides[LINKER_TENSOR_MAX_DIMS] = {0};
            size_t in_strides[LINKER_TENSOR_MAX_DIMS] = {0};
            make_strides(t->rank, t->shape, out_strides);
            make_strides(a->rank, a->shape, in_strides);
            for (size_t flat = 0; flat < t->numel; ++flat) {
                size_t index = 0;
                for (size_t d = 0; d < t->rank; ++d) {
                    size_t coordinate = (flat / out_strides[d]) % t->shape[d];
                    if (d == t->slice_axis)
                        coordinate = t->slice_start + coordinate * t->slice_step;
                    index += coordinate * in_strides[d];
                }
                add_delta(works, graph.topo_len, a, index, delta[flat]);
            }
        } else if (t->op == NODE_LAYER_NORM || t->op == NODE_RMS_NORM) {
            size_t width = t->shape[t->rank - 1], groups = t->numel / width;
            int rms = t->op == NODE_RMS_NORM;
            for (size_t group = 0; group < groups; ++group) {
                size_t base = group * width;
                double mean = 0.0, second_moment = 0.0;
                if (!rms) {
                    for (size_t j = 0; j < width; ++j) mean += a->data[base + j];
                    mean /= (double)width;
                }
                for (size_t j = 0; j < width; ++j) {
                    double centered = (double)a->data[base + j] - mean;
                    second_moment += rms ? (double)a->data[base + j] * a->data[base + j] :
                                           centered * centered;
                }
                second_moment /= (double)width;
                double inverse_std = 1.0 / sqrt(second_moment + t->epsilon);
                double sum_dy = 0.0, sum_dy_xhat = 0.0;
                for (size_t j = 0; j < width; ++j) {
                    size_t k = base + j;
                    double xhat = rms ? (double)a->data[k] * inverse_std :
                                        ((double)a->data[k] - mean) * inverse_std;
                    double gamma = b ? b->data[binary_input_offset(t, b, k)] : 1.0;
                    double dy = (double)delta[k] * gamma;
                    sum_dy += dy;
                    sum_dy_xhat += dy * xhat;
                }
                for (size_t j = 0; j < width; ++j) {
                    size_t k = base + j;
                    double xhat = rms ? (double)a->data[k] * inverse_std :
                                        ((double)a->data[k] - mean) * inverse_std;
                    double gamma = b ? b->data[binary_input_offset(t, b, k)] : 1.0;
                    double dy = (double)delta[k] * gamma;
                    double dx = rms ? inverse_std * (dy - xhat * sum_dy_xhat / width) :
                        inverse_std * (dy - sum_dy / width - xhat * sum_dy_xhat / width);
                    add_delta(works, graph.topo_len, a, k, (float)dx);
                    if (b)
                        add_delta(works, graph.topo_len, b,
                                  binary_input_offset(t, b, k),
                                  (float)((double)delta[k] * xhat));
                    if (c)
                        add_delta(works, graph.topo_len, c,
                                  binary_input_offset(t, c, k), delta[k]);
                }
            }
        } else if (t->op == NODE_SOFTMAX || t->op == NODE_LOG_SOFTMAX) {
            size_t classes = t->shape[t->rank - 1], groups = t->numel / classes;
            for (size_t g = 0; g < groups; ++g) {
                size_t base = g * classes;
                float sum_delta = 0.0f, dot = 0.0f;
                for (size_t c = 0; c < classes; ++c) {
                    sum_delta += delta[base + c];
                    if (t->op == NODE_SOFTMAX)
                        dot += delta[base + c] * t->data[base + c];
                }
                for (size_t c = 0; c < classes; ++c) {
                    float probability = t->op == NODE_SOFTMAX ? t->data[base + c] :
                                        expf(t->data[base + c]);
                    float grad = t->op == NODE_SOFTMAX ?
                        probability * (delta[base + c] - dot) :
                        delta[base + c] - probability * sum_delta;
                    add_delta(works, graph.topo_len, a, base + c, grad);
                }
            }
        } else if (t->op == NODE_MSE) {
            size_t n = a->numel;
            float scale = 2.0f * delta[0] / (float)n;
            for (size_t k = 0; k < n; ++k) {
                float diff = a->data[k] - b->data[k];
                add_delta(works, graph.topo_len, a, k, scale * diff);
                add_delta(works, graph.topo_len, b, k, -scale * diff);
            }
        } else if (t->op == NODE_CROSS_ENTROPY) {
            size_t classes = a->shape[a->rank - 1], groups = a->numel / classes;
            for (size_t g = 0; g < groups; ++g) {
                size_t base = g * classes;
                float max_value = a->data[base], sum_exp = 0.0f;
                for (size_t c = 1; c < classes; ++c)
                    if (a->data[base + c] > max_value) max_value = a->data[base + c];
                for (size_t c = 0; c < classes; ++c) sum_exp += expf(a->data[base + c] - max_value);
                float log_partition = max_value + logf(sum_exp);
                for (size_t c = 0; c < classes; ++c) {
                    float prob = expf(a->data[base + c] - max_value) / sum_exp;
                    add_delta(works, graph.topo_len, a, base + c,
                              delta[0] * (prob - b->data[base + c]) / (float)groups);
                    if (b->requires_grad)
                        add_delta(works, graph.topo_len, b, base + c,
                                  delta[0] * (log_partition - a->data[base + c]) /
                                  (float)groups);
                }
            }
        }
    }
    for (size_t i = 0; i < graph.topo_len; ++i) {
        if (!works[i].delta) continue;
        linker_tensor *t = works[i].tensor;
        for (size_t k = 0; k < t->numel; ++k) {
            if (!isfinite(works[i].delta[k]) || !isfinite(t->grad[k] + works[i].delta[k])) {
                for (size_t j = 0; j < graph.topo_len; ++j) free(works[j].delta);
                free(works); free(graph.stack); free(graph.topo);
                set_error(error, error_cap, "backward produced a non-finite gradient");
                return LINKER_TENSOR_NUMERIC_ERROR;
            }
        }
    }
    for (size_t i = 0; i < graph.topo_len; ++i) {
        if (!works[i].delta) continue;
        linker_tensor *t = works[i].tensor;
        for (size_t k = 0; k < t->numel; ++k)
            t->grad[k] += works[i].delta[k];
    }
    for (size_t i = 0; i < graph.topo_len; ++i) free(works[i].delta);
    free(works); free(graph.stack); free(graph.topo);
    return LINKER_TENSOR_OK;

oom:
    free(graph.stack); free(graph.topo);
    set_error(error, error_cap, "out of memory or graph too large during backward");
    return LINKER_TENSOR_OUT_OF_MEMORY;
}

linker_tensor_status linker_tensor_zero_grad(linker_tensor *tensor,
                                             char *error, size_t error_cap) {
    if (!tensor || !tensor->requires_grad || !tensor->grad) {
        set_error(error, error_cap, "zero_grad requires a differentiable tensor");
        return LINKER_TENSOR_NOT_DIFFERENTIABLE;
    }
    memset(tensor->grad, 0, tensor->numel * sizeof(*tensor->grad));
    return LINKER_TENSOR_OK;
}

linker_tensor_status linker_tensor_sgd_step(linker_tensor *parameter, float learning_rate,
                                            char *error, size_t error_cap) {
    if (!parameter || !parameter->is_parameter || !parameter->requires_grad || !parameter->grad) {
        set_error(error, error_cap, "SGD step requires a trainable parameter tensor");
        return LINKER_TENSOR_INVALID_ARGUMENT;
    }
    if (!isfinite(learning_rate) || learning_rate <= 0.0f) {
        set_error(error, error_cap, "SGD learning rate must be a positive finite number");
        return LINKER_TENSOR_INVALID_ARGUMENT;
    }
    for (size_t i = 0; i < parameter->numel; ++i) {
        if (!isfinite(parameter->data[i] - learning_rate * parameter->grad[i])) {
            set_error(error, error_cap, "SGD update would produce a non-finite parameter");
            return LINKER_TENSOR_NUMERIC_ERROR;
        }
    }
    for (size_t i = 0; i < parameter->numel; ++i)
        parameter->data[i] -= learning_rate * parameter->grad[i];
    return LINKER_TENSOR_OK;
}

linker_tensor_status linker_tensor_mark_parameter(linker_tensor *tensor,
                                                  char *error, size_t error_cap) {
    if (!tensor) {
        set_error(error, error_cap, "mark_parameter requires a tensor");
        return LINKER_TENSOR_INVALID_ARGUMENT;
    }
    if (!tensor->requires_grad) {
        tensor->grad = (float *)calloc(tensor->numel, sizeof(*tensor->grad));
        if (!tensor->grad) {
            set_error(error, error_cap, "out of memory allocating tensor gradients");
            return LINKER_TENSOR_OUT_OF_MEMORY;
        }
        tensor->requires_grad = 1;
    }
    tensor->is_parameter = 1;
    return LINKER_TENSOR_OK;
}

linker_tensor_status linker_tensor_clip_grad_norm(linker_tensor *parameter, float max_norm,
                                                  char *error, size_t error_cap) {
    if (!parameter || !parameter->requires_grad || !parameter->grad) {
        set_error(error, error_cap, "clip_grad_norm requires a differentiable tensor");
        return LINKER_TENSOR_NOT_DIFFERENTIABLE;
    }
    if (!isfinite(max_norm) || max_norm < 0.0f) {
        set_error(error, error_cap, "clip_grad_norm requires a nonnegative finite max_norm");
        return LINKER_TENSOR_INVALID_ARGUMENT;
    }
    double total = 0.0;
    for (size_t i = 0; i < parameter->numel; ++i) {
        double gradient = parameter->grad[i];
        total += gradient * gradient;
    }
    double norm = sqrt(total);
    if (!isfinite(norm)) {
        set_error(error, error_cap, "gradient norm is not finite");
        return LINKER_TENSOR_NUMERIC_ERROR;
    }
    if (norm > (double)max_norm) {
        float scale = (float)((double)max_norm / norm);
        for (size_t i = 0; i < parameter->numel; ++i)
            parameter->grad[i] *= scale;
    }
    return LINKER_TENSOR_OK;
}

static linker_tensor_status optimizer_adam_update(linker_tensor *parameter,
                                                  float learning_rate,
                                                  float weight_decay, int decoupled,
                                                  char *error, size_t error_cap) {
    if (!parameter || !parameter->is_parameter || !parameter->requires_grad || !parameter->grad) {
        set_error(error, error_cap, "Adam update requires a trainable parameter tensor");
        return LINKER_TENSOR_INVALID_ARGUMENT;
    }
    if (!isfinite(learning_rate) || learning_rate <= 0.0f ||
        !isfinite(weight_decay) || weight_decay < 0.0f) {
        set_error(error, error_cap, "Adam update requires a positive learning rate and nonnegative decay");
        return LINKER_TENSOR_INVALID_ARGUMENT;
    }
    if (!parameter->adam_m || !parameter->adam_v) {
        free(parameter->adam_m);
        free(parameter->adam_v);
        parameter->adam_m = (float *)calloc(parameter->numel, sizeof(*parameter->adam_m));
        parameter->adam_v = (float *)calloc(parameter->numel, sizeof(*parameter->adam_v));
        if (!parameter->adam_m || !parameter->adam_v) {
            free(parameter->adam_m);
            free(parameter->adam_v);
            parameter->adam_m = NULL;
            parameter->adam_v = NULL;
            parameter->adam_steps = 0;
            set_error(error, error_cap, "out of memory allocating Adam state");
            return LINKER_TENSOR_OUT_OF_MEMORY;
        }
        parameter->adam_steps = 0;
    }
    if (parameter->adam_steps == UINT32_MAX) {
        set_error(error, error_cap, "Adam step counter exhausted for this parameter");
        return LINKER_TENSOR_NUMERIC_ERROR;
    }
    const double beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8;
    double t = (double)parameter->adam_steps + 1.0;
    double bias1 = 1.0 - pow(beta1, t);
    double bias2 = 1.0 - pow(beta2, t);
    /* Validate every update before committing any state so a rejected step
     * cannot leave partially updated parameters or moment buffers behind. */
    float *next_m = (float *)malloc(parameter->numel * sizeof(*next_m));
    float *next_v = (float *)malloc(parameter->numel * sizeof(*next_v));
    float *next_data = (float *)malloc(parameter->numel * sizeof(*next_data));
    if (!next_m || !next_v || !next_data) {
        free(next_m); free(next_v); free(next_data);
        set_error(error, error_cap, "out of memory validating the Adam update");
        return LINKER_TENSOR_OUT_OF_MEMORY;
    }
    linker_tensor_status status = LINKER_TENSOR_OK;
    const char *message = "Adam update produced a non-finite state";
    for (size_t i = 0; i < parameter->numel && status == LINKER_TENSOR_OK; ++i) {
        double gradient = parameter->grad[i];
        double value = parameter->data[i];
        if (!isfinite(gradient) || !isfinite(value)) {
            status = LINKER_TENSOR_NUMERIC_ERROR;
            break;
        }
        if (decoupled && weight_decay > 0.0f)
            value -= (double)learning_rate * (double)weight_decay * value;
        double m = beta1 * parameter->adam_m[i] + (1.0 - beta1) * gradient;
        double v = beta2 * parameter->adam_v[i] + (1.0 - beta2) * gradient * gradient;
        double mhat = m / bias1;
        double vhat = v / bias2;
        double updated = value - (double)learning_rate * mhat / (sqrt(vhat) + epsilon);
        if (!isfinite(m) || !isfinite(v) || !isfinite(updated)) {
            status = LINKER_TENSOR_NUMERIC_ERROR;
            break;
        }
        next_m[i] = (float)m;
        next_v[i] = (float)v;
        next_data[i] = (float)updated;
    }
    if (status == LINKER_TENSOR_OK) {
        memcpy(parameter->adam_m, next_m, parameter->numel * sizeof(*next_m));
        memcpy(parameter->adam_v, next_v, parameter->numel * sizeof(*next_v));
        memcpy(parameter->data, next_data, parameter->numel * sizeof(*next_data));
        parameter->adam_steps += 1;
    } else {
        set_error(error, error_cap, message);
    }
    free(next_m);
    free(next_v);
    free(next_data);
    return status;
}

linker_tensor_status linker_tensor_adam_step(linker_tensor *parameter, float learning_rate,
                                             char *error, size_t error_cap) {
    return optimizer_adam_update(parameter, learning_rate, 0.0f, 0, error, error_cap);
}

linker_tensor_status linker_tensor_adamw_step(linker_tensor *parameter, float learning_rate,
                                              float weight_decay,
                                              char *error, size_t error_cap) {
    return optimizer_adam_update(parameter, learning_rate, weight_decay, 1, error, error_cap);
}

static uint32_t read_u32_le(const unsigned char *bytes) {
    return (uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) |
           ((uint32_t)bytes[2] << 16) | ((uint32_t)bytes[3] << 24);
}

static void write_u32_le(unsigned char *bytes, uint32_t value) {
    bytes[0] = (unsigned char)(value & 0xffu);
    bytes[1] = (unsigned char)((value >> 8) & 0xffu);
    bytes[2] = (unsigned char)((value >> 16) & 0xffu);
    bytes[3] = (unsigned char)((value >> 24) & 0xffu);
}

static float read_f32_le(const unsigned char *bytes) {
    uint32_t bits = read_u32_le(bytes);
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static void write_f32_le(unsigned char *bytes, float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    write_u32_le(bytes, bits);
}

linker_tensor *linker_tensor_from_file(const char *path,
                                       char *error, size_t error_cap) {
    if (!path || !path[0]) {
        set_error(error, error_cap, "tensor_from_file requires a path");
        return NULL;
    }
    FILE *file = fopen(path, "rb");
    if (!file) {
        set_error(error, error_cap, "tensor_from_file cannot open the file");
        return NULL;
    }
    unsigned char header[8];
    if (fread(header, 1, sizeof(header), file) != sizeof(header) ||
        memcmp(header, "MZT1", 4) != 0) {
        fclose(file);
        set_error(error, error_cap, "tensor_from_file expects MZT/1 data");
        return NULL;
    }
    uint32_t rank = read_u32_le(header + 4);
    if (rank == 0 || rank > LINKER_TENSOR_MAX_DIMS) {
        fclose(file);
        set_error(error, error_cap, "tensor_from_file rank is out of range");
        return NULL;
    }
    unsigned char dim_bytes[LINKER_TENSOR_MAX_DIMS * 4];
    if (fread(dim_bytes, 1, rank * 4, file) != rank * 4) {
        fclose(file);
        set_error(error, error_cap, "tensor_from_file header is truncated");
        return NULL;
    }
    size_t shape[LINKER_TENSOR_MAX_DIMS] = {0};
    size_t numel = 1;
    for (size_t i = 0; i < rank; ++i) {
        uint32_t dim = read_u32_le(dim_bytes + i * 4);
        if (dim == 0 || numel > LINKER_TENSOR_MAX_ELEMENTS / dim) {
            fclose(file);
            set_error(error, error_cap, "tensor_from_file shape is invalid or too large");
            return NULL;
        }
        shape[i] = dim;
        numel *= dim;
    }
    unsigned char *payload = (unsigned char *)malloc(numel * 4);
    if (!payload) {
        fclose(file);
        set_error(error, error_cap, "out of memory reading tensor data");
        return NULL;
    }
    size_t read = fread(payload, 1, numel * 4, file);
    int trailing = read == numel * 4 && fgetc(file) != EOF;
    fclose(file);
    if (read != numel * 4) {
        free(payload);
        set_error(error, error_cap, "tensor_from_file payload is truncated");
        return NULL;
    }
    if (trailing) {
        free(payload);
        set_error(error, error_cap, "tensor_from_file found unexpected trailing bytes");
        return NULL;
    }
    float *data = (float *)malloc(numel * sizeof(*data));
    if (!data) {
        free(payload);
        set_error(error, error_cap, "out of memory reading tensor data");
        return NULL;
    }
    for (size_t i = 0; i < numel; ++i)
        data[i] = read_f32_le(payload + i * 4);
    free(payload);
    linker_tensor *tensor = linker_tensor_new(data, rank, shape, 0, 0,
                                              error, error_cap);
    free(data);
    return tensor;
}

linker_tensor_status linker_tensor_to_file(const linker_tensor *tensor, const char *path,
                                           char *error, size_t error_cap) {
    if (!tensor || !path || !path[0]) {
        set_error(error, error_cap, "tensor_to_file requires a tensor and a path");
        return LINKER_TENSOR_INVALID_ARGUMENT;
    }
    for (size_t i = 0; i < tensor->numel; ++i) {
        if (!isfinite(tensor->data[i])) {
            set_error(error, error_cap, "tensor_to_file data must contain finite float32 values");
            return LINKER_TENSOR_NUMERIC_ERROR;
        }
    }
    FILE *file = fopen(path, "wb");
    if (!file) {
        set_error(error, error_cap, "tensor_to_file cannot open the file");
        return LINKER_TENSOR_INVALID_ARGUMENT;
    }
    unsigned char header[8];
    memcpy(header, "MZT1", 4);
    write_u32_le(header + 4, (uint32_t)tensor->rank);
    unsigned char dim_bytes[LINKER_TENSOR_MAX_DIMS * 4] = {0};
    for (size_t i = 0; i < tensor->rank; ++i)
        write_u32_le(dim_bytes + i * 4, (uint32_t)tensor->shape[i]);
    size_t written = fwrite(header, 1, sizeof(header), file);
    written += fwrite(dim_bytes, 1, tensor->rank * 4, file);
    int failed = written != sizeof(header) + tensor->rank * 4;
    for (size_t i = 0; i < tensor->numel && !failed; ++i) {
        unsigned char cell[4];
        write_f32_le(cell, tensor->data[i]);
        failed = fwrite(cell, 1, sizeof(cell), file) != sizeof(cell);
    }
    if (fclose(file) != 0)
        failed = 1;
    if (failed) {
        set_error(error, error_cap, "tensor_to_file could not write the file");
        return LINKER_TENSOR_INVALID_ARGUMENT;
    }
    return LINKER_TENSOR_OK;
}
