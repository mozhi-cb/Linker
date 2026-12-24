#include "linker.h"
#include "linker_tensor.h"
#include "mzx_abi.h"
#include "tensor_api.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define LINKER_VERSION "0.4.0"
#define MAX_MATRIX_ELEMENTS (16u * 1024u * 1024u)

static const mz_value *argument(const mz_value *args, size_t index) {
    if (!args || args->type != MZ_VALUE_ARRAY || index >= args->as.a.count)
        return NULL;
    return args->as.a.items[index];
}

static mz_value *failure(const char *message) {
    return mz_value_error_new(message);
}

static int number_value(const mz_value *value, double *out) {
    if (!value || !out)
        return 0;
    if (value->type == MZ_VALUE_INT)
        *out = (double)value->as.i;
    else if (value->type == MZ_VALUE_FLOAT)
        *out = value->as.f;
    else
        return 0;
    return isfinite(*out);
}

static mz_value *export_version(const mz_value *args, size_t argc) {
    (void)args;
    (void)argc;
    return mz_value_string_new("Linker " LINKER_VERSION " (MZX ABI 1, CPU)");
}

static mz_value *export_relu(const mz_value *args, size_t argc) {
    double value;
    const mz_value *input = argument(args, 0);
    if (argc != 1 || !number_value(input, &value))
        return failure("linker.relu: expected one finite number");
    if (input->type == MZ_VALUE_INT)
        return mz_value_int_new(input->as.i < 0 ? 0 : input->as.i);
    if (value <= 0.0)
        value = 0.0;
    return mz_value_float_new(value);
}

static mz_value *export_squared_error(const mz_value *args, size_t argc) {
    double prediction, target, difference, result;
    if (argc != 2 || !number_value(argument(args, 0), &prediction) ||
        !number_value(argument(args, 1), &target))
        return failure("linker.squared_error: expected two finite numbers");
    difference = prediction - target;
    result = difference * difference;
    if (!isfinite(result))
        return failure("linker.squared_error: result is not finite");
    return mz_value_float_new(result);
}

typedef struct {
    size_t rows;
    size_t cols;
    float *values;
} float_matrix;

static void matrix_clear(float_matrix *matrix) {
    if (!matrix)
        return;
    free(matrix->values);
    matrix->values = NULL;
    matrix->rows = 0;
    matrix->cols = 0;
}

static int read_matrix(const mz_value *value, float_matrix *out) {
    size_t rows, cols, count;
    float *values;
    if (!value || value->type != MZ_VALUE_ARRAY || value->as.a.count == 0)
        return 0;
    rows = value->as.a.count;
    if (rows > (size_t)INT32_MAX || !value->as.a.items[0] ||
        value->as.a.items[0]->type != MZ_VALUE_ARRAY)
        return 0;
    cols = value->as.a.items[0]->as.a.count;
    if (cols == 0 || cols > (size_t)INT32_MAX || rows > SIZE_MAX / cols)
        return 0;
    count = rows * cols;
    if (count > MAX_MATRIX_ELEMENTS || count > (size_t)INT32_MAX)
        return 0;
    values = (float *)malloc(count * sizeof(*values));
    if (!values)
        return -1;
    for (size_t r = 0; r < rows; ++r) {
        const mz_value *row = value->as.a.items[r];
        if (!row || row->type != MZ_VALUE_ARRAY || row->as.a.count != cols) {
            free(values);
            return 0;
        }
        for (size_t c = 0; c < cols; ++c) {
            double number;
            if (!number_value(row->as.a.items[c], &number) ||
                number > (double)3.402823466e+38 || number < -(double)3.402823466e+38) {
                free(values);
                return 0;
            }
            values[r * cols + c] = (float)number;
        }
    }
    out->rows = rows;
    out->cols = cols;
    out->values = values;
    return 1;
}

static mz_value *export_matmul(const mz_value *args, size_t argc) {
    float_matrix left = {0, 0, NULL};
    float_matrix right = {0, 0, NULL};
    float *result = NULL;
    mz_value *output = NULL;
    int left_ok, right_ok;
    if (argc != 2)
        return failure("linker.matmul: expected two 2-D arrays");
    left_ok = read_matrix(argument(args, 0), &left);
    if (left_ok <= 0)
        return failure(left_ok < 0 ? "linker.matmul: out of memory" :
                                     "linker.matmul: left input must be a non-empty rectangular numeric matrix");
    right_ok = read_matrix(argument(args, 1), &right);
    if (right_ok <= 0) {
        matrix_clear(&left);
        return failure(right_ok < 0 ? "linker.matmul: out of memory" :
                                       "linker.matmul: right input must be a non-empty rectangular numeric matrix");
    }
    if (left.cols != right.rows) {
        matrix_clear(&left);
        matrix_clear(&right);
        return failure("linker.matmul: inner matrix dimensions must match");
    }
    if (left.rows > SIZE_MAX / right.cols || left.rows * right.cols > MAX_MATRIX_ELEMENTS) {
        matrix_clear(&left);
        matrix_clear(&right);
        return failure("linker.matmul: output matrix is too large");
    }
    result = (float *)calloc(left.rows * right.cols, sizeof(*result));
    if (!result) {
        matrix_clear(&left);
        matrix_clear(&right);
        return failure("linker.matmul: out of memory");
    }
    if (linker_matmul_f32(left.values, right.values, result,
                          (int32_t)left.rows, (int32_t)left.cols,
                          (int32_t)right.cols) != LINKER_OK) {
        free(result);
        matrix_clear(&left);
        matrix_clear(&right);
        return failure("linker.matmul: native matrix kernel rejected the shape");
    }
    for (size_t i = 0; i < left.rows * right.cols; ++i) {
        if (!isfinite(result[i])) {
            free(result);
            matrix_clear(&left);
            matrix_clear(&right);
            return failure("linker.matmul: result contains a non-finite value");
        }
    }
    output = mz_value_array_new(left.rows);
    if (!output) {
        free(result);
        matrix_clear(&left);
        matrix_clear(&right);
        return failure("linker.matmul: out of memory");
    }
    for (size_t r = 0; r < left.rows; ++r) {
        mz_value *row = mz_value_array_new(right.cols);
        if (!row) {
            mz_value_free(output);
            output = NULL;
            break;
        }
        for (size_t c = 0; c < right.cols; ++c) {
            mz_value *cell = mz_value_float_new(result[r * right.cols + c]);
            if (!cell || !mz_value_array_push(row, cell)) {
                /* array_push takes ownership of cell, even on failure */
                mz_value_free(row);
                row = NULL;
                break;
            }
        }
        if (!row) {
            mz_value_free(output);
            output = NULL;
            break;
        }
        if (!mz_value_array_push(output, row)) {
            /* array_push takes ownership of row, even on failure */
            mz_value_free(output);
            output = NULL;
            break;
        }
    }
    free(result);
    matrix_clear(&left);
    matrix_clear(&right);
    return output ? output : failure("linker.matmul: out of memory");
}

static mz_value *export_cpu_backend(const mz_value *args, size_t argc) {
    (void)args;
    if (argc != 0)
        return failure("linker.cpu_backend: expected no arguments");
    return mz_value_string_new(linker_cpu_backend());
}

static const mz_export exports[] = {
    {"matmul", 2, export_matmul},
    {"relu", 1, export_relu},
    {"squared_error", 2, export_squared_error},
    {"version", 0, export_version},
    {"cpu_backend", 0, export_cpu_backend},
    {"tensor_create", 1, linker_mzx_tensor_create},
    {"tensor_parameter", 1, linker_mzx_tensor_parameter},
    {"tensor_zeros", 1, linker_mzx_tensor_zeros},
    {"tensor_data", 1, linker_mzx_tensor_data},
    {"tensor_shape", 1, linker_mzx_tensor_shape},
    {"tensor_grad", 1, linker_mzx_tensor_grad},
    {"tensor_free", 1, linker_mzx_tensor_free},
    {"tensor_free_all", 0, linker_mzx_tensor_free_all},
    {"tensor_live_count", 0, linker_mzx_tensor_live_count},
    {"tensor_add", 2, linker_mzx_tensor_binary_add},
    {"tensor_sub", 2, linker_mzx_tensor_binary_sub},
    {"tensor_mul", 2, linker_mzx_tensor_binary_mul},
    {"tensor_div", 2, linker_mzx_tensor_binary_div},
    {"tensor_matmul", 2, linker_mzx_tensor_matmul},
    {"tensor_reshape", 2, linker_mzx_tensor_reshape},
    {"tensor_slice", 5, linker_mzx_tensor_slice},
    {"tensor_get", 2, linker_mzx_tensor_get},
    {"tensor_relu", 1, linker_mzx_tensor_relu},
    {"tensor_sigmoid", 1, linker_mzx_tensor_sigmoid},
    {"tensor_tanh", 1, linker_mzx_tensor_tanh},
    {"tensor_softmax", 1, linker_mzx_tensor_softmax},
    {"tensor_log_softmax", 1, linker_mzx_tensor_log_softmax},
    {"tensor_gelu", 1, linker_mzx_tensor_gelu},
    {"tensor_silu", 1, linker_mzx_tensor_silu},
    {"tensor_exp", 1, linker_mzx_tensor_exp},
    {"tensor_log", 1, linker_mzx_tensor_log},
    {"tensor_sqrt", 1, linker_mzx_tensor_sqrt},
    {"tensor_reciprocal", 1, linker_mzx_tensor_reciprocal},
    {"tensor_layer_norm", 4, linker_mzx_tensor_layer_norm},
    {"tensor_rms_norm", 3, linker_mzx_tensor_rms_norm},
    {"tensor_mse", 2, linker_mzx_tensor_mse},
    {"tensor_cross_entropy", 2, linker_mzx_tensor_cross_entropy},
    {"tensor_linear", -1, linker_mzx_tensor_linear},
    {"tensor_backward", 1, linker_mzx_tensor_backward},
    {"tensor_zero_grad", 1, linker_mzx_tensor_zero_grad},
    {"optimizer_sgd_step", 2, linker_mzx_tensor_sgd_step},
    {"tensor_transpose", 1, linker_mzx_tensor_transpose},
    {"tensor_sum", 1, linker_mzx_tensor_sum},
    {"tensor_one_hot", 2, linker_mzx_tensor_one_hot},
    {"tensor_argmax", 1, linker_mzx_tensor_argmax},
    {"tensor_from_file", 1, linker_mzx_tensor_from_file},
    {"tensor_to_file", 2, linker_mzx_tensor_to_file},
    {"tensor_mark_parameter", 1, linker_mzx_tensor_mark_parameter},
    {"tensor_clip_grad_norm", 2, linker_mzx_tensor_clip_grad_norm},
    {"optimizer_adam_step", 2, linker_mzx_tensor_adam_step},
    {"optimizer_adamw_step", 3, linker_mzx_tensor_adamw_step},
};

const mz_module_desc *mz_module_init(void) {
    static const mz_module_desc descriptor = {
        "linker", LINKER_VERSION, MZX_ABI_VERSION,
        sizeof(exports) / sizeof(exports[0]), exports
    };
    return &descriptor;
}

void mz_module_shutdown(void) {
    linker_mzx_tensor_registry_shutdown();
}
