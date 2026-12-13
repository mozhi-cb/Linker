#define _POSIX_C_SOURCE 200809L
#include "mzx_abi.h"

#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef const mz_module_desc *(*init_fn)(void);
typedef void (*free_fn)(mz_value *);
typedef void (*shutdown_fn)(void);

static int failures = 0;
#define CHECK(condition, message) do { \
    if (!(condition)) { fprintf(stderr, "FAIL: %s\n", message); failures++; } \
} while (0)

static const mz_export *find_export(const mz_module_desc *desc, const char *name) {
    for (size_t i = 0; i < desc->export_count; ++i) {
        if (strcmp(desc->exports[i].name, name) == 0)
            return &desc->exports[i];
    }
    return NULL;
}

static mz_value *invoke(const mz_module_desc *desc, const char *name,
                        mz_value **items, size_t count) {
    const mz_export *exported = find_export(desc, name);
    mz_value *args = mz_value_array_new(count);
    if (!exported || !args) {
        mz_value_free(args);
        return NULL;
    }
    for (size_t i = 0; i < count; ++i) {
        if (!mz_value_array_push(args, items[i])) {
            mz_value_free(args);
            return NULL;
        }
    }
    mz_value *result = exported->fn(args, count);
    mz_value_free(args);
    return result;
}

static mz_value *invoke0(const mz_module_desc *desc, const char *name) {
    return invoke(desc, name, NULL, 0);
}

static mz_value *invoke1(const mz_module_desc *desc, const char *name, mz_value *a) {
    mz_value *items[] = {a};
    return invoke(desc, name, items, 1);
}

static mz_value *invoke2(const mz_module_desc *desc, const char *name,
                         mz_value *a, mz_value *b) {
    mz_value *items[] = {a, b};
    return invoke(desc, name, items, 2);
}

static const mz_value *map_value(const mz_value *map, const char *key) {
    if (!map || map->type != MZ_VALUE_MAP) return NULL;
    for (size_t i = 0; i < map->as.m.count; ++i)
        if (strcmp(map->as.m.keys[i], key) == 0) return map->as.m.values[i];
    return NULL;
}

static mz_value *clone_handle(const mz_value *handle) {
    const mz_value *tag = map_value(handle, "__linker_tensor");
    const mz_value *id = map_value(handle, "handle");
    if (!tag || !id || tag->type != MZ_VALUE_BOOL || id->type != MZ_VALUE_INT)
        return NULL;
    mz_value *copy = mz_value_map_new(2);
    if (!copy || !mz_value_map_set(copy, "__linker_tensor", mz_value_bool_new(tag->as.b)) ||
        !mz_value_map_set(copy, "handle", mz_value_int_new(id->as.i))) {
        mz_value_free(copy);
        return NULL;
    }
    return copy;
}

static mz_value *matrix2x2(float a, float b, float c, float d) {
    mz_value *matrix = mz_value_array_new(2);
    mz_value *row0 = mz_value_array_new(2);
    mz_value *row1 = mz_value_array_new(2);
    if (!matrix || !row0 || !row1) {
        mz_value_free(matrix);
        mz_value_free(row0);
        mz_value_free(row1);
        return NULL;
    }
    if (!mz_value_array_push(row0, mz_value_float_new(a)) ||
        !mz_value_array_push(row0, mz_value_float_new(b)) ||
        !mz_value_array_push(row1, mz_value_float_new(c)) ||
        !mz_value_array_push(row1, mz_value_float_new(d))) {
        mz_value_free(matrix);
        mz_value_free(row0);
        mz_value_free(row1);
        return NULL;
    }
    if (!mz_value_array_push(matrix, row0)) {
        mz_value_free(matrix);
        mz_value_free(row1);
        return NULL;
    }
    if (!mz_value_array_push(matrix, row1)) {
        mz_value_free(matrix);
        return NULL;
    }
    return matrix;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <module.so>\n", argv[0]);
        return 2;
    }
    void *handle = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        fprintf(stderr, "dlopen: %s\n", dlerror());
        return 2;
    }
    union { void *object; init_fn function; } init_symbol;
    union { void *object; free_fn function; } free_symbol;
    union { void *object; shutdown_fn function; } shutdown_symbol;
    init_symbol.object = dlsym(handle, "mz_module_init");
    free_symbol.object = dlsym(handle, "mz_value_free");
    shutdown_symbol.object = dlsym(handle, "mz_module_shutdown");
    init_fn init = init_symbol.function;
    free_fn module_free = free_symbol.function;
    CHECK(init != NULL, "module exports mz_module_init");
    CHECK(module_free != NULL, "module exports mz_value_free");
    if (!init || !module_free)
        return 2;

    const mz_module_desc *desc = init();
    CHECK(desc != NULL, "module returns a descriptor");
    if (!desc)
        return 2;
    CHECK(strcmp(desc->name, "linker") == 0, "module identity is linker");
    CHECK(desc && strcmp(desc->version, "0.4.0") == 0, "module version is 0.4.0");
    CHECK(desc && desc->abi == MZX_ABI_VERSION, "module reports MZX ABI 1");
    CHECK(desc && desc->export_count == 41, "module exports legacy and native tensor functions");
    const char *names[] = {"matmul", "relu", "squared_error", "version", "cpu_backend",
        "tensor_create", "tensor_parameter", "tensor_zeros", "tensor_data", "tensor_shape",
        "tensor_grad", "tensor_free", "tensor_free_all", "tensor_live_count", "tensor_add",
        "tensor_sub", "tensor_mul", "tensor_div", "tensor_matmul", "tensor_reshape",
        "tensor_slice", "tensor_get", "tensor_relu", "tensor_sigmoid", "tensor_tanh",
        "tensor_softmax", "tensor_log_softmax", "tensor_gelu", "tensor_silu", "tensor_exp",
        "tensor_log", "tensor_sqrt", "tensor_reciprocal", "tensor_layer_norm", "tensor_rms_norm",
        "tensor_mse", "tensor_cross_entropy", "tensor_linear", "tensor_backward",
        "tensor_zero_grad", "optimizer_sgd_step"};
    const int arities[] = {2, 1, 2, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 2, 2,
        2, 2, 2, 2, 5, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 4, 3, 2, 2, -1, 1, 1, 2};
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); ++i) {
        const mz_export *exported = find_export(desc, names[i]);
        CHECK(exported && exported->arity == arities[i] && exported->fn,
              "manifest export exists with declared arity");
    }

    mz_value *value = invoke0(desc, "version");
    CHECK(value && value->type == MZ_VALUE_STRING &&
          strcmp(value->as.s.ptr, "Linker 0.4.0 (MZX ABI 1, CPU)") == 0,
          "version returns the module version");
    module_free(value);

    value = invoke1(desc, "relu", mz_value_int_new(-3));
    CHECK(value && value->type == MZ_VALUE_INT && value->as.i == 0,
          "relu clamps negative integers");
    module_free(value);
    value = invoke1(desc, "relu", mz_value_float_new(2.5));
    CHECK(value && value->type == MZ_VALUE_FLOAT && value->as.f == 2.5,
          "relu preserves positive floats");
    module_free(value);

    value = invoke2(desc, "squared_error", mz_value_int_new(3), mz_value_int_new(2));
    CHECK(value && value->type == MZ_VALUE_FLOAT && fabs(value->as.f - 1.0) < 1e-12,
          "squared_error returns the squared difference");
    module_free(value);

    mz_value *left = matrix2x2(1, 2, 3, 4);
    mz_value *right = matrix2x2(5, 6, 7, 8);
    value = invoke2(desc, "matmul", left, right);
    CHECK(value && value->type == MZ_VALUE_ARRAY && value->as.a.count == 2,
          "matmul returns two rows");
    if (value && value->type == MZ_VALUE_ARRAY && value->as.a.count == 2) {
        const mz_value *row0 = value->as.a.items[0];
        const mz_value *row1 = value->as.a.items[1];
        CHECK(row0->type == MZ_VALUE_ARRAY && row0->as.a.count == 2 &&
              fabs(row0->as.a.items[0]->as.f - 19.0) < 1e-6 &&
              fabs(row0->as.a.items[1]->as.f - 22.0) < 1e-6,
              "matmul computes first output row");
        CHECK(row1->type == MZ_VALUE_ARRAY && row1->as.a.count == 2 &&
              fabs(row1->as.a.items[0]->as.f - 43.0) < 1e-6 &&
              fabs(row1->as.a.items[1]->as.f - 50.0) < 1e-6,
              "matmul computes second output row");
    }
    module_free(value);

    value = invoke2(desc, "matmul", matrix2x2(1, 2, 3, 4),
                    mz_value_array_new(0));
    CHECK(value && value->type == MZ_VALUE_ERROR,
          "matmul reports invalid shapes as a Mozhi error");
    module_free(value);

    mz_value *left_tensor = invoke2(desc, "tensor_create", matrix2x2(1, 2, 3, 4),
                                    mz_value_bool_new(1));
    mz_value *right_tensor = invoke2(desc, "tensor_create", matrix2x2(10, 20, 30, 40),
                                     mz_value_bool_new(0));
    CHECK(left_tensor && left_tensor->type == MZ_VALUE_MAP &&
          right_tensor && right_tensor->type == MZ_VALUE_MAP,
          "native tensor constructors return opaque handles");
    mz_value *sum_tensor = NULL;
    if (left_tensor && right_tensor)
        sum_tensor = invoke2(desc, "tensor_add", clone_handle(left_tensor),
                             clone_handle(right_tensor));
    CHECK(sum_tensor && sum_tensor->type == MZ_VALUE_MAP,
          "MZX tensor add returns a native tensor handle");
    value = sum_tensor ? invoke1(desc, "tensor_data", clone_handle(sum_tensor)) : NULL;
    CHECK(value && value->type == MZ_VALUE_ARRAY && value->as.a.count == 2 &&
          value->as.a.items[0]->as.a.items[0]->type == MZ_VALUE_FLOAT &&
          fabs(value->as.a.items[0]->as.a.items[0]->as.f - 11.0) < 1e-6 &&
          fabs(value->as.a.items[1]->as.a.items[1]->as.f - 44.0) < 1e-6,
          "MZX tensor data is a copied nested numeric array");
    module_free(value);
    mz_value *activation_tensor = left_tensor ? invoke1(desc, "tensor_gelu",
        clone_handle(left_tensor)) : NULL;
    CHECK(activation_tensor && activation_tensor->type == MZ_VALUE_MAP,
          "MZX extended unary activation returns a native handle");
    if (activation_tensor) {
        value = invoke1(desc, "tensor_free", clone_handle(activation_tensor));
        module_free(value);
        module_free(activation_tensor);
    }
    mz_value *norm_scale = invoke1(desc, "tensor_create",
        matrix2x2(1.0f, 1.0f, 1.0f, 1.0f));
    mz_value *norm_args[] = {left_tensor ? clone_handle(left_tensor) : NULL,
        norm_scale ? clone_handle(norm_scale) : NULL, mz_value_null_new(),
        mz_value_float_new(1e-5)};
    mz_value *normalized_tensor = left_tensor && norm_scale ?
        invoke(desc, "tensor_layer_norm", norm_args, 4) : NULL;
    CHECK(normalized_tensor && normalized_tensor->type == MZ_VALUE_MAP,
          "MZX layer normalization accepts input, scale, null bias, and epsilon");
    if (normalized_tensor) {
        value = invoke1(desc, "tensor_free", clone_handle(normalized_tensor));
        module_free(value);
        module_free(normalized_tensor);
    }
    if (norm_scale) {
        value = invoke1(desc, "tensor_free", norm_scale);
        module_free(value);
    }
    mz_value *indices = mz_value_array_new(2);
    if (indices) {
        mz_value_array_push(indices, mz_value_int_new(1));
        mz_value_array_push(indices, mz_value_int_new(0));
    }
    value = left_tensor && indices ? invoke2(desc, "tensor_get", clone_handle(left_tensor), indices) : NULL;
    CHECK(value && value->type == MZ_VALUE_FLOAT && fabs(value->as.f - 3.0) < 1e-6,
          "MZX tensor indexed access returns a native scalar");
    module_free(value);
    mz_value *slice_args[] = {clone_handle(left_tensor), mz_value_int_new(1),
        mz_value_int_new(0), mz_value_int_new(2), mz_value_int_new(2)};
    mz_value *slice_tensor = left_tensor ? invoke(desc, "tensor_slice", slice_args, 5) : NULL;
    value = slice_tensor ? invoke1(desc, "tensor_data", clone_handle(slice_tensor)) : NULL;
    CHECK(value && value->type == MZ_VALUE_ARRAY && value->as.a.count == 2 &&
          value->as.a.items[0]->as.a.count == 1 &&
          fabs(value->as.a.items[1]->as.a.items[0]->as.f - 3.0) < 1e-6,
          "MZX tensor strided slice creates an owned tensor");
    module_free(value);
    if (slice_tensor) {
        value = invoke1(desc, "tensor_free", clone_handle(slice_tensor));
        module_free(value);
        module_free(slice_tensor);
    }
    if (sum_tensor) {
        value = invoke1(desc, "tensor_free", clone_handle(sum_tensor));
        CHECK(value && value->type == MZ_VALUE_BOOL && value->as.b,
              "native tensor handles can be explicitly freed");
        module_free(value);
        module_free(sum_tensor);
    }
    if (left_tensor) {
        value = invoke1(desc, "tensor_free", left_tensor);
        module_free(value);
    }
    if (right_tensor) {
        value = invoke1(desc, "tensor_free", right_tensor);
        module_free(value);
    }
    value = invoke0(desc, "tensor_live_count");
    CHECK(value && value->type == MZ_VALUE_INT && value->as.i == 0,
          "tensor handle release frees the computation graph");
    module_free(value);

    if (failures == 0)
        puts("MZX module ABI tests passed");
    if (shutdown_symbol.function)
        shutdown_symbol.function();
    dlclose(handle);
    return failures ? 1 : 0;
}
