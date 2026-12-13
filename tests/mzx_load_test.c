#define _POSIX_C_SOURCE 200809L
#include "mzx_abi.h"

#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef const mz_module_desc *(*init_fn)(void);
typedef void (*free_fn)(mz_value *);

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
    init_symbol.object = dlsym(handle, "mz_module_init");
    free_symbol.object = dlsym(handle, "mz_value_free");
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
    CHECK(desc && strcmp(desc->version, "0.3.0") == 0, "module version is 0.3.0");
    CHECK(desc && desc->abi == MZX_ABI_VERSION, "module reports MZX ABI 1");
    CHECK(desc && desc->export_count == 4, "module exports four functions");
    const char *names[] = {"matmul", "relu", "squared_error", "version"};
    const int arities[] = {2, 1, 2, 0};
    for (size_t i = 0; i < 4; ++i) {
        const mz_export *exported = find_export(desc, names[i]);
        CHECK(exported && exported->arity == arities[i] && exported->fn,
              "manifest export exists with declared arity");
    }

    mz_value *value = invoke0(desc, "version");
    CHECK(value && value->type == MZ_VALUE_STRING &&
          strcmp(value->as.s.ptr, "Linker 0.3.0 (MZX ABI 1, CPU)") == 0,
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

    if (failures == 0)
        puts("MZX module ABI tests passed");
    dlclose(handle);
    return failures ? 1 : 0;
}
