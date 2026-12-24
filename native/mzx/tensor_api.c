#include "tensor_api.h"
#include "linker_tensor.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HANDLE_TAG "__linker_tensor"
#define MAX_HANDLE_TABLE (1u << 22)

typedef struct handle_entry {
    uint64_t id;
    linker_tensor *tensor;
    unsigned char state; /* 0 empty, 1 occupied, 2 tombstone */
} handle_entry;

static handle_entry *handles;
static size_t handle_capacity;
static size_t handle_count;
static uint64_t next_handle = 1;
static atomic_flag handle_lock = ATOMIC_FLAG_INIT;

static void lock_handles(void) {
    while (atomic_flag_test_and_set_explicit(&handle_lock, memory_order_acquire)) { }
}
static void unlock_handles(void) {
    atomic_flag_clear_explicit(&handle_lock, memory_order_release);
}

static mz_value *api_error(const char *message) {
    return mz_value_error_new(message ? message : "linker: native tensor operation failed");
}

static const mz_value *arg_at(const mz_value *args, size_t index) {
    if (!args || args->type != MZ_VALUE_ARRAY || index >= args->as.a.count)
        return NULL;
    return args->as.a.items[index];
}

static const mz_value *map_get(const mz_value *map, const char *key) {
    if (!map || map->type != MZ_VALUE_MAP || !key)
        return NULL;
    for (size_t i = 0; i < map->as.m.count; ++i)
        if (map->as.m.keys[i] && strcmp(map->as.m.keys[i], key) == 0)
            return map->as.m.values[i];
    return NULL;
}

static uint64_t hash_handle(uint64_t id) {
    id ^= id >> 33;
    id *= UINT64_C(0xff51afd7ed558ccd);
    id ^= id >> 33;
    id *= UINT64_C(0xc4ceb9fe1a85ec53);
    return id ^ (id >> 33);
}

static int rehash_handles(size_t capacity) {
    handle_entry *next = (handle_entry *)calloc(capacity, sizeof(*next));
    if (!next)
        return 0;
    for (size_t i = 0; i < handle_capacity; ++i) {
        if (handles[i].state != 1)
            continue;
        size_t slot = (size_t)(hash_handle(handles[i].id) & (capacity - 1));
        while (next[slot].state == 1)
            slot = (slot + 1) & (capacity - 1);
        next[slot] = handles[i];
    }
    free(handles);
    handles = next;
    handle_capacity = capacity;
    return 1;
}

static int registry_insert(linker_tensor *tensor, uint64_t *id_out) {
    int ok = 0;
    lock_handles();
    for (int attempt = 0; attempt < 2 && !ok; ++attempt) {
        if (!handle_capacity && !rehash_handles(64))
            goto done;
        if ((handle_count + 1) * 10 >= handle_capacity * 7) {
            if (handle_capacity >= MAX_HANDLE_TABLE || !rehash_handles(handle_capacity * 2))
                goto done;
        }
        /* Bounded probe: stop at an empty slot, remember the first tombstone,
         * and never spin past the table size. Long-lived churn (train loops
         * insert and free handles every step) fills every slot with live
         * entries or tombstones, so an unbounded probe would spin forever. */
        uint64_t id = next_handle++;
        if (id == 0 || id > (uint64_t)LLONG_MAX)
            goto done;
        size_t slot = (size_t)(hash_handle(id) & (handle_capacity - 1));
        size_t tombstone = SIZE_MAX;
        size_t probes = 0;
        int found_empty = 0;
        while (probes < handle_capacity) {
            if (handles[slot].state == 0) {
                found_empty = 1;
                break;
            }
            if (handles[slot].state == 2 && tombstone == SIZE_MAX)
                tombstone = slot;
            slot = (slot + 1) & (handle_capacity - 1);
            ++probes;
        }
        if (!found_empty && tombstone == SIZE_MAX) {
            /* Every slot holds a live tensor: grow and retry once. */
            if (attempt == 0 && handle_capacity < MAX_HANDLE_TABLE &&
                rehash_handles(handle_capacity * 2))
                continue;
            goto done;
        }
        if (tombstone != SIZE_MAX)
            slot = tombstone;
        handles[slot].id = id;
        handles[slot].tensor = tensor; /* consumes caller's reference */
        handles[slot].state = 1;
        ++handle_count;
        *id_out = id;
        ok = 1;
    }
done:
    unlock_handles();
    return ok;
}

static size_t registry_find_locked(uint64_t id) {
    if (!handle_capacity || id == 0)
        return SIZE_MAX;
    size_t slot = (size_t)(hash_handle(id) & (handle_capacity - 1));
    for (size_t probes = 0; probes < handle_capacity; ++probes) {
        if (handles[slot].state == 0)
            return SIZE_MAX;
        if (handles[slot].state == 1 && handles[slot].id == id)
            return slot;
        slot = (slot + 1) & (handle_capacity - 1);
    }
    return SIZE_MAX;
}

static int read_handle_id(const mz_value *value, uint64_t *id_out) {
    const mz_value *tag = map_get(value, HANDLE_TAG);
    const mz_value *handle = map_get(value, "handle");
    if (!tag || tag->type != MZ_VALUE_BOOL || !tag->as.b ||
        !handle || handle->type != MZ_VALUE_INT || handle->as.i <= 0)
        return 0;
    *id_out = (uint64_t)handle->as.i;
    return 1;
}

static linker_tensor *registry_get_value(const mz_value *value) {
    uint64_t id;
    if (!read_handle_id(value, &id))
        return NULL;
    lock_handles();
    size_t slot = registry_find_locked(id);
    linker_tensor *tensor = slot == SIZE_MAX ? NULL : linker_tensor_retain(handles[slot].tensor);
    unlock_handles();
    return tensor;
}

static linker_tensor *registry_remove(uint64_t id) {
    lock_handles();
    size_t slot = registry_find_locked(id);
    linker_tensor *tensor = NULL;
    if (slot != SIZE_MAX) {
        tensor = handles[slot].tensor;
        handles[slot].tensor = NULL;
        handles[slot].state = 2;
        --handle_count;
    }
    unlock_handles();
    return tensor;
}

static mz_value *array_from_shape(const linker_tensor *tensor) {
    mz_value *array = mz_value_array_new(linker_tensor_rank(tensor));
    if (!array)
        return NULL;
    for (size_t axis = 0; axis < linker_tensor_rank(tensor); ++axis) {
        size_t dim = linker_tensor_dim(tensor, axis);
        if (dim > (size_t)LLONG_MAX ||
            !mz_value_array_push(array, mz_value_int_new((long long)dim))) {
            mz_value_free(array);
            return NULL;
        }
    }
    return array;
}

static mz_value *tensor_handle_value(linker_tensor *tensor) {
    uint64_t id;
    if (!registry_insert(tensor, &id)) {
        linker_tensor_release(tensor);
        return api_error("linker.tensor: unable to allocate a native handle");
    }
    mz_value *map = mz_value_map_new(5);
    if (!map) {
        linker_tensor_release(registry_remove(id));
        return api_error("linker.tensor: out of memory creating handle map");
    }
    if (!mz_value_map_set(map, HANDLE_TAG, mz_value_bool_new(1)) ||
        !mz_value_map_set(map, "handle", mz_value_int_new((long long)id)) ||
        !mz_value_map_set(map, "shape", array_from_shape(tensor)) ||
        !mz_value_map_set(map, "requires_grad", mz_value_bool_new(linker_tensor_requires_grad(tensor))) ||
        !mz_value_map_set(map, "parameter", mz_value_bool_new(linker_tensor_is_parameter(tensor)))) {
        mz_value_free(map);
        linker_tensor_release(registry_remove(id));
        return api_error("linker.tensor: out of memory creating handle metadata");
    }
    return map;
}

typedef struct tensor_input {
    size_t shape[LINKER_TENSOR_MAX_DIMS];
    size_t rank;
    size_t leaf_depth;
    int leaf_depth_known;
    float *data;
    size_t length;
    size_t capacity;
    char error[192];
} tensor_input;

static int append_input(tensor_input *input, float value) {
    if (input->length >= LINKER_TENSOR_MAX_ELEMENTS) {
        snprintf(input->error, sizeof(input->error), "tensor input exceeds maximum size");
        return 0;
    }
    if (input->length == input->capacity) {
        size_t cap = input->capacity ? input->capacity * 2 : 32;
        if (cap > LINKER_TENSOR_MAX_ELEMENTS) cap = LINKER_TENSOR_MAX_ELEMENTS;
        float *next = (float *)realloc(input->data, cap * sizeof(*next));
        if (!next) {
            snprintf(input->error, sizeof(input->error), "out of memory parsing tensor input");
            return 0;
        }
        input->data = next;
        input->capacity = cap;
    }
    input->data[input->length++] = value;
    return 1;
}

static int read_number(const mz_value *value, float *out) {
    double number;
    if (!value)
        return 0;
    if (value->type == MZ_VALUE_INT)
        number = (double)value->as.i;
    else if (value->type == MZ_VALUE_FLOAT)
        number = value->as.f;
    else
        return 0;
    if (!isfinite(number) || number > FLT_MAX || number < -FLT_MAX)
        return 0;
    *out = (float)number;
    return isfinite(*out);
}

static int flatten_value(tensor_input *input, const mz_value *value, size_t depth) {
    if (!value) {
        snprintf(input->error, sizeof(input->error), "tensor input contains a missing value");
        return 0;
    }
    if (value->type == MZ_VALUE_ARRAY) {
        if (depth >= LINKER_TENSOR_MAX_DIMS || value->as.a.count == 0) {
            snprintf(input->error, sizeof(input->error), "tensor array is empty or has excessive rank");
            return 0;
        }
        if (input->leaf_depth_known && depth >= input->leaf_depth) {
            snprintf(input->error, sizeof(input->error), "tensor input must be rectangular");
            return 0;
        }
        if (input->shape[depth] == 0)
            input->shape[depth] = value->as.a.count;
        else if (input->shape[depth] != value->as.a.count) {
            snprintf(input->error, sizeof(input->error), "tensor input must be rectangular");
            return 0;
        }
        for (size_t i = 0; i < value->as.a.count; ++i)
            if (!flatten_value(input, value->as.a.items[i], depth + 1))
                return 0;
        return 1;
    }
    float number;
    if (!read_number(value, &number)) {
        snprintf(input->error, sizeof(input->error), "tensor elements must be finite numbers");
        return 0;
    }
    if (input->leaf_depth_known && input->leaf_depth != depth) {
        snprintf(input->error, sizeof(input->error), "tensor input must be rectangular");
        return 0;
    }
    input->leaf_depth = depth;
    input->leaf_depth_known = 1;
    input->rank = depth;
    return append_input(input, number);
}

static linker_tensor *tensor_from_value(const mz_value *value, int requires_grad,
                                        int parameter, char *error, size_t error_cap) {
    tensor_input input = {0};
    if (!flatten_value(&input, value, 0)) {
        if (error && error_cap) snprintf(error, error_cap, "%s", input.error);
        free(input.data);
        return NULL;
    }
    linker_tensor *tensor = linker_tensor_new(input.data, input.rank, input.shape,
                                              requires_grad, parameter,
                                              error, error_cap);
    free(input.data);
    return tensor;
}

static linker_tensor *lookup_arg(const mz_value *args, size_t index,
                                 char *error, size_t error_cap) {
    linker_tensor *tensor = registry_get_value(arg_at(args, index));
    if (!tensor && error && error_cap)
        snprintf(error, error_cap, "argument %zu is not a live Linker tensor", index + 1);
    return tensor;
}

static mz_value *make_nested(const float *data, size_t rank, const size_t *shape,
                             size_t *offset) {
    if (rank == 0)
        return mz_value_float_new(data[(*offset)++]);
    mz_value *array = mz_value_array_new(shape[0]);
    if (!array)
        return NULL;
    for (size_t i = 0; i < shape[0]; ++i) {
        mz_value *item = make_nested(data, rank - 1, shape + 1, offset);
        if (!item || !mz_value_array_push(array, item)) {
            mz_value_free(array);
            return NULL;
        }
    }
    return array;
}

static void copy_shape(const linker_tensor *tensor, size_t *shape) {
    for (size_t i = 0; i < linker_tensor_rank(tensor); ++i)
        shape[i] = linker_tensor_dim(tensor, i);
}

static mz_value *return_tensor(linker_tensor *tensor) {
    return tensor_handle_value(tensor);
}

mz_value *linker_mzx_tensor_create(const mz_value *args, size_t argc) {
    if (!args || args->type != MZ_VALUE_ARRAY || argc < 1 || argc > 2)
        return api_error("linker.tensor_create: expected data and optional requires_grad bool");
    int requires_grad = 0;
    if (argc == 2) {
        const mz_value *flag = arg_at(args, 1);
        if (!flag || flag->type != MZ_VALUE_BOOL)
            return api_error("linker.tensor_create: requires_grad must be bool");
        requires_grad = flag->as.b != 0;
    }
    char error[192] = {0};
    linker_tensor *tensor = tensor_from_value(arg_at(args, 0), requires_grad, 0,
                                              error, sizeof(error));
    if (!tensor) return api_error(error);
    return return_tensor(tensor);
}

mz_value *linker_mzx_tensor_parameter(const mz_value *args, size_t argc) {
    if (!args || argc != 1)
        return api_error("linker.tensor_parameter: expected one nested numeric array");
    char error[192] = {0};
    linker_tensor *tensor = tensor_from_value(arg_at(args, 0), 1, 1, error, sizeof(error));
    if (!tensor) return api_error(error);
    return return_tensor(tensor);
}

mz_value *linker_mzx_tensor_zeros(const mz_value *args, size_t argc) {
    if (!args || argc < 1 || argc > 2)
        return api_error("linker.tensor_zeros: expected shape and optional requires_grad bool");
    const mz_value *shape_value = arg_at(args, 0);
    if (!shape_value || shape_value->type != MZ_VALUE_ARRAY ||
        shape_value->as.a.count == 0 || shape_value->as.a.count > LINKER_TENSOR_MAX_DIMS)
        return api_error("linker.tensor_zeros: shape must be a non-empty int array");
    size_t shape[LINKER_TENSOR_MAX_DIMS] = {0};
    for (size_t i = 0; i < shape_value->as.a.count; ++i) {
        const mz_value *dim = shape_value->as.a.items[i];
        if (!dim || dim->type != MZ_VALUE_INT || dim->as.i <= 0)
            return api_error("linker.tensor_zeros: dimensions must be positive ints");
        shape[i] = (size_t)dim->as.i;
    }
    int requires_grad = 0;
    if (argc == 2) {
        const mz_value *flag = arg_at(args, 1);
        if (!flag || flag->type != MZ_VALUE_BOOL)
            return api_error("linker.tensor_zeros: requires_grad must be bool");
        requires_grad = flag->as.b != 0;
    }
    char error[192] = {0};
    linker_tensor *tensor = linker_tensor_zeros(shape_value->as.a.count, shape,
        requires_grad, 0, error, sizeof(error));
    if (!tensor) return api_error(error);
    return return_tensor(tensor);
}

mz_value *linker_mzx_tensor_data(const mz_value *args, size_t argc) {
    if (!args || argc != 1) return api_error("linker.tensor_data: expected one tensor");
    linker_tensor *tensor = lookup_arg(args, 0, NULL, 0);
    if (!tensor) return api_error("linker.tensor_data: argument is not a live tensor");
    size_t shape[LINKER_TENSOR_MAX_DIMS] = {0}, offset = 0;
    copy_shape(tensor, shape);
    mz_value *result = make_nested(linker_tensor_data(tensor), linker_tensor_rank(tensor),
                                   shape, &offset);
    linker_tensor_release(tensor);
    return result ? result : api_error("linker.tensor_data: out of memory");
}

mz_value *linker_mzx_tensor_shape(const mz_value *args, size_t argc) {
    if (!args || argc != 1) return api_error("linker.tensor_shape: expected one tensor");
    linker_tensor *tensor = lookup_arg(args, 0, NULL, 0);
    if (!tensor) return api_error("linker.tensor_shape: argument is not a live tensor");
    mz_value *result = array_from_shape(tensor);
    linker_tensor_release(tensor);
    return result ? result : api_error("linker.tensor_shape: out of memory");
}

mz_value *linker_mzx_tensor_grad(const mz_value *args, size_t argc) {
    if (!args || argc != 1) return api_error("linker.tensor_grad: expected one tensor");
    linker_tensor *tensor = lookup_arg(args, 0, NULL, 0);
    if (!tensor) return api_error("linker.tensor_grad: argument is not a live tensor");
    const float *grad = linker_tensor_grad(tensor);
    if (!grad) {
        linker_tensor_release(tensor);
        return api_error("linker.tensor_grad: tensor does not require gradients");
    }
    size_t shape[LINKER_TENSOR_MAX_DIMS] = {0}, offset = 0;
    copy_shape(tensor, shape);
    mz_value *result = make_nested(grad, linker_tensor_rank(tensor), shape, &offset);
    linker_tensor_release(tensor);
    return result ? result : api_error("linker.tensor_grad: out of memory");
}

mz_value *linker_mzx_tensor_free(const mz_value *args, size_t argc) {
    uint64_t id;
    if (!args || argc != 1 || !read_handle_id(arg_at(args, 0), &id))
        return api_error("linker.tensor_free: expected one native tensor handle");
    linker_tensor *tensor = registry_remove(id);
    if (!tensor)
        return api_error("linker.tensor_free: tensor handle is already freed or invalid");
    linker_tensor_release(tensor);
    return mz_value_bool_new(1);
}

mz_value *linker_mzx_tensor_free_all(const mz_value *args, size_t argc) {
    (void)args;
    if (argc != 0) return api_error("linker.tensor_free_all: expected no arguments");
    size_t released = 0;
    for (;;) {
        linker_tensor *tensor = NULL;
        lock_handles();
        for (size_t i = 0; i < handle_capacity; ++i) {
            if (handles[i].state == 1) {
                tensor = handles[i].tensor;
                handles[i].tensor = NULL;
                handles[i].state = 2;
                --handle_count;
                break;
            }
        }
        unlock_handles();
        if (!tensor) break;
        linker_tensor_release(tensor);
        ++released;
    }
    return mz_value_int_new((long long)released);
}

void linker_mzx_tensor_registry_shutdown(void) {
    mz_value_free(linker_mzx_tensor_free_all(NULL, 0));
    lock_handles();
    free(handles);
    handles = NULL;
    handle_capacity = 0;
    handle_count = 0;
    next_handle = 1;
    unlock_handles();
}

mz_value *linker_mzx_tensor_live_count(const mz_value *args, size_t argc) {
    (void)args;
    if (argc != 0) return api_error("linker.tensor_live_count: expected no arguments");
    size_t count = linker_tensor_live_count();
    if (count > (size_t)LLONG_MAX)
        return api_error("linker.tensor_live_count: count exceeds Mozhi integer range");
    return mz_value_int_new((long long)count);
}

static mz_value *binary_tensor_export(const mz_value *args, size_t argc,
                                      linker_binary_op op, const char *name) {
    if (!args || argc != 2) return api_error(name);
    linker_tensor *a = lookup_arg(args, 0, NULL, 0);
    linker_tensor *b = lookup_arg(args, 1, NULL, 0);
    if (!a || !b) {
        linker_tensor_release(a);
        linker_tensor_release(b);
        return api_error("tensor operation expects two live Linker tensors");
    }
    char error[192] = {0};
    linker_tensor *result = linker_tensor_binary(a, b, op, error, sizeof(error));
    linker_tensor_release(a);
    linker_tensor_release(b);
    if (!result) return api_error(error);
    return return_tensor(result);
}

mz_value *linker_mzx_tensor_binary_add(const mz_value *args, size_t argc) {
    return binary_tensor_export(args, argc, LINKER_OP_ADD, "linker.tensor_add expects two tensors");
}
mz_value *linker_mzx_tensor_binary_sub(const mz_value *args, size_t argc) {
    return binary_tensor_export(args, argc, LINKER_OP_SUB, "linker.tensor_sub expects two tensors");
}
mz_value *linker_mzx_tensor_binary_mul(const mz_value *args, size_t argc) {
    return binary_tensor_export(args, argc, LINKER_OP_MUL, "linker.tensor_mul expects two tensors");
}
mz_value *linker_mzx_tensor_binary_div(const mz_value *args, size_t argc) {
    return binary_tensor_export(args, argc, LINKER_OP_DIV, "linker.tensor_div expects two tensors");
}

mz_value *linker_mzx_tensor_matmul(const mz_value *args, size_t argc) {
    if (!args || argc != 2) return api_error("linker.tensor_matmul expects two tensors");
    linker_tensor *a = lookup_arg(args, 0, NULL, 0);
    linker_tensor *b = lookup_arg(args, 1, NULL, 0);
    if (!a || !b) {
        linker_tensor_release(a);
        linker_tensor_release(b);
        return api_error("linker.tensor_matmul expects two live tensors");
    }
    char error[192] = {0};
    linker_tensor *result = linker_tensor_matmul(a, b, error, sizeof(error));
    linker_tensor_release(a);
    linker_tensor_release(b);
    if (!result) return api_error(error);
    return return_tensor(result);
}

static mz_value *unary_tensor_export(const mz_value *args, size_t argc,
                                     linker_unary_op op, const char *name) {
    if (!args || argc != 1) return api_error(name);
    linker_tensor *input = lookup_arg(args, 0, NULL, 0);
    if (!input) return api_error("tensor activation expects a live Linker tensor");
    char error[192] = {0};
    linker_tensor *result = linker_tensor_unary(input, op, error, sizeof(error));
    linker_tensor_release(input);
    if (!result) return api_error(error);
    return return_tensor(result);
}

mz_value *linker_mzx_tensor_reshape(const mz_value *args, size_t argc) {
    if (!args || argc != 2)
        return api_error("linker.tensor_reshape expects tensor and new shape");
    linker_tensor *input = lookup_arg(args, 0, NULL, 0);
    const mz_value *shape_value = arg_at(args, 1);
    if (!input || !shape_value || shape_value->type != MZ_VALUE_ARRAY ||
        shape_value->as.a.count > LINKER_TENSOR_MAX_DIMS) {
        linker_tensor_release(input);
        return api_error("linker.tensor_reshape expects tensor and valid integer shape");
    }
    size_t shape[LINKER_TENSOR_MAX_DIMS] = {0};
    for (size_t i = 0; i < shape_value->as.a.count; ++i) {
        const mz_value *dim = shape_value->as.a.items[i];
        if (!dim || dim->type != MZ_VALUE_INT || dim->as.i <= 0) {
            linker_tensor_release(input);
            return api_error("linker.tensor_reshape dimensions must be positive integers");
        }
        shape[i] = (size_t)dim->as.i;
    }
    char error[192] = {0};
    linker_tensor *result = linker_tensor_reshape(input, shape_value->as.a.count,
                                                  shape, error, sizeof(error));
    linker_tensor_release(input);
    if (!result) return api_error(error);
    return return_tensor(result);
}

mz_value *linker_mzx_tensor_slice(const mz_value *args, size_t argc) {
    if (!args || argc != 5)
        return api_error("linker.tensor_slice expects tensor, axis, start, stop, step");
    linker_tensor *input = lookup_arg(args, 0, NULL, 0);
    size_t values[4];
    for (size_t i = 0; i < 4; ++i) {
        const mz_value *value = arg_at(args, i + 1);
        if (!value || value->type != MZ_VALUE_INT || value->as.i < 0) {
            linker_tensor_release(input);
            return api_error("linker.tensor_slice indices must be nonnegative integers");
        }
        values[i] = (size_t)value->as.i;
    }
    if (!input) return api_error("linker.tensor_slice expects a live tensor");
    char error[192] = {0};
    linker_tensor *result = linker_tensor_slice(input, values[0], values[1],
                                                 values[2], values[3], error, sizeof(error));
    linker_tensor_release(input);
    if (!result) return api_error(error);
    return return_tensor(result);
}

mz_value *linker_mzx_tensor_get(const mz_value *args, size_t argc) {
    if (!args || argc != 2)
        return api_error("linker.tensor_get expects tensor and index array");
    linker_tensor *tensor = lookup_arg(args, 0, NULL, 0);
    const mz_value *indices_value = arg_at(args, 1);
    if (!tensor || !indices_value || indices_value->type != MZ_VALUE_ARRAY ||
        indices_value->as.a.count > LINKER_TENSOR_MAX_DIMS) {
        linker_tensor_release(tensor);
        return api_error("linker.tensor_get expects a live tensor and index array");
    }
    size_t indices[LINKER_TENSOR_MAX_DIMS] = {0};
    for (size_t i = 0; i < indices_value->as.a.count; ++i) {
        const mz_value *index = indices_value->as.a.items[i];
        if (!index || index->type != MZ_VALUE_INT || index->as.i < 0) {
            linker_tensor_release(tensor);
            return api_error("linker.tensor_get indices must be nonnegative integers");
        }
        indices[i] = (size_t)index->as.i;
    }
    float value = 0.0f;
    char error[192] = {0};
    linker_tensor_status status = linker_tensor_get(tensor, indices,
        indices_value->as.a.count, &value, error, sizeof(error));
    linker_tensor_release(tensor);
    if (status != LINKER_TENSOR_OK) return api_error(error);
    return mz_value_float_new(value);
}

mz_value *linker_mzx_tensor_relu(const mz_value *args, size_t argc) {
    return unary_tensor_export(args, argc, LINKER_OP_RELU, "linker.tensor_relu expects one tensor");
}
mz_value *linker_mzx_tensor_sigmoid(const mz_value *args, size_t argc) {
    return unary_tensor_export(args, argc, LINKER_OP_SIGMOID, "linker.tensor_sigmoid expects one tensor");
}
mz_value *linker_mzx_tensor_tanh(const mz_value *args, size_t argc) {
    return unary_tensor_export(args, argc, LINKER_OP_TANH, "linker.tensor_tanh expects one tensor");
}
mz_value *linker_mzx_tensor_softmax(const mz_value *args, size_t argc) {
    return unary_tensor_export(args, argc, LINKER_OP_SOFTMAX, "linker.tensor_softmax expects one tensor");
}
mz_value *linker_mzx_tensor_log_softmax(const mz_value *args, size_t argc) {
    return unary_tensor_export(args, argc, LINKER_OP_LOG_SOFTMAX, "linker.tensor_log_softmax expects one tensor");
}
mz_value *linker_mzx_tensor_gelu(const mz_value *args, size_t argc) {
    return unary_tensor_export(args, argc, LINKER_OP_GELU, "linker.tensor_gelu expects one tensor");
}
mz_value *linker_mzx_tensor_silu(const mz_value *args, size_t argc) {
    return unary_tensor_export(args, argc, LINKER_OP_SILU, "linker.tensor_silu expects one tensor");
}
mz_value *linker_mzx_tensor_exp(const mz_value *args, size_t argc) {
    return unary_tensor_export(args, argc, LINKER_OP_EXP, "linker.tensor_exp expects one tensor");
}
mz_value *linker_mzx_tensor_log(const mz_value *args, size_t argc) {
    return unary_tensor_export(args, argc, LINKER_OP_LOG, "linker.tensor_log expects one tensor");
}
mz_value *linker_mzx_tensor_sqrt(const mz_value *args, size_t argc) {
    return unary_tensor_export(args, argc, LINKER_OP_SQRT, "linker.tensor_sqrt expects one tensor");
}
mz_value *linker_mzx_tensor_reciprocal(const mz_value *args, size_t argc) {
    return unary_tensor_export(args, argc, LINKER_OP_RECIPROCAL, "linker.tensor_reciprocal expects one tensor");
}

static mz_value *normalization_export(const mz_value *args, size_t argc, int rms) {
    if (!args || (rms ? argc != 3 : argc != 4))
        return api_error(rms ? "linker.tensor_rms_norm expects tensor, scale, epsilon" :
                              "linker.tensor_layer_norm expects tensor, scale, bias, epsilon");
    linker_tensor *input = lookup_arg(args, 0, NULL, 0);
    linker_tensor *scale = lookup_arg(args, 1, NULL, 0);
    linker_tensor *bias = NULL;
    const mz_value *bias_value = rms ? NULL : arg_at(args, 2);
    if (!rms && bias_value && bias_value->type != MZ_VALUE_NULL)
        bias = registry_get_value(bias_value);
    const mz_value *epsilon_value = arg_at(args, rms ? 2 : 3);
    float epsilon;
    if (!input || !scale || (!rms && bias_value && bias_value->type != MZ_VALUE_NULL && !bias) ||
        !read_number(epsilon_value, &epsilon)) {
        linker_tensor_release(input);
        linker_tensor_release(scale);
        linker_tensor_release(bias);
        return api_error("normalization expects live tensors and a finite numeric epsilon");
    }
    char error[192] = {0};
    linker_tensor *result = rms ? linker_tensor_rms_norm(input, scale, epsilon,
        error, sizeof(error)) : linker_tensor_layer_norm(input, scale, bias, epsilon,
        error, sizeof(error));
    linker_tensor_release(input);
    linker_tensor_release(scale);
    linker_tensor_release(bias);
    if (!result) return api_error(error);
    return return_tensor(result);
}

mz_value *linker_mzx_tensor_layer_norm(const mz_value *args, size_t argc) {
    return normalization_export(args, argc, 0);
}
mz_value *linker_mzx_tensor_rms_norm(const mz_value *args, size_t argc) {
    return normalization_export(args, argc, 1);
}

static mz_value *loss_export(const mz_value *args, size_t argc, int cross_entropy) {
    if (!args || argc != 2)
        return api_error(cross_entropy ? "linker.tensor_cross_entropy expects logits and targets" :
                                         "linker.tensor_mse expects prediction and target");
    linker_tensor *a = lookup_arg(args, 0, NULL, 0);
    linker_tensor *b = lookup_arg(args, 1, NULL, 0);
    if (!a || !b) {
        linker_tensor_release(a);
        linker_tensor_release(b);
        return api_error("loss expects two live Linker tensors");
    }
    char error[192] = {0};
    linker_tensor *result = cross_entropy ? linker_tensor_cross_entropy(a, b, error, sizeof(error)) :
                                            linker_tensor_mse(a, b, error, sizeof(error));
    linker_tensor_release(a);
    linker_tensor_release(b);
    if (!result) return api_error(error);
    return return_tensor(result);
}

mz_value *linker_mzx_tensor_mse(const mz_value *args, size_t argc) {
    return loss_export(args, argc, 0);
}
mz_value *linker_mzx_tensor_cross_entropy(const mz_value *args, size_t argc) {
    return loss_export(args, argc, 1);
}

mz_value *linker_mzx_tensor_linear(const mz_value *args, size_t argc) {
    if (!args || (argc != 2 && argc != 3))
        return api_error("linker.tensor_linear expects input, weight, and optional bias");
    linker_tensor *input = lookup_arg(args, 0, NULL, 0);
    linker_tensor *weight = lookup_arg(args, 1, NULL, 0);
    linker_tensor *bias = NULL;
    const mz_value *bias_value = arg_at(args, 2);
    if (argc == 3 && bias_value && bias_value->type != MZ_VALUE_NULL)
        bias = registry_get_value(bias_value);
    if (!input || !weight || (argc == 3 && bias_value && bias_value->type != MZ_VALUE_NULL && !bias)) {
        linker_tensor_release(input);
        linker_tensor_release(weight);
        linker_tensor_release(bias);
        return api_error("linker.tensor_linear expects live input, weight, and optional bias tensors");
    }
    char error[192] = {0};
    linker_tensor *result = linker_tensor_linear(input, weight, bias, error, sizeof(error));
    linker_tensor_release(input);
    linker_tensor_release(weight);
    linker_tensor_release(bias);
    if (!result) return api_error(error);
    return return_tensor(result);
}

static mz_value *status_result(linker_tensor_status status, const char *error) {
    return status == LINKER_TENSOR_OK ? mz_value_bool_new(1) : api_error(error);
}

mz_value *linker_mzx_tensor_backward(const mz_value *args, size_t argc) {
    if (!args || argc != 1) return api_error("linker.tensor_backward expects one scalar loss tensor");
    linker_tensor *tensor = lookup_arg(args, 0, NULL, 0);
    if (!tensor) return api_error("linker.tensor_backward expects a live tensor");
    char error[192] = {0};
    linker_tensor_status status = linker_tensor_backward(tensor, error, sizeof(error));
    linker_tensor_release(tensor);
    return status_result(status, error);
}

mz_value *linker_mzx_tensor_zero_grad(const mz_value *args, size_t argc) {
    if (!args || argc != 1) return api_error("linker.tensor_zero_grad expects one parameter tensor");
    linker_tensor *tensor = lookup_arg(args, 0, NULL, 0);
    if (!tensor) return api_error("linker.tensor_zero_grad expects a live tensor");
    char error[192] = {0};
    linker_tensor_status status = linker_tensor_zero_grad(tensor, error, sizeof(error));
    linker_tensor_release(tensor);
    return status_result(status, error);
}

mz_value *linker_mzx_tensor_sgd_step(const mz_value *args, size_t argc) {
    if (!args || argc != 2) return api_error("linker.optimizer_sgd_step expects parameter and learning rate");
    linker_tensor *parameter = lookup_arg(args, 0, NULL, 0);
    float learning_rate;
    if (!parameter || !read_number(arg_at(args, 1), &learning_rate)) {
        linker_tensor_release(parameter);
        return api_error("linker.optimizer_sgd_step expects parameter and finite numeric learning rate");
    }
    char error[192] = {0};
    linker_tensor_status status = linker_tensor_sgd_step(parameter, learning_rate,
                                                         error, sizeof(error));
    linker_tensor_release(parameter);
    return status_result(status, error);
}

mz_value *linker_mzx_tensor_transpose(const mz_value *args, size_t argc) {
    if (!args || argc != 1) return api_error("linker.tensor_transpose expects one rank-2 tensor");
    linker_tensor *input = lookup_arg(args, 0, NULL, 0);
    if (!input) return api_error("linker.tensor_transpose expects a live tensor");
    char error[192] = {0};
    linker_tensor *result = linker_tensor_transpose(input, error, sizeof(error));
    linker_tensor_release(input);
    if (!result) return api_error(error);
    return return_tensor(result);
}

mz_value *linker_mzx_tensor_sum(const mz_value *args, size_t argc) {
    if (!args || argc != 1) return api_error("linker.tensor_sum expects one tensor");
    linker_tensor *input = lookup_arg(args, 0, NULL, 0);
    if (!input) return api_error("linker.tensor_sum expects a live tensor");
    char error[192] = {0};
    linker_tensor *result = linker_tensor_sum(input, error, sizeof(error));
    linker_tensor_release(input);
    if (!result) return api_error(error);
    return return_tensor(result);
}

mz_value *linker_mzx_tensor_one_hot(const mz_value *args, size_t argc) {
    if (!args || argc != 2) return api_error("linker.tensor_one_hot expects ids and a class count");
    linker_tensor *ids = lookup_arg(args, 0, NULL, 0);
    const mz_value *classes_value = arg_at(args, 1);
    if (!ids || !classes_value || classes_value->type != MZ_VALUE_INT ||
        classes_value->as.i <= 0 || classes_value->as.i > (long long)LINKER_TENSOR_MAX_ELEMENTS) {
        linker_tensor_release(ids);
        return api_error("linker.tensor_one_hot expects a live id tensor and a positive class count");
    }
    char error[192] = {0};
    linker_tensor *result = linker_tensor_one_hot(ids, (size_t)classes_value->as.i,
                                                  error, sizeof(error));
    linker_tensor_release(ids);
    if (!result) return api_error(error);
    return return_tensor(result);
}

mz_value *linker_mzx_tensor_argmax(const mz_value *args, size_t argc) {
    if (!args || argc != 1) return api_error("linker.tensor_argmax expects one tensor");
    linker_tensor *input = lookup_arg(args, 0, NULL, 0);
    if (!input) return api_error("linker.tensor_argmax expects a live tensor");
    char error[192] = {0};
    linker_tensor *result = linker_tensor_argmax(input, error, sizeof(error));
    linker_tensor_release(input);
    if (!result) return api_error(error);
    return return_tensor(result);
}

static const char *read_string_arg(const mz_value *args, size_t index) {
    const mz_value *value = arg_at(args, index);
    if (!value || value->type != MZ_VALUE_STRING || !value->as.s.ptr || value->as.s.len == 0)
        return NULL;
    return value->as.s.ptr;
}

mz_value *linker_mzx_tensor_from_file(const mz_value *args, size_t argc) {
    if (!args || argc != 1) return api_error("linker.tensor_from_file expects one path string");
    const char *path = read_string_arg(args, 0);
    if (!path) return api_error("linker.tensor_from_file expects a non-empty path string");
    char error[192] = {0};
    linker_tensor *result = linker_tensor_from_file(path, error, sizeof(error));
    if (!result) return api_error(error);
    return return_tensor(result);
}

mz_value *linker_mzx_tensor_to_file(const mz_value *args, size_t argc) {
    if (!args || argc != 2) return api_error("linker.tensor_to_file expects a tensor and a path string");
    linker_tensor *tensor = lookup_arg(args, 0, NULL, 0);
    const char *path = read_string_arg(args, 1);
    if (!tensor || !path) {
        linker_tensor_release(tensor);
        return api_error("linker.tensor_to_file expects a live tensor and a non-empty path string");
    }
    char error[192] = {0};
    linker_tensor_status status = linker_tensor_to_file(tensor, path, error, sizeof(error));
    linker_tensor_release(tensor);
    return status_result(status, error);
}

mz_value *linker_mzx_tensor_mark_parameter(const mz_value *args, size_t argc) {
    if (!args || argc != 1) return api_error("linker.tensor_mark_parameter expects one tensor");
    linker_tensor *tensor = lookup_arg(args, 0, NULL, 0);
    if (!tensor) return api_error("linker.tensor_mark_parameter expects a live tensor");
    char error[192] = {0};
    linker_tensor_status status = linker_tensor_mark_parameter(tensor, error, sizeof(error));
    linker_tensor_release(tensor);
    return status_result(status, error);
}

mz_value *linker_mzx_tensor_clip_grad_norm(const mz_value *args, size_t argc) {
    if (!args || argc != 2) return api_error("linker.tensor_clip_grad_norm expects a parameter and max_norm");
    linker_tensor *parameter = lookup_arg(args, 0, NULL, 0);
    float max_norm;
    if (!parameter || !read_number(arg_at(args, 1), &max_norm)) {
        linker_tensor_release(parameter);
        return api_error("linker.tensor_clip_grad_norm expects a live parameter and a finite max_norm");
    }
    char error[192] = {0};
    linker_tensor_status status = linker_tensor_clip_grad_norm(parameter, max_norm,
                                                               error, sizeof(error));
    linker_tensor_release(parameter);
    return status_result(status, error);
}

mz_value *linker_mzx_tensor_adam_step(const mz_value *args, size_t argc) {
    if (!args || argc != 2) return api_error("linker.optimizer_adam_step expects a parameter and learning rate");
    linker_tensor *parameter = lookup_arg(args, 0, NULL, 0);
    float learning_rate;
    if (!parameter || !read_number(arg_at(args, 1), &learning_rate)) {
        linker_tensor_release(parameter);
        return api_error("linker.optimizer_adam_step expects a live parameter and a finite learning rate");
    }
    char error[192] = {0};
    linker_tensor_status status = linker_tensor_adam_step(parameter, learning_rate,
                                                          error, sizeof(error));
    linker_tensor_release(parameter);
    return status_result(status, error);
}

mz_value *linker_mzx_tensor_adamw_step(const mz_value *args, size_t argc) {
    if (!args || argc != 3)
        return api_error("linker.optimizer_adamw_step expects a parameter, learning rate, and weight decay");
    linker_tensor *parameter = lookup_arg(args, 0, NULL, 0);
    float learning_rate, weight_decay;
    if (!parameter || !read_number(arg_at(args, 1), &learning_rate) ||
        !read_number(arg_at(args, 2), &weight_decay)) {
        linker_tensor_release(parameter);
        return api_error("linker.optimizer_adamw_step expects a live parameter and finite numbers");
    }
    char error[192] = {0};
    linker_tensor_status status = linker_tensor_adamw_step(parameter, learning_rate,
                                                           weight_decay, error, sizeof(error));
    linker_tensor_release(parameter);
    return status_result(status, error);
}
