#ifndef LINKER_MZX_TENSOR_API_H
#define LINKER_MZX_TENSOR_API_H

#include "mzx_abi.h"

mz_value *linker_mzx_tensor_create(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_parameter(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_zeros(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_data(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_shape(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_grad(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_free(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_free_all(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_live_count(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_binary_add(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_binary_sub(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_binary_mul(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_binary_div(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_matmul(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_reshape(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_slice(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_get(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_relu(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_sigmoid(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_tanh(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_softmax(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_log_softmax(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_gelu(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_silu(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_exp(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_log(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_sqrt(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_reciprocal(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_layer_norm(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_rms_norm(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_mse(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_cross_entropy(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_linear(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_backward(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_zero_grad(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_sgd_step(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_transpose(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_sum(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_one_hot(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_argmax(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_from_file(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_to_file(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_mark_parameter(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_clip_grad_norm(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_adam_step(const mz_value *args, size_t argc);
mz_value *linker_mzx_tensor_adamw_step(const mz_value *args, size_t argc);
void linker_mzx_tensor_registry_shutdown(void);

#endif
