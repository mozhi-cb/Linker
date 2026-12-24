#include "linker_tensor.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;
#define CHECK(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); ++failures; } } while (0)
#define NEAR(a,b,t) (fabsf((a) - (b)) <= (t))

static linker_tensor *tensor(const float *data, size_t rank, const size_t *shape,
                             int grad, int parameter) {
    char error[256] = {0};
    linker_tensor *t = linker_tensor_new(data, rank, shape, grad, parameter, error, sizeof(error));
    if (!t) fprintf(stderr, "tensor creation failed: %s\n", error);
    return t;
}

static float activation_objective(float x, linker_unary_op op) {
    const size_t shape[] = {1};
    const float input_data[] = {x}, target_data[] = {0.0f};
    char error[128] = {0};
    linker_tensor *input = linker_tensor_new(input_data, 1, shape, 0, 0, error, sizeof(error));
    linker_tensor *target = linker_tensor_new(target_data, 1, shape, 0, 0, error, sizeof(error));
    linker_tensor *activated = linker_tensor_unary(input, op, error, sizeof(error));
    linker_tensor *loss = activated ? linker_tensor_mse(activated, target, error, sizeof(error)) : NULL;
    float result = loss ? linker_tensor_data(loss)[0] : NAN;
    linker_tensor_release(loss);
    linker_tensor_release(activated);
    linker_tensor_release(target);
    linker_tensor_release(input);
    return result;
}

static float log_softmax_objective(float x0, float x1) {
    const size_t shape[] = {2};
    const float input_data[] = {x0, x1}, target_data[] = {0.0f, 1.0f};
    char error[128] = {0};
    linker_tensor *input = linker_tensor_new(input_data, 1, shape, 0, 0, error, sizeof(error));
    linker_tensor *target = linker_tensor_new(target_data, 1, shape, 0, 0, error, sizeof(error));
    linker_tensor *log_prob = linker_tensor_unary(input, LINKER_OP_LOG_SOFTMAX,
        error, sizeof(error));
    linker_tensor *loss = log_prob ? linker_tensor_mse(log_prob, target,
        error, sizeof(error)) : NULL;
    float result = loss ? linker_tensor_data(loss)[0] : NAN;
    linker_tensor_release(loss);
    linker_tensor_release(log_prob);
    linker_tensor_release(target);
    linker_tensor_release(input);
    return result;
}

static float normalization_objective(float x0, float x1, float scale0,
                                     float scale1, float bias0, float bias1,
                                     int rms) {
    const size_t shape[] = {2};
    const float xdata[] = {x0, x1}, scale_data[] = {scale0, scale1};
    const float bias_data[] = {bias0, bias1}, target_data[] = {0.0f, 1.0f};
    char error[128] = {0};
    linker_tensor *x = linker_tensor_new(xdata, 1, shape, 0, 0, error, sizeof(error));
    linker_tensor *scale = linker_tensor_new(scale_data, 1, shape, 0, 0, error, sizeof(error));
    linker_tensor *bias = linker_tensor_new(bias_data, 1, shape, 0, 0, error, sizeof(error));
    linker_tensor *target = linker_tensor_new(target_data, 1, shape, 0, 0, error, sizeof(error));
    linker_tensor *normalized = rms ? linker_tensor_rms_norm(x, scale, 1e-5f,
        error, sizeof(error)) : linker_tensor_layer_norm(x, scale, bias, 1e-5f,
        error, sizeof(error));
    linker_tensor *loss = normalized ? linker_tensor_mse(normalized, target,
        error, sizeof(error)) : NULL;
    float result = loss ? linker_tensor_data(loss)[0] : NAN;
    linker_tensor_release(loss);
    linker_tensor_release(normalized);
    linker_tensor_release(target);
    linker_tensor_release(bias);
    linker_tensor_release(scale);
    linker_tensor_release(x);
    return result;
}

static float objective_for_weight(float w0, float w1) {
    const size_t wshape[] = {2, 1}, ishape[] = {1, 2}, lshape[] = {1, 1};
    const float wdata[] = {w0, w1}, idata[] = {2.0f, 3.0f}, target_data[] = {0.0f};
    char error[128] = {0};
    linker_tensor *weight = linker_tensor_new(wdata, 2, wshape, 0, 0, error, sizeof(error));
    linker_tensor *input = linker_tensor_new(idata, 2, ishape, 0, 0, error, sizeof(error));
    linker_tensor *target = linker_tensor_new(target_data, 2, lshape, 0, 0, error, sizeof(error));
    linker_tensor *prediction = linker_tensor_matmul(input, weight, error, sizeof(error));
    linker_tensor *loss = prediction ? linker_tensor_mse(prediction, target, error, sizeof(error)) : NULL;
    float result = loss ? linker_tensor_data(loss)[0] : NAN;
    linker_tensor_release(loss);
    linker_tensor_release(prediction);
    linker_tensor_release(target);
    linker_tensor_release(input);
    linker_tensor_release(weight);
    return result;
}

int main(void) {
    char error[256] = {0};
    const size_t matrix_shape[] = {2, 2};
    const float x_values[] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float y_values[] = {2.0f, 1.0f, 0.5f, -1.0f};
    linker_tensor *x = tensor(x_values, 2, matrix_shape, 1, 0);
    linker_tensor *y = tensor(y_values, 2, matrix_shape, 0, 0);
    CHECK(x && y, "create input tensors");

    const size_t col_shape[] = {2, 1};
    const float col_data[] = {10.0f, 20.0f};
    linker_tensor *col = tensor(col_data, 2, col_shape, 0, 0);
    linker_tensor *sum = linker_tensor_binary(x, col, LINKER_OP_ADD, error, sizeof(error));
    CHECK(sum && linker_tensor_numel(sum) == 4 &&
          NEAR(linker_tensor_data(sum)[0], 11.0f, 1e-6f) &&
          NEAR(linker_tensor_data(sum)[3], 24.0f, 1e-6f), "broadcast addition");

    const size_t reshaped_shape[] = {4};
    linker_tensor *reshaped = linker_tensor_reshape(x, 1, reshaped_shape, error, sizeof(error));
    CHECK(reshaped && linker_tensor_numel(reshaped) == 4 &&
          NEAR(linker_tensor_data(reshaped)[2], 3.0f, 1e-6f), "reshape preserves row-major values");
    linker_tensor *slice = linker_tensor_slice(x, 1, 0, 2, 2, error, sizeof(error));
    CHECK(slice && linker_tensor_dim(slice, 1) == 1 &&
          NEAR(linker_tensor_data(slice)[0], 1.0f, 1e-6f) &&
          NEAR(linker_tensor_data(slice)[1], 3.0f, 1e-6f), "strided slice");
    CHECK(linker_tensor_zero_grad(x, error, sizeof(error)) == LINKER_TENSOR_OK,
          "clear input gradients before slice backward");
    const float slice_zero_data[] = {0.0f, 0.0f};
    linker_tensor *slice_zero = tensor(slice_zero_data, 2, col_shape, 0, 0);
    linker_tensor *slice_loss = linker_tensor_mse(slice, slice_zero, error, sizeof(error));
    CHECK(slice_loss && linker_tensor_backward(slice_loss, error, sizeof(error)) == LINKER_TENSOR_OK &&
          NEAR(linker_tensor_grad(x)[0], 1.0f, 1e-6f) &&
          NEAR(linker_tensor_grad(x)[1], 0.0f, 1e-6f) &&
          NEAR(linker_tensor_grad(x)[2], 3.0f, 1e-6f) &&
          NEAR(linker_tensor_grad(x)[3], 0.0f, 1e-6f),
          "slice backward scatters gradients to selected coordinates");
    linker_tensor_release(slice_loss);
    linker_tensor_release(slice_zero);
    size_t idx[] = {1, 0};
    float indexed = 0.0f;
    CHECK(linker_tensor_get(x, idx, 2, &indexed, error, sizeof(error)) == LINKER_TENSOR_OK &&
          NEAR(indexed, 3.0f, 1e-6f), "indexed read");

    CHECK(linker_tensor_zero_grad(x, error, sizeof(error)) == LINKER_TENSOR_OK,
          "clear input gradients before MSE backward");
    linker_tensor *loss = linker_tensor_mse(x, y, error, sizeof(error));
    CHECK(loss && linker_tensor_rank(loss) == 0, "MSE produces scalar loss");
    CHECK(linker_tensor_backward(loss, error, sizeof(error)) == LINKER_TENSOR_OK,
          "MSE backward succeeds");
    const float *grad = linker_tensor_grad(x);
    CHECK(grad && NEAR(grad[0], -0.5f, 1e-6f) && NEAR(grad[1], 0.5f, 1e-6f) &&
          NEAR(grad[2], 1.25f, 1e-6f) && NEAR(grad[3], 2.5f, 1e-6f),
          "MSE gradient values");
    CHECK(linker_tensor_zero_grad(x, error, sizeof(error)) == LINKER_TENSOR_OK,
          "clear input gradients before reshape backward");
    const size_t flat_shape[] = {4};
    const float flat_zero_data[] = {0.0f, 0.0f, 0.0f, 0.0f};
    linker_tensor *flat = linker_tensor_reshape(x, 1, flat_shape, error, sizeof(error));
    linker_tensor *flat_zero = tensor(flat_zero_data, 1, flat_shape, 0, 0);
    linker_tensor *flat_loss = linker_tensor_mse(flat, flat_zero, error, sizeof(error));
    CHECK(flat_loss && linker_tensor_backward(flat_loss, error, sizeof(error)) == LINKER_TENSOR_OK &&
          NEAR(linker_tensor_grad(x)[0], 0.5f, 1e-6f) &&
          NEAR(linker_tensor_grad(x)[1], 1.0f, 1e-6f) &&
          NEAR(linker_tensor_grad(x)[2], 1.5f, 1e-6f) &&
          NEAR(linker_tensor_grad(x)[3], 2.0f, 1e-6f),
          "reshape backward maps gradients to original shape");
    linker_tensor_release(flat_loss);
    linker_tensor_release(flat_zero);
    linker_tensor_release(flat);

    const size_t weight_shape[] = {2, 1};
    const float weight_values[] = {0.5f, -1.0f};
    linker_tensor *weight = tensor(weight_values, 2, weight_shape, 1, 1);
    const size_t input_shape[] = {1, 2};
    const float input_values[] = {2.0f, 3.0f};
    linker_tensor *input = tensor(input_values, 2, input_shape, 0, 0);
    linker_tensor *prediction = linker_tensor_matmul(input, weight, error, sizeof(error));
    const size_t bias_shape[] = {1};
    const float bias_value[] = {0.5f};
    linker_tensor *bias = tensor(bias_value, 1, bias_shape, 0, 0);
    linker_tensor *biased_linear = linker_tensor_linear(input, weight, bias, error, sizeof(error));
    CHECK(biased_linear && NEAR(linker_tensor_data(biased_linear)[0], -1.5f, 1e-6f),
          "linear layer applies optional broadcast bias");
    linker_tensor_release(biased_linear);
    linker_tensor_release(bias);
    const float target_value[] = {0.0f};
    const size_t target_shape[] = {1, 1};
    linker_tensor *target = tensor(target_value, 2, target_shape, 0, 0);
    linker_tensor *fit_loss = linker_tensor_mse(prediction, target, error, sizeof(error));
    CHECK(fit_loss && linker_tensor_backward(fit_loss, error, sizeof(error)) == LINKER_TENSOR_OK,
          "matmul and scalar-loss graph backpropagate");
    const float *wg = linker_tensor_grad(weight);
    CHECK(wg && NEAR(wg[0], -8.0f, 1e-6f) && NEAR(wg[1], -12.0f, 1e-6f),
          "matmul gradient values");
    const float epsilon = 1e-3f;
    float numeric0 = (objective_for_weight(weight_values[0] + epsilon, weight_values[1]) -
                      objective_for_weight(weight_values[0] - epsilon, weight_values[1])) /
                     (2.0f * epsilon);
    float numeric1 = (objective_for_weight(weight_values[0], weight_values[1] + epsilon) -
                      objective_for_weight(weight_values[0], weight_values[1] - epsilon)) /
                     (2.0f * epsilon);
    CHECK(NEAR(wg[0], numeric0, 2e-3f) && NEAR(wg[1], numeric1, 2e-3f),
          "analytic matmul gradients match central finite differences");
    CHECK(linker_tensor_sgd_step(weight, 0.1f, error, sizeof(error)) == LINKER_TENSOR_OK &&
          NEAR(linker_tensor_data(weight)[0], 1.3f, 1e-6f) &&
          NEAR(linker_tensor_data(weight)[1], 0.2f, 1e-6f), "SGD parameter update");
    CHECK(linker_tensor_zero_grad(weight, error, sizeof(error)) == LINKER_TENSOR_OK &&
          NEAR(linker_tensor_grad(weight)[0], 0.0f, 1e-7f), "zero_grad clears accumulated gradients");

    const size_t class_shape[] = {1, 2};
    const float logits_data[] = {0.0f, 1.0986122887f};
    const float labels_data[] = {0.0f, 1.0f};
    linker_tensor *logits = tensor(logits_data, 2, class_shape, 1, 0);
    linker_tensor *labels = tensor(labels_data, 2, class_shape, 0, 0);
    linker_tensor *ce = linker_tensor_cross_entropy(logits, labels, error, sizeof(error));
    CHECK(ce && NEAR(linker_tensor_data(ce)[0], 0.2876821f, 2e-6f),
          "stable cross entropy computes softmax loss");
    CHECK(ce && linker_tensor_backward(ce, error, sizeof(error)) == LINKER_TENSOR_OK &&
          NEAR(linker_tensor_grad(logits)[0], 0.25f, 2e-6f) &&
          NEAR(linker_tensor_grad(logits)[1], -0.25f, 2e-6f),
          "cross entropy backward computes logits gradient");
    linker_tensor *probabilities = linker_tensor_unary(logits, LINKER_OP_SOFTMAX,
                                                       error, sizeof(error));
    CHECK(probabilities && NEAR(linker_tensor_data(probabilities)[0], 0.25f, 2e-6f) &&
          NEAR(linker_tensor_data(probabilities)[1], 0.75f, 2e-6f),
          "softmax normalizes the final axis stably");
    linker_tensor_release(probabilities);
    linker_tensor_release(ce);
    linker_tensor_release(labels);
    linker_tensor_release(logits);

    const linker_unary_op derivative_ops[] = {LINKER_OP_GELU, LINKER_OP_SILU,
        LINKER_OP_EXP, LINKER_OP_LOG, LINKER_OP_SQRT, LINKER_OP_RECIPROCAL};
    const float derivative_inputs[] = {0.3f, -0.4f, 0.2f, 1.4f, 1.4f, 1.4f};
    const float derivative_step = 1e-3f;
    for (size_t i = 0; i < sizeof(derivative_ops) / sizeof(derivative_ops[0]); ++i) {
        const size_t one_shape[] = {1};
        const float input_value[] = {derivative_inputs[i]};
        linker_tensor *input = tensor(input_value, 1, one_shape, 1, 0);
        linker_tensor *activated = linker_tensor_unary(input, derivative_ops[i], error, sizeof(error));
        linker_tensor *target_zero = tensor((const float[]){0.0f}, 1, one_shape, 0, 0);
        linker_tensor *loss = activated ? linker_tensor_mse(activated, target_zero,
            error, sizeof(error)) : NULL;
        CHECK(loss && linker_tensor_backward(loss, error, sizeof(error)) == LINKER_TENSOR_OK,
              "extended unary backward pass succeeds");
        float numerical = (activation_objective(derivative_inputs[i] + derivative_step,
            derivative_ops[i]) - activation_objective(derivative_inputs[i] - derivative_step,
            derivative_ops[i])) / (2.0f * derivative_step);
        CHECK(NEAR(linker_tensor_grad(input)[0], numerical, 3e-3f),
              "extended unary gradient matches finite differences");
        linker_tensor_release(loss);
        linker_tensor_release(target_zero);
        linker_tensor_release(activated);
        linker_tensor_release(input);
    }

    const size_t log_prob_shape[] = {2};
    const float log_prob_input_data[] = {0.5f, -0.2f};
    const float log_prob_target_data[] = {0.0f, 1.0f};
    linker_tensor *log_prob_input = tensor(log_prob_input_data, 1, log_prob_shape, 1, 0);
    linker_tensor *log_prob_target = tensor(log_prob_target_data, 1, log_prob_shape, 0, 0);
    linker_tensor *log_prob = linker_tensor_unary(log_prob_input, LINKER_OP_LOG_SOFTMAX,
        error, sizeof(error));
    CHECK(log_prob && NEAR(expf(linker_tensor_data(log_prob)[0]) +
          expf(linker_tensor_data(log_prob)[1]), 1.0f, 1e-6f),
          "log-softmax values normalize in probability space");
    linker_tensor *log_prob_loss = linker_tensor_mse(log_prob, log_prob_target,
        error, sizeof(error));
    CHECK(log_prob_loss && linker_tensor_backward(log_prob_loss, error, sizeof(error)) ==
          LINKER_TENSOR_OK, "log-softmax gradients propagate through scalar loss");
    float log_step = 1e-3f;
    float log_num0 = (log_softmax_objective(0.5f + log_step, -0.2f) -
                      log_softmax_objective(0.5f - log_step, -0.2f)) / (2.0f * log_step);
    float log_num1 = (log_softmax_objective(0.5f, -0.2f + log_step) -
                      log_softmax_objective(0.5f, -0.2f - log_step)) / (2.0f * log_step);
    CHECK(NEAR(linker_tensor_grad(log_prob_input)[0], log_num0, 3e-3f) &&
          NEAR(linker_tensor_grad(log_prob_input)[1], log_num1, 3e-3f),
          "log-softmax gradients match finite differences");
    linker_tensor_release(log_prob_loss);
    linker_tensor_release(log_prob);
    linker_tensor_release(log_prob_target);
    linker_tensor_release(log_prob_input);

    const size_t norm_shape[] = {2};
    const float norm_input_data[] = {1.0f, 3.0f};
    const float norm_scale_data[] = {1.0f, 1.0f};
    const float norm_bias_data[] = {0.0f, 0.0f};
    const float norm_target_data[] = {0.0f, 1.0f};
    linker_tensor *norm_input = tensor(norm_input_data, 1, norm_shape, 1, 0);
    linker_tensor *norm_scale = tensor(norm_scale_data, 1, norm_shape, 1, 1);
    linker_tensor *norm_bias = tensor(norm_bias_data, 1, norm_shape, 1, 1);
    linker_tensor *norm_target = tensor(norm_target_data, 1, norm_shape, 0, 0);
    linker_tensor *layer_norm = linker_tensor_layer_norm(norm_input, norm_scale,
        norm_bias, 1e-5f, error, sizeof(error));
    CHECK(layer_norm && NEAR(linker_tensor_data(layer_norm)[0], -0.999995f, 2e-5f) &&
          NEAR(linker_tensor_data(layer_norm)[1], 0.999995f, 2e-5f),
          "layer norm normalizes the final feature axis");
    linker_tensor *layer_loss = linker_tensor_mse(layer_norm, norm_target, error, sizeof(error));
    CHECK(layer_loss && linker_tensor_backward(layer_loss, error, sizeof(error)) == LINKER_TENSOR_OK,
          "layer norm gradients propagate through the scalar loss");
    const float norm_epsilon = 1e-3f;
    float ln_num0 = (normalization_objective(1.0f + norm_epsilon, 3.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0) -
                     normalization_objective(1.0f - norm_epsilon, 3.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0)) /
                    (2.0f * norm_epsilon);
    float ln_num1 = (normalization_objective(1.0f, 3.0f + norm_epsilon, 1.0f, 1.0f, 0.0f, 0.0f, 0) -
                     normalization_objective(1.0f, 3.0f - norm_epsilon, 1.0f, 1.0f, 0.0f, 0.0f, 0)) /
                    (2.0f * norm_epsilon);
    CHECK(NEAR(linker_tensor_grad(norm_input)[0], ln_num0, 3e-3f) &&
          NEAR(linker_tensor_grad(norm_input)[1], ln_num1, 3e-3f),
          "layer norm input gradients match finite differences");
    float ln_scale_num0 = (normalization_objective(1.0f, 3.0f, 1.0f + norm_epsilon,
        1.0f, 0.0f, 0.0f, 0) - normalization_objective(1.0f, 3.0f,
        1.0f - norm_epsilon, 1.0f, 0.0f, 0.0f, 0)) / (2.0f * norm_epsilon);
    float ln_bias_num1 = (normalization_objective(1.0f, 3.0f, 1.0f, 1.0f,
        0.0f, norm_epsilon, 0) - normalization_objective(1.0f, 3.0f, 1.0f,
        1.0f, 0.0f, -norm_epsilon, 0)) / (2.0f * norm_epsilon);
    CHECK(NEAR(linker_tensor_grad(norm_scale)[0], ln_scale_num0, 3e-3f) &&
          NEAR(linker_tensor_grad(norm_bias)[1], ln_bias_num1, 3e-3f),
          "layer norm scale and bias gradients match finite differences");
    linker_tensor *rms_norm = linker_tensor_rms_norm(norm_input, norm_scale, 1e-5f,
        error, sizeof(error));
    CHECK(rms_norm && isfinite(linker_tensor_data(rms_norm)[0]) &&
          isfinite(linker_tensor_data(rms_norm)[1]), "RMS norm returns finite scaled values");
    CHECK(linker_tensor_zero_grad(norm_input, error, sizeof(error)) == LINKER_TENSOR_OK &&
          linker_tensor_zero_grad(norm_scale, error, sizeof(error)) == LINKER_TENSOR_OK,
          "zero normalization gradients before RMS backward");
    linker_tensor *rms_loss = linker_tensor_mse(rms_norm, norm_target, error, sizeof(error));
    CHECK(rms_loss && linker_tensor_backward(rms_loss, error, sizeof(error)) == LINKER_TENSOR_OK,
          "RMS norm gradients propagate through the scalar loss");
    float rms_num0 = (normalization_objective(1.0f + norm_epsilon, 3.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1) -
                      normalization_objective(1.0f - norm_epsilon, 3.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1)) /
                     (2.0f * norm_epsilon);
    float rms_num1 = (normalization_objective(1.0f, 3.0f + norm_epsilon, 1.0f, 1.0f, 0.0f, 0.0f, 1) -
                      normalization_objective(1.0f, 3.0f - norm_epsilon, 1.0f, 1.0f, 0.0f, 0.0f, 1)) /
                     (2.0f * norm_epsilon);
    CHECK(NEAR(linker_tensor_grad(norm_input)[0], rms_num0, 3e-3f) &&
          NEAR(linker_tensor_grad(norm_input)[1], rms_num1, 3e-3f),
          "RMS norm input gradients match finite differences");
    float rms_scale_num1 = (normalization_objective(1.0f, 3.0f, 1.0f,
        1.0f + norm_epsilon, 0.0f, 0.0f, 1) - normalization_objective(1.0f,
        3.0f, 1.0f, 1.0f - norm_epsilon, 0.0f, 0.0f, 1)) /
        (2.0f * norm_epsilon);
    CHECK(NEAR(linker_tensor_grad(norm_scale)[1], rms_scale_num1, 3e-3f),
          "RMS norm scale gradient matches finite differences");
    linker_tensor_release(rms_loss);
    linker_tensor_release(rms_norm);
    linker_tensor_release(layer_loss);
    linker_tensor_release(layer_norm);
    linker_tensor_release(norm_target);
    linker_tensor_release(norm_bias);
    linker_tensor_release(norm_scale);
    linker_tensor_release(norm_input);

    const size_t row_shape[] = {2, 1}, feature_shape[] = {1, 2};
    const float row_data[] = {1.0f, 2.0f}, feature_data[] = {3.0f, 4.0f};
    const float zero_matrix_data[] = {0.0f, 0.0f, 0.0f, 0.0f};
    linker_tensor *row_tensor = tensor(row_data, 2, row_shape, 1, 0);
    linker_tensor *feature_tensor = tensor(feature_data, 2, feature_shape, 1, 0);
    linker_tensor *broadcast_sum = linker_tensor_binary(row_tensor, feature_tensor,
        LINKER_OP_ADD, error, sizeof(error));
    linker_tensor *broadcast_zero = tensor(zero_matrix_data, 2, matrix_shape, 0, 0);
    linker_tensor *broadcast_loss = linker_tensor_mse(broadcast_sum, broadcast_zero,
        error, sizeof(error));
    CHECK(broadcast_loss && linker_tensor_backward(broadcast_loss, error, sizeof(error)) == LINKER_TENSOR_OK &&
          NEAR(linker_tensor_grad(row_tensor)[0], 4.5f, 1e-6f) &&
          NEAR(linker_tensor_grad(row_tensor)[1], 5.5f, 1e-6f) &&
          NEAR(linker_tensor_grad(feature_tensor)[0], 4.5f, 1e-6f) &&
          NEAR(linker_tensor_grad(feature_tensor)[1], 5.5f, 1e-6f),
          "broadcast backward reduces gradients across expanded axes");
    linker_tensor_release(broadcast_loss);
    linker_tensor_release(broadcast_zero);
    linker_tensor_release(broadcast_sum);
    linker_tensor_release(feature_tensor);
    linker_tensor_release(row_tensor);

    /* ---- Phase 1 extensions: transpose, sum, one_hot, argmax, clip, Adam, MZT IO ---- */
    const size_t wide_shape[] = {2, 3};
    const float wide_values[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    linker_tensor *wide = tensor(wide_values, 2, wide_shape, 1, 0);
    CHECK(wide != NULL, "create rank-2 tensor for transpose tests");
    linker_tensor *flipped = wide ? linker_tensor_transpose(wide, error, sizeof(error)) : NULL;
    CHECK(flipped && linker_tensor_dim(flipped, 0) == 3 && linker_tensor_dim(flipped, 1) == 2 &&
          NEAR(linker_tensor_data(flipped)[0], 1.0f, 1e-6f) &&
          NEAR(linker_tensor_data(flipped)[1], 4.0f, 1e-6f) &&
          NEAR(linker_tensor_data(flipped)[5], 6.0f, 1e-6f),
          "transpose swaps the rank-2 shape and values");
    linker_tensor *flipped_sum = flipped ? linker_tensor_sum(flipped, error, sizeof(error)) : NULL;
    CHECK(flipped_sum && linker_tensor_rank(flipped_sum) == 0 &&
          NEAR(linker_tensor_data(flipped_sum)[0], 21.0f, 1e-6f),
          "sum reduces a tensor to a scalar");
    CHECK(linker_tensor_zero_grad(wide, error, sizeof(error)) == LINKER_TENSOR_OK,
          "clear gradients before transpose/sum backward");
    CHECK(flipped_sum && linker_tensor_backward(flipped_sum, error, sizeof(error)) == LINKER_TENSOR_OK,
          "transpose+sum backward succeeds");
    CHECK(wide && linker_tensor_grad(wide) &&
          NEAR(linker_tensor_grad(wide)[0], 1.0f, 1e-6f) &&
          NEAR(linker_tensor_grad(wide)[5], 1.0f, 1e-6f),
          "sum backward broadcasts the scalar gradient");
    linker_tensor_release(flipped_sum);
    linker_tensor_release(flipped);
    linker_tensor_release(wide);

    /* rank > 2 linear keeps axis 0 as the batch and flattens the rest. */
    const size_t oh_shape[] = {2, 2, 2};
    const float oh_values[] = {1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f};
    linker_tensor *oh_input = tensor(oh_values, 3, oh_shape, 1, 0);
    const size_t fold_w_shape[] = {4, 1};
    const float fold_w_values[] = {10.0f, 100.0f, 10.0f, 100.0f};
    linker_tensor *fold_w = tensor(fold_w_values, 2, fold_w_shape, 1, 1);
    linker_tensor *fold_out = (oh_input && fold_w) ?
        linker_tensor_linear(oh_input, fold_w, NULL, error, sizeof(error)) : NULL;
    CHECK(fold_out && linker_tensor_rank(fold_out) == 2 &&
          linker_tensor_dim(fold_out, 0) == 2 && linker_tensor_dim(fold_out, 1) == 1 &&
          NEAR(linker_tensor_data(fold_out)[0], 110.0f, 1e-6f) &&
          NEAR(linker_tensor_data(fold_out)[1], 110.0f, 1e-6f),
          "linear flattens non-batch axes into the feature row");
    linker_tensor *fold_loss = fold_out ? linker_tensor_sum(fold_out, error, sizeof(error)) : NULL;
    CHECK(fold_loss &&
          linker_tensor_zero_grad(oh_input, error, sizeof(error)) == LINKER_TENSOR_OK &&
          linker_tensor_zero_grad(fold_w, error, sizeof(error)) == LINKER_TENSOR_OK &&
          linker_tensor_backward(fold_loss, error, sizeof(error)) == LINKER_TENSOR_OK &&
          NEAR(linker_tensor_grad(oh_input)[0], 10.0f, 1e-6f) &&
          NEAR(linker_tensor_grad(oh_input)[1], 100.0f, 1e-6f) &&
          NEAR(linker_tensor_grad(fold_w)[0], 2.0f, 1e-6f) &&
          NEAR(linker_tensor_grad(fold_w)[1], 0.0f, 1e-6f),
          "folded linear backward routes gradients through the reshape");
    linker_tensor_release(fold_loss);
    linker_tensor_release(fold_out);
    linker_tensor_release(fold_w);
    linker_tensor_release(oh_input);

    /* cross-entropy folds both operands to [groups, classes]. */
    const size_t ce_shape[] = {2, 1, 2};
    const float ce_logits_values[] = {2.0f, 0.0f, 0.0f, 2.0f};
    linker_tensor *ce_logits = tensor(ce_logits_values, 3, ce_shape, 1, 0);
    const float ce_target_values[] = {1.0f, 0.0f, 0.0f, 1.0f};
    linker_tensor *ce_targets = tensor(ce_target_values, 3, ce_shape, 0, 0);
    linker_tensor *ce_loss = (ce_logits && ce_targets) ?
        linker_tensor_cross_entropy(ce_logits, ce_targets, error, sizeof(error)) : NULL;
    CHECK(ce_loss && linker_tensor_rank(ce_loss) == 0 && linker_tensor_data(ce_loss)[0] < 0.13f,
          "cross entropy folds rank-3 logits and targets");
    linker_tensor_release(ce_loss);
    linker_tensor_release(ce_targets);
    linker_tensor_release(ce_logits);

    const size_t ids_shape[] = {3};
    const float ids_values[] = {2.0f, 0.0f, 1.0f};
    linker_tensor *ids = tensor(ids_values, 1, ids_shape, 0, 0);
    linker_tensor *one_hot = ids ? linker_tensor_one_hot(ids, 3, error, sizeof(error)) : NULL;
    CHECK(one_hot && linker_tensor_dim(one_hot, 0) == 3 && linker_tensor_dim(one_hot, 1) == 3 &&
          NEAR(linker_tensor_data(one_hot)[2], 1.0f, 1e-6f) &&
          NEAR(linker_tensor_data(one_hot)[3], 1.0f, 1e-6f) &&
          NEAR(linker_tensor_data(one_hot)[7], 1.0f, 1e-6f) &&
          NEAR(linker_tensor_data(one_hot)[0], 0.0f, 1e-6f) &&
          NEAR(linker_tensor_data(one_hot)[5], 0.0f, 1e-6f),
          "one_hot expands ids into unit rows");
    const float bad_ids_values[] = {3.0f};
    linker_tensor *bad_ids = tensor(bad_ids_values, 1, ids_shape, 0, 0);
    linker_tensor *bad_one_hot = bad_ids ? linker_tensor_one_hot(bad_ids, 3, error, sizeof(error)) : NULL;
    CHECK(!bad_one_hot, "one_hot rejects out-of-range ids");
    linker_tensor_release(bad_one_hot);
    linker_tensor_release(bad_ids);
    linker_tensor_release(one_hot);
    linker_tensor_release(ids);

    const float logits_values[] = {1.0f, 7.0f, 3.0f, 9.0f, 2.0f, 2.0f};
    linker_tensor *logits_row = tensor(logits_values, 2, wide_shape, 0, 0);
    linker_tensor *picked = logits_row ? linker_tensor_argmax(logits_row, error, sizeof(error)) : NULL;
    CHECK(picked && linker_tensor_rank(picked) == 2 &&
          linker_tensor_dim(picked, 0) == 2 && linker_tensor_dim(picked, 1) == 1 &&
          NEAR(linker_tensor_data(picked)[0], 1.0f, 1e-6f) &&
          NEAR(linker_tensor_data(picked)[1], 0.0f, 1e-6f),
          "argmax returns first-max indices per row");
    const float scalar_values[] = {5.0f};
    linker_tensor *scalar = tensor(scalar_values, 0, NULL, 0, 0);
    linker_tensor *bad_argmax = scalar ? linker_tensor_argmax(scalar, error, sizeof(error)) : NULL;
    CHECK(!bad_argmax, "argmax rejects scalar tensors");
    linker_tensor_release(bad_argmax);
    linker_tensor_release(scalar);
    linker_tensor_release(picked);
    linker_tensor_release(logits_row);

    const size_t vec_shape[] = {2};
    const float zero_values[] = {0.0f, 0.0f};
    const float strong_scale_values[] = {3.0f, 4.0f};
    const float weak_scale_values[] = {0.3f, 0.4f};
    linker_tensor *clip_param = tensor(zero_values, 1, vec_shape, 1, 1);
    linker_tensor *strong_scale = tensor(strong_scale_values, 1, vec_shape, 0, 0);
    linker_tensor *weak_scale = tensor(weak_scale_values, 1, vec_shape, 0, 0);
    CHECK(clip_param && strong_scale && weak_scale, "create clipping parameter and scales");
    linker_tensor *clip_mul = clip_param && strong_scale ?
        linker_tensor_binary(clip_param, strong_scale, LINKER_OP_MUL, error, sizeof(error)) : NULL;
    linker_tensor *clip_loss = clip_mul ? linker_tensor_sum(clip_mul, error, sizeof(error)) : NULL;
    CHECK(clip_loss &&
          linker_tensor_zero_grad(clip_param, error, sizeof(error)) == LINKER_TENSOR_OK &&
          linker_tensor_backward(clip_loss, error, sizeof(error)) == LINKER_TENSOR_OK,
          "weighted-sum backward produces gradient [3, 4]");
    CHECK(clip_param && linker_tensor_grad(clip_param) &&
          NEAR(linker_tensor_grad(clip_param)[0], 3.0f, 1e-6f),
          "clipping setup gradient is [3, 4]");
    CHECK(clip_param &&
          linker_tensor_clip_grad_norm(clip_param, 2.5f, error, sizeof(error)) == LINKER_TENSOR_OK &&
          NEAR(linker_tensor_grad(clip_param)[0], 1.5f, 1e-6f) &&
          NEAR(linker_tensor_grad(clip_param)[1], 2.0f, 1e-6f),
          "clip_grad_norm rescales gradients to the max norm");
    linker_tensor *weak_mul = clip_param && weak_scale ?
        linker_tensor_binary(clip_param, weak_scale, LINKER_OP_MUL, error, sizeof(error)) : NULL;
    linker_tensor *weak_loss = weak_mul ? linker_tensor_sum(weak_mul, error, sizeof(error)) : NULL;
    CHECK(weak_loss &&
          linker_tensor_zero_grad(clip_param, error, sizeof(error)) == LINKER_TENSOR_OK &&
          linker_tensor_backward(weak_loss, error, sizeof(error)) == LINKER_TENSOR_OK &&
          linker_tensor_clip_grad_norm(clip_param, 2.5f, error, sizeof(error)) == LINKER_TENSOR_OK &&
          NEAR(linker_tensor_grad(clip_param)[0], 0.3f, 1e-6f),
          "clip_grad_norm leaves smaller gradients untouched");
    linker_tensor_release(weak_loss);
    linker_tensor_release(weak_mul);
    linker_tensor_release(clip_loss);
    linker_tensor_release(clip_mul);
    linker_tensor_release(weak_scale);
    linker_tensor_release(strong_scale);
    linker_tensor_release(clip_param);

    const size_t adam_shape[] = {1};
    const float adam_start[] = {1.0f};
    const float half_values[] = {0.5f};
    linker_tensor *adam_param = tensor(adam_start, 1, adam_shape, 1, 1);
    linker_tensor *adam_scale = tensor(half_values, 1, adam_shape, 0, 0);
    CHECK(adam_param && adam_scale, "create Adam parameter");
    linker_tensor *adam_mul = adam_param && adam_scale ?
        linker_tensor_binary(adam_param, adam_scale, LINKER_OP_MUL, error, sizeof(error)) : NULL;
    linker_tensor *adam_loss = adam_mul ? linker_tensor_sum(adam_mul, error, sizeof(error)) : NULL;
    CHECK(adam_loss &&
          linker_tensor_zero_grad(adam_param, error, sizeof(error)) == LINKER_TENSOR_OK &&
          linker_tensor_backward(adam_loss, error, sizeof(error)) == LINKER_TENSOR_OK,
          "Adam setup produces gradient 0.5");
    CHECK(adam_param &&
          linker_tensor_adam_step(adam_param, 0.1f, error, sizeof(error)) == LINKER_TENSOR_OK &&
          NEAR(linker_tensor_data(adam_param)[0], 0.9f, 1e-4f),
          "Adam first step moves against the gradient");
    CHECK(adam_param &&
          linker_tensor_adam_step(adam_param, 0.1f, error, sizeof(error)) == LINKER_TENSOR_OK &&
          NEAR(linker_tensor_data(adam_param)[0], 0.8f, 1e-3f),
          "Adam second step keeps the constant-gradient pace");
    CHECK(adam_param &&
          linker_tensor_adam_step(adam_param, -1.0f, error, sizeof(error)) == LINKER_TENSOR_INVALID_ARGUMENT,
          "Adam rejects nonpositive learning rates");
    linker_tensor_release(adam_loss);
    linker_tensor_release(adam_mul);
    linker_tensor_release(adam_scale);
    linker_tensor_release(adam_param);

    linker_tensor *adamw_param = tensor(adam_start, 1, adam_shape, 1, 1);
    linker_tensor *adamw_scale = tensor(half_values, 1, adam_shape, 0, 0);
    linker_tensor *adamw_mul = adamw_param && adamw_scale ?
        linker_tensor_binary(adamw_param, adamw_scale, LINKER_OP_MUL, error, sizeof(error)) : NULL;
    linker_tensor *adamw_loss = adamw_mul ? linker_tensor_sum(adamw_mul, error, sizeof(error)) : NULL;
    CHECK(adamw_loss &&
          linker_tensor_zero_grad(adamw_param, error, sizeof(error)) == LINKER_TENSOR_OK &&
          linker_tensor_backward(adamw_loss, error, sizeof(error)) == LINKER_TENSOR_OK &&
          linker_tensor_adamw_step(adamw_param, 0.1f, 0.1f, error, sizeof(error)) == LINKER_TENSOR_OK &&
          NEAR(linker_tensor_data(adamw_param)[0], 0.89f, 1e-3f),
          "AdamW applies decoupled weight decay before the update");
    linker_tensor_release(adamw_loss);
    linker_tensor_release(adamw_mul);
    linker_tensor_release(adamw_scale);
    linker_tensor_release(adamw_param);

    const size_t file_shape[] = {2, 2};
    const float file_values[] = {1.5f, -2.25f, 3.125f, 4.0f};
    linker_tensor *file_source = tensor(file_values, 2, file_shape, 0, 0);
    const char *mzt_path = "/tmp/linker_tensor_test_roundtrip.mzt";
    CHECK(file_source &&
          linker_tensor_to_file(file_source, mzt_path, error, sizeof(error)) == LINKER_TENSOR_OK,
          "tensor_to_file writes MZT/1 bytes");
    linker_tensor *file_loaded = linker_tensor_from_file(mzt_path, error, sizeof(error));
    CHECK(file_loaded && linker_tensor_rank(file_loaded) == 2 &&
          linker_tensor_dim(file_loaded, 0) == 2 && linker_tensor_dim(file_loaded, 1) == 2 &&
          NEAR(linker_tensor_data(file_loaded)[0], 1.5f, 1e-6f) &&
          NEAR(linker_tensor_data(file_loaded)[1], -2.25f, 1e-6f) &&
          NEAR(linker_tensor_data(file_loaded)[2], 3.125f, 1e-6f) &&
          !linker_tensor_requires_grad(file_loaded) && !linker_tensor_is_parameter(file_loaded),
          "tensor_from_file round-trips values bit-exactly");
    CHECK(file_loaded &&
          linker_tensor_mark_parameter(file_loaded, error, sizeof(error)) == LINKER_TENSOR_OK &&
          linker_tensor_requires_grad(file_loaded) && linker_tensor_is_parameter(file_loaded) &&
          NEAR(linker_tensor_grad(file_loaded)[0], 0.0f, 1e-6f),
          "mark_parameter promotes a loaded tensor to a trainable parameter");
    linker_tensor *bad_load = linker_tensor_from_file("/tmp/definitely-missing-linker-file.mzt",
                                                      error, sizeof(error));
    CHECK(!bad_load, "tensor_from_file rejects missing files");
    linker_tensor_release(bad_load);
    linker_tensor_release(file_loaded);
    linker_tensor_release(file_source);

    linker_tensor_release(fit_loss);
    linker_tensor_release(target);
    linker_tensor_release(prediction);
    linker_tensor_release(input);
    linker_tensor_release(weight);
    linker_tensor_release(loss);
    linker_tensor_release(slice);
    linker_tensor_release(reshaped);
    linker_tensor_release(sum);
    linker_tensor_release(col);
    linker_tensor_release(y);
    linker_tensor_release(x);
    CHECK(linker_tensor_live_count() == 0, "releasing graph nodes frees all tensors");
    if (!failures)
        printf("tensor tests passed (CPU backend: %s)\n", linker_cpu_backend());
    return failures ? 1 : 0;
}
