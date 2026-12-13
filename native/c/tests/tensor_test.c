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
