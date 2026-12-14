# Build a small neural network with Linker

This runnable Mozhi example trains a native **2 → 2 → 1** network to learn addition from four examples. It uses the current MZX ABI v1 API directly; Linker does not yet provide `Sequential`, `nn.Module`, or other high-level layer-builder objects.

## Install and run

Install the published package using a Mozhi CLI with MZX support, then run the example from the Linker checkout:

```sh
mz i github:mozhi-cb/Linker@v0.4.0
mz examples/neural_math.mz
```

The example is also run in CI against the installed binary package. It checks that the MSE falls below its initial value and that the final training example is predicted correctly within a broad tolerance. Those checks demonstrate this tiny arithmetic fit only; they are not evidence of general model-training or LLM capability.

## Network layout

- **Input:** a batch with two features per row, `[x1, x2]`.
- **Hidden:** a trainable linear transform from 2 to 2 features, followed by ReLU.
- **Output:** a trainable linear transform from 2 features to one predicted value.
- **Objective:** mean-squared error against `x1 + x2` targets, optimized with SGD.

The key operations are ordinary supported MZX exports:

```mozhi
let hidden_pre = linker.tensor_linear(features, hidden_weight, hidden_bias)
let hidden = linker.tensor_relu(hidden_pre)
let prediction = linker.tensor_linear(hidden, output_weight, output_bias)
let loss = linker.tensor_mse(prediction, targets)
linker.tensor_backward(loss)
linker.optimizer_sgd_step(hidden_weight, 0.05)
```

See the complete, memory-cleaning training loop in [`examples/neural_math.mz`](../examples/neural_math.mz). Parameters are initialized explicitly because the current API does not include random initialization or a high-level layer constructor. The example frees per-step intermediate handles so the eager graph does not grow across epochs.

## Next: a real-data classification example

For a less synthetic training task, see the [Iris classifier walkthrough](iris-classifier.md) and [`examples/iris_classifier.mz`](../examples/iris_classifier.mz). It trains a 4 → 8 → 3 classifier on 120 measured flower examples and evaluates 30 held-out rows with cross-entropy. Both examples use the same existing low-level MZX tensor API.

## Current limits

This is a small float32 CPU example using the current eager tensor API. It is not a general neural-network framework: there is no model/Sequential API, automatic batching or data loader, initializer library, Adam optimizer, checkpointing, GPU support, or image pipeline. This addition example uses a tiny synthetic dataset; the Iris example demonstrates a small embedded real-data tabular task, not production training.

Image and icon classification are future work, not current support. Linker would first need documented image decoding and tensor layout rules, image operators (for example convolution), and tests using real labeled image samples before any vision capability is claimed.
