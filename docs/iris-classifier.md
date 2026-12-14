# Train a classifier on the Iris dataset

This runnable Mozhi example trains a native **4 → 8 ReLU → 3** multilayer perceptron (MLP) using labeled flower measurements from the Iris sample dataset. Unlike the synthetic addition tutorial, this one has a held-out evaluation set. It composes existing MZX ABI v1 operations; it does not add or imply a high-level `Sequential`/`nn.Module` API.

## Dataset and split

The example includes all 150 rows from a pinned [`mwaskom/seaborn-data/iris.csv` snapshot](https://github.com/mwaskom/seaborn-data/blob/20bd6ee57729baea0cc8b05397cc34eb4af8b452/iris.csv); that repository attributes Iris to the [UCI Iris dataset](https://archive.ics.uci.edu/dataset/53/iris). Each row has four measured features—sepal length, sepal width, petal length, and petal width—and one of three species labels. The measurements are divided by ten; labels are encoded as one-hot target rows.

Every fifth row is held out before training, giving 120 training examples and 30 test examples, balanced across the three species. The split and initialization are deterministic so the CI check is repeatable. The dataset is embedded in the `.mz` source, so running the example does not download data or require Python.

## Install and run

```sh
mz i github:mozhi-cb/Linker@v0.4.0
mz examples/iris_classifier.mz
```

The example runs in CI against the installed binary package. It evaluates the held-out rows after training and asserts that at least 24 of 30 are classified correctly, and that held-out cross-entropy is lower than before training. This is a small educational demonstration on one fixed split, not a benchmark or a generalization guarantee.

## Training flow

- **Input:** batches of 120 rows by four scaled measurements.
- **Hidden layer:** trainable 4-to-8 linear transform followed by ReLU.
- **Output layer:** trainable 8-to-3 linear transform producing class logits.
- **Objective:** mean cross-entropy against three-class one-hot labels.
- **Optimizer:** 10 full-batch reverse-mode updates using native SGD at a fixed learning rate; the small deterministic example is intentionally bounded for package smoke testing.
- **Evaluation:** the 30 held-out rows are not included in any optimizer step.

The central operations use the existing native tensor API:

```mozhi
let hidden_pre = linker.tensor_linear(train_features, hidden_weight, hidden_bias)
let hidden = linker.tensor_relu(hidden_pre)
let logits = linker.tensor_linear(hidden, output_weight, output_bias)
let loss = linker.tensor_cross_entropy(logits, train_targets)
linker.tensor_backward(loss)
linker.optimizer_sgd_step(hidden_weight, 0.5)
```

See [`examples/iris_classifier.mz`](../examples/iris_classifier.mz) for the full data, deterministic parameters, training loop, accuracy check, and explicit tensor cleanup.

## Scope and limitations

This demonstrates native C tensor computation, reverse-mode gradients, linear layers, ReLU, cross-entropy, and SGD on real labeled tabular measurements. It is not a production training pipeline: there is no CSV/data loader, automatic batching, shuffling, feature-statistics normalization, random initializer, reusable layer/model abstraction, Adam optimizer, checkpointing, GPU support, or image pipeline. The small fixed split and embedded data are for an integration example, not a substitute for broader ML validation.

Image and icon classification remain future work. The Iris example is tabular classification and provides no image decoding, image-layout contract, convolution, or vision model support.
