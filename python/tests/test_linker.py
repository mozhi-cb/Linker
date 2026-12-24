import unittest

from linker import Adam, AdamW, Linear, ReLU, SGD, Sequential, Tensor, mse


class TensorTests(unittest.TestCase):
    def test_matmul_and_gradients(self):
        left = Tensor([[1.0, 2.0]], requires_grad=True)
        right = Tensor([[3.0], [4.0]], requires_grad=True)
        result = left @ right
        self.assertEqual(result.tolist(), [[11.0]])
        result.backward()
        self.assertEqual(left.grad, [3.0, 4.0])
        self.assertEqual(right.grad, [1.0, 2.0])

    def test_relu_and_mse_backward(self):
        values = Tensor([[-1.0, 3.0]], requires_grad=True)
        loss = mse(values.relu(), Tensor([[0.0, 1.0]]))
        self.assertEqual(loss.shape, ())
        self.assertAlmostEqual(loss.item(), 2.0)
        loss.backward()
        self.assertEqual(values.grad, [0.0, 2.0])

    def test_rejects_non_rectangular_data(self):
        with self.assertRaises(ValueError):
            Tensor([[1.0], [2.0, 3.0]])


class ModelTests(unittest.TestCase):
    def test_linear_regression_training(self):
        model = Sequential(Linear(1, 1, seed=7))
        optimizer = SGD(model.parameters(), lr=0.05)
        inputs = Tensor([[-2.0], [-1.0], [0.0], [1.0], [2.0]])
        targets = Tensor([[-3.0], [-1.0], [1.0], [3.0], [5.0]])  # y = 2x + 1

        initial_loss = mse(model(inputs), targets).item()
        for _ in range(160):
            optimizer.zero_grad()
            loss = mse(model(inputs), targets)
            loss.backward()
            optimizer.step()
        final_loss = mse(model(inputs), targets).item()

        self.assertLess(final_loss, initial_loss * 0.001)
        prediction = model(Tensor([[3.0]])).tolist()[0][0]
        self.assertAlmostEqual(prediction, 7.0, places=2)

    def test_relu_layer(self):
        output = ReLU()(Tensor([[-2.0, 0.0, 3.0]]))
        self.assertEqual(output.tolist(), [[0.0, 0.0, 3.0]])


class Phase1ExtensionTests(unittest.TestCase):
    def test_transpose_forward_and_backward(self):
        tensor = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
        flipped = tensor.transpose()
        self.assertEqual(flipped.tolist(), [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]])
        self.assertEqual(flipped.sum().item(), 21.0)
        flipped.sum().backward()
        self.assertEqual(tensor.grad, [1.0] * 6)

    def test_sum_reduces_to_scalar(self):
        tensor = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
        total = tensor.sum()
        self.assertEqual(total.shape, ())
        self.assertEqual(total.item(), 10.0)
        total.backward()
        self.assertEqual(tensor.grad, [1.0, 1.0, 1.0, 1.0])

    def test_argmax_and_one_hot(self):
        logits = Tensor([[1.0, 7.0, 3.0], [9.0, 2.0, 2.0]])
        self.assertEqual(logits.argmax().tolist(), [[1.0], [0.0]])
        ids = Tensor([2.0, 0.0, 1.0])
        self.assertEqual(ids.one_hot(3).tolist(),
                         [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        with self.assertRaises(ValueError):
            Tensor([3.0]).one_hot(3)

    def test_clip_grad_norm(self):
        tensor = Tensor([[0.0, 0.0]], requires_grad=True)
        (tensor * Tensor([[3.0, 4.0]])).sum().backward()
        self.assertEqual(tensor.grad, [3.0, 4.0])
        norm = tensor.clip_grad_norm(2.5)
        self.assertAlmostEqual(norm, 5.0, places=6)
        self.assertAlmostEqual(tensor.grad[0], 1.5, places=6)
        self.assertAlmostEqual(tensor.grad[1], 2.0, places=6)
        norm = tensor.clip_grad_norm(2.5)
        self.assertAlmostEqual(norm, 2.5, places=6)

    def test_adam_matches_constant_gradient_pace(self):
        tensor = Tensor([[1.0]], requires_grad=True)
        optimizer = Adam([tensor], lr=0.1)
        for _ in range(2):
            optimizer.zero_grad()
            (tensor * Tensor([[0.5]])).sum().backward()
            optimizer.step()
        self.assertAlmostEqual(tensor.data[0], 0.8, places=3)

    def test_adamw_applies_decoupled_decay(self):
        tensor = Tensor([[1.0]], requires_grad=True)
        optimizer = AdamW([tensor], lr=0.1, weight_decay=0.1)
        optimizer.zero_grad()
        (tensor * Tensor([[0.5]])).sum().backward()
        optimizer.step()
        self.assertAlmostEqual(tensor.data[0], 0.89, places=3)


if __name__ == "__main__":
    unittest.main()
