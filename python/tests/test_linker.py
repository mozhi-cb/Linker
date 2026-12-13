import unittest

from linker import Linear, ReLU, SGD, Sequential, Tensor, mse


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


if __name__ == "__main__":
    unittest.main()
