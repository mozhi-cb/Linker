"""Fit y = 2x + 1 with a single trainable CPU layer."""
from linker import Linear, SGD, Sequential, Tensor, mse

model = Sequential(Linear(1, 1, seed=7))
optimizer = SGD(model.parameters(), lr=0.05)
inputs = Tensor([[-2.0], [-1.0], [0.0], [1.0], [2.0]])
targets = Tensor([[-3.0], [-1.0], [1.0], [3.0], [5.0]])

for epoch in range(160):
    optimizer.zero_grad()
    loss = mse(model(inputs), targets)
    loss.backward()
    optimizer.step()
    if epoch % 40 == 0:
        print(f"epoch={epoch:3d} mse={loss.item():.6f}")

print("prediction at x=3:", model(Tensor([[3.0]])).tolist()[0][0])
