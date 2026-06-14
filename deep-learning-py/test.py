# test.py
from mlp import MLP
from tensor import Tensor

# ---------------- LOSS ---------------- #

def mse(pred, target):
    loss = Tensor(0.0)
    for p, t in zip(pred, target):
        diff = p - Tensor(t)
        loss = loss + diff * diff
    return loss

# ---------------- MODEL ---------------- #

mlp = MLP([
    {"inputs": 2, "nodes": 4, "activation": "relu"},
    {"nodes": 4, "activation": "relu"},
    {"nodes": 1, "activation": "sigmoid"}
])

data = [
    ([0, 0], [0]),
    ([0, 1], [1]),
    ([1, 0], [1]),
    ([1, 1], [0])
]

lr = 0.1

# ---------------- TRAIN LOOP ---------------- #

for epoch in range(100):
    total_loss = 0.0

    for x, y in data:
        pred = mlp.forward(x)
        loss = mse(pred, y)

        # Zero grads
        for p in mlp.parameters():
            p.grad = 0.0

        loss.backward()

        # SGD update
        for p in mlp.parameters():
            p.data -= lr * p.grad

        total_loss += loss.data

    if epoch % 20 == 0:
        print(f"Epoch {epoch}, Loss: {total_loss / len(data)}")

# ---------------- TEST ---------------- #

for x, y in data:
    pred = mlp.forward(x)
    print(f"Input {x} → Pred {pred[0].data:.4f}, True {y[0]}")
