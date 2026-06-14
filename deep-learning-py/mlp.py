# mlp.py
import random
from tensor import Tensor

# ---------------- ACTIVATIONS ---------------- #

def relu(x):
    return x.relu()

def sigmoid(x):
    return x.sigmoid()

ACTIVATIONS = {
    "relu": relu,
    "sigmoid": sigmoid
}

# ---------------- LINEAR LAYER ---------------- #

class Linear:
    def __init__(self, in_features, out_features):
        self.W = [
            [Tensor(random.uniform(-1, 1)) for _ in range(out_features)]
            for _ in range(in_features)
        ]
        self.b = [Tensor(0.0) for _ in range(out_features)]

    def __call__(self, x):
        out = []
        for j in range(len(self.b)):
            z = self.b[j]
            for i in range(len(x)):
                z = z + x[i] * self.W[i][j]
            out.append(z)
        return out

    def parameters(self):
        params = []
        for row in self.W:
            params.extend(row)
        params.extend(self.b)
        return params


# ---------------- MLP ---------------- #

class MLP:
    def __init__(self, layers):
        self.layers = []
        self.activations = []

        for i, layer in enumerate(layers):
            in_size = layer["inputs"] if i == 0 else layers[i - 1]["nodes"]
            out_size = layer["nodes"]

            self.layers.append(Linear(in_size, out_size))
            self.activations.append(ACTIVATIONS[layer["activation"]])

    def forward(self, x):
        x = [Tensor(v) for v in x]

        for layer, act in zip(self.layers, self.activations):
            x = layer(x)
            x = [act(v) for v in x]

        return x

    def parameters(self):
        params = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params
