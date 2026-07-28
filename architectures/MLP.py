import numpy as np
from tensor import Tensor as t, CUPY_AVAILABLE

try:
    import cupy as cp
except ImportError:
    cp = np

class MLP:
    def __init__(self, input_size, hidden_sizes, output_size,
                 learning_rate=0.01, name="model", device='cpu'):
        self.input_size    = input_size
        self.hidden_sizes  = hidden_sizes
        self.output_size   = output_size
        self.learning_rate = learning_rate
        self.name          = name
        self.device        = device

        print(f"initializing {self.name} on {self.device}")

        self.weights = []
        self.bias    = []

        layer_sizes = [input_size] + hidden_sizes + [output_size]
        for i in range(len(layer_sizes) - 1):
            w = t([], device=device)
            b = t([], device=device)
            w.random((layer_sizes[i], layer_sizes[i + 1]))
            b.zeros((1, layer_sizes[i + 1]))
            self.weights.append(w)
            self.bias.append(b)

        # Cache for backward pass
        n_layers = len(self.weights)
        self.input_weights  = [None] * n_layers
        self.output_weights = [None] * n_layers

    def to(self, device):
        """Move all weights to device."""
        self.device = device
        self.weights = [w.cuda() if device == 'cuda' else w.cpu()
                        for w in self.weights]
        self.bias    = [b.cuda() if device == 'cuda' else b.cpu()
                        for b in self.bias]
        return self

    def forward(self, x):
        current = x
        for i in range(len(self.weights) - 1):
            z = current * self.weights[i] + self.bias[i]
            self.input_weights[i]  = z
            current = z.relu()
            self.output_weights[i] = current

        z = current * self.weights[-1] + self.bias[-1]
        self.input_weights[-1]  = z
        output = z.softmax()
        self.output_weights[-1] = output
        return output

    def backward(self, output, input_x, target):
        xp = cp if self.device == 'cuda' and CUPY_AVAILABLE else np
        
        n  = input_x.shape()[0]
        delta = t(output.data - target.data, device=self.device)

        for layer in range(len(self.weights) - 1, -1, -1):
            prev = input_x if layer == 0 \
                else self.output_weights[layer - 1]

            dW = t(prev.data.T @ delta.data / n, device=self.device)
            db = t(xp.sum(delta.data, axis=0, keepdims=True) / n,
                   device=self.device)

            if layer > 0:
                delta = t(
                    (delta.data @ self.weights[layer].data.T)
                    * self.input_weights[layer - 1].relu_backward().data,
                    device=self.device)

            self.weights[layer].data -= self.learning_rate * dW.data
            self.bias[layer].data    -= self.learning_rate * db.data

    def train(self, input_x, target, epochs, batch_size=64):
        xp = cp if self.device == 'cuda' and CUPY_AVAILABLE else np
        n  = input_x.shape()[0]
        losses = []

        for epoch in range(epochs):
            indices    = np.random.permutation(n)
            epoch_loss = 0.0
            n_batches  = 0

            for start in range(0, n, batch_size):
                idx     = indices[start : start + batch_size]
                x_batch = t(input_x.data[idx],  device=self.device)
                y_batch = t(target.data[idx],    device=self.device)

                output      = self.forward(x_batch)
                epoch_loss += output.loss(y_batch)
                n_batches  += 1
                self.backward(output, x_batch, y_batch)

            avg_loss = epoch_loss / n_batches
            losses.append(avg_loss)
            print(f"Epoch {epoch + 1}, Loss: {avg_loss:.6f}")
            self.evaluate(input_x, target)

        self.save()
        return losses

    def predict(self, input_x):
        output = self.forward(input_x)
        return output.argmax(axis=1)  # always returns numpy

    def evaluate(self, input_x, target):
        predictions = self.predict(input_x)
        true_labels = np.argmax(target.numpy(), axis=1)
        accuracy    = np.mean(predictions == true_labels)
        print(f"Accuracy: {accuracy * 100:.6f}%")
        return accuracy

    def save(self):
        import os
        os.makedirs(self.name, exist_ok=True)
        for i, (w, b) in enumerate(zip(self.weights, self.bias)):
            w.save(f"{self.name}/weight_{i}")
            b.save(f"{self.name}/bias_{i}")

    def load(self):
        for i in range(len(self.weights)):
            self.weights[i].load(f"{self.name}/weight_{i}.npy")
            self.bias[i].load(f"{self.name}/bias_{i}.npy")