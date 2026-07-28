import numpy as np

# Try to import CuPy — fall back to NumPy if unavailable
try:
    import cupy as cp
    CUPY_AVAILABLE = True
except ImportError:
    cp = np  # cp is just an alias for np
    CUPY_AVAILABLE = False

def get_array_module(arr):
    """Returns cp if arr is on GPU, np if on CPU."""
    if CUPY_AVAILABLE:
        return cp.get_array_module(arr)
    return np

class Tensor:
    def __init__(self, data, device='cpu'):
        self.device = device

        if isinstance(data, Tensor):
            self.data = data.data
            self.device = data.device
        elif CUPY_AVAILABLE and isinstance(data, cp.ndarray):
            self.data = data
            self.device = 'cuda'
        elif isinstance(data, np.ndarray):
            self.data = data
        else:
            self.data = np.array(data)

        # Move to device if requested
        if device == 'cuda' and CUPY_AVAILABLE:
            if not isinstance(self.data, cp.ndarray):
                self.data = cp.array(self.data)
            self.device = 'cuda'

    # ---- Device management ----

    def cuda(self):
        """Move tensor to GPU."""
        if not CUPY_AVAILABLE:
            raise RuntimeError("CuPy not available")
        if self.device == 'cuda':
            return self
        return Tensor(cp.array(self.data), device='cuda')

    def cpu(self):
        """Move tensor to CPU."""
        if self.device == 'cpu':
            return self
        return Tensor(cp.asnumpy(self.data), device='cpu')

    def numpy(self):
        """Get underlying numpy array (downloads from GPU if needed)."""
        if self.device == 'cuda':
            return cp.asnumpy(self.data)
        return self.data

    @property
    def xp(self):
        """Returns the array module (cp or np) for this tensor."""
        return get_array_module(self.data)

    # ---- All ops now use self.xp instead of np ----

    T = property(lambda self: Tensor(self.data.T, device=self.device))

    def __add__(self, other):
        if isinstance(other, Tensor):
            if other.shape()[0] != 1:
                return Tensor(self.xp.add(self.data, other.data),
                              device=self.device)
            else:
                return self.add_bias(other)
        else:
            return Tensor(self.xp.add(self.data, other),
                          device=self.device)

    def add_bias(self, bias):
        """Vectorized bias addition — no Python loops."""
        if isinstance(bias, Tensor):
            return Tensor(self.data + bias.data, device=self.device)
        return Tensor(self.data + bias, device=self.device)

    def __sub__(self, other):
        if isinstance(other, Tensor):
            return Tensor(self.data - other.data, device=self.device)
        return Tensor(self.data - other, device=self.device)

    def __mul__(self, other):
        if isinstance(other, Tensor):
            return Tensor(self.xp.matmul(self.data, other.data),
                          device=self.device)
        return Tensor(self.data * other, device=self.device)

    def multiply(self, other):
        if isinstance(other, Tensor):
            return Tensor(self.data * other.data, device=self.device)
        return Tensor(self.data * other, device=self.device)

    def __truediv__(self, other):
        if isinstance(other, Tensor):
            return Tensor(self.data / other.data, device=self.device)
        return Tensor(self.data / other, device=self.device)

    def __getitem__(self, index):
        return self.data[index]

    def __setitem__(self, index, value):
        self.data[index] = value

    def shape(self):
        return self.data.shape

    def reshape(self, new_shape):
        self.data = self.data.reshape(new_shape)

    def zeros(self, shape):
        self.data = self.xp.zeros(shape, dtype=self.xp.float32)

    def random(self, shape):
        fan_in = shape[0]
        std = self.xp.sqrt(2.0 / fan_in)
        self.data = self.xp.random.randn(*shape).astype(self.xp.float32) * std

    def transpose(self):
        return Tensor(self.data.T, device=self.device)

    def sum(self, axis=None):
        return Tensor(self.xp.sum(self.data, axis=axis),
                      device=self.device)

    def mean(self, axis=None):
        return Tensor(self.xp.mean(self.data, axis=axis),
                      device=self.device)

    def max(self, axis=None):
        return Tensor(self.xp.max(self.data, axis=axis),
                      device=self.device)

    def argmax(self, axis=None):
        result = self.xp.argmax(self.data, axis=axis)
        # Always return numpy for indexing/comparison on CPU
        if self.device == 'cuda':
            return cp.asnumpy(result)
        return result

    def relu(self):
        return Tensor(self.xp.maximum(0, self.data), device=self.device)

    def relu_backward(self):
        return Tensor((self.data > 0).astype(self.xp.float32),
                      device=self.device)

    def relu_derivative(self):
        return Tensor(self.data * (self.data > 0).astype(self.xp.float32),
                      device=self.device)

    def sigmoid(self):
        return Tensor(1.0 / (1.0 + self.xp.exp(-self.data)),
                      device=self.device)

    def tanh(self):
        return Tensor(self.xp.tanh(self.data), device=self.device)

    def softmax(self, axis=-1):
        shifted = self.data - self.xp.max(self.data, axis=axis,
                                           keepdims=True)
        exp_d = self.xp.exp(shifted)
        return Tensor(exp_d / self.xp.sum(exp_d, axis=axis, keepdims=True),
                      device=self.device)

    def layer_norm(self, axis=-1, epsilon=1e-5):
        mean = self.xp.mean(self.data, axis=axis, keepdims=True)
        var  = self.xp.var(self.data, axis=axis, keepdims=True)
        return Tensor((self.data - mean) / self.xp.sqrt(var + epsilon),
                      device=self.device)

    def dropout(self, rate):
        if not 0 <= rate < 1:
            raise ValueError("Dropout rate must be in [0, 1).")
        mask = self.xp.random.binomial(1, 1 - rate, size=self.data.shape)
        return Tensor(self.data * mask / (1 - rate), device=self.device)

    def loss(self, target, loss_type='cross_entropy'):
        xp = self.xp
        if loss_type == 'mse':
            return float(xp.mean((self.data - target.data) ** 2))
        elif loss_type == 'cross_entropy':
            log_probs   = xp.log(self.data + 1e-9)
            per_sample  = -xp.sum(target.data * log_probs, axis=1)
            result = float(xp.mean(per_sample))
            return result
        raise ValueError("Use 'mse' or 'cross_entropy'.")

    def copy(self):
        return Tensor(self.xp.copy(self.data), device=self.device)

    def save(self, filename):
        # Always save as numpy
        np.save(filename, self.numpy())

    def load(self, filename):
        self.data = np.load(filename)
        if self.device == 'cuda' and CUPY_AVAILABLE:
            self.data = cp.array(self.data)

    def load_csv(self, filename, rows, cols):
        self.data = np.loadtxt(filename, delimiter=',',
                               dtype=np.float32, skiprows=1)
        self.data = self.data.reshape(rows, cols)
        if self.device == 'cuda' and CUPY_AVAILABLE:
            self.data = cp.array(self.data)

    def __str__(self):
        return str(self.numpy())

    def __repr__(self):
        return f"Tensor({self.numpy()}, device='{self.device}')"