"""
import numpy as np
from tensor import Tensor as t, CUPY_AVAILABLE

try:
    import cupy as cp
except ImportError:
    cp = np


# ================================================================
# im2col / col2im — the core of fast convolution
# ================================================================

def im2col(x, filter_h, filter_w, stride=1, pad=0):
    # Convert image patches to columns for matrix-multiply convolution.
    # x: (N, C, H, W)
    # Returns: (N, C*filter_h*filter_w, out_h*out_w)
    xp = cp.get_array_module(x) if CUPY_AVAILABLE else np
    N, C, H, W = x.shape
    out_h = (H + 2 * pad - filter_h) // stride + 1
    out_w = (W + 2 * pad - filter_w) // stride + 1

    img = xp.pad(x, [(0,0), (0,0), (pad,pad), (pad,pad)],
                  mode='constant')
    col = xp.zeros((N, C, filter_h, filter_w, out_h, out_w),
                   dtype=x.dtype)

    for fh in range(filter_h):
        fh_max = fh + stride * out_h
        for fw in range(filter_w):
            fw_max = fw + stride * out_w
            col[:, :, fh, fw, :, :] = \
                img[:, :, fh:fh_max:stride, fw:fw_max:stride]

    # (N, C, fh, fw, oh, ow) → (N, oh*ow, C*fh*fw)
    col = col.transpose(0, 4, 5, 1, 2, 3)
    col = col.reshape(N * out_h * out_w, C * filter_h * filter_w)
    return col, out_h, out_w


def col2im(col, x_shape, filter_h, filter_w, stride=1, pad=0):
    # Inverse of im2col — used in backward pass.
    # col: (N*out_h*out_w, C*filter_h*filter_w)
    # Returns: (N, C, H, W)
    xp = cp.get_array_module(col) if CUPY_AVAILABLE else np
    N, C, H, W = x_shape
    out_h = (H + 2 * pad - filter_h) // stride + 1
    out_w = (W + 2 * pad - filter_w) // stride + 1

    col = col.reshape(N, out_h, out_w, C, filter_h, filter_w)
    col = col.transpose(0, 3, 4, 5, 1, 2)  # (N,C,fh,fw,oh,ow)

    img = xp.zeros((N, C, H + 2*pad, W + 2*pad), dtype=col.dtype)
    for fh in range(filter_h):
        fh_max = fh + stride * out_h
        for fw in range(filter_w):
            fw_max = fw + stride * out_w
            img[:, :, fh:fh_max:stride, fw:fw_max:stride] += \
                col[:, :, fh, fw, :, :]

    return img[:, :, pad:H+pad, pad:W+pad]


# ================================================================
# Individual layers
# ================================================================

class ConvLayer:
    # 2D Convolutional layer.
    # Input:  (N, C_in,  H, W)
    # Output: (N, C_out, out_h, out_w)
    def __init__(self, in_channels, out_channels,
                 kernel_size, stride=1, pad=0,
                 device='cpu'):
        self.C_in   = in_channels
        self.C_out  = out_channels
        self.kH = self.kW = kernel_size
        self.stride = stride
        self.pad    = pad
        self.device = device
        xp = cp if device == 'cuda' and CUPY_AVAILABLE else np

        # He initialization
        fan_in = in_channels * kernel_size * kernel_size
        std    = xp.sqrt(2.0 / fan_in)
        # W: (C_out, C_in, kH, kW) reshaped to (C_out, C_in*kH*kW) for matmul
        self.W = xp.random.randn(
            out_channels, in_channels * kernel_size * kernel_size
        ).astype(xp.float32) * std
        self.b = xp.zeros((out_channels,), dtype=xp.float32)

        # Saved for backward
        self._col    = None
        self._x_shape = None

    def forward(self, x):
        # x: numpy/cupy array (N, C_in, H, W)
        xp = cp.get_array_module(x) if CUPY_AVAILABLE else np
        self._x_shape = x.shape
        N = x.shape[0]

        col, out_h, out_w = im2col(
            x, self.kH, self.kW, self.stride, self.pad)
        self._col = col  # (N*oh*ow, C_in*kH*kW)

        # out = col @ W.T + b
        # col: (N*oh*ow, C_in*kH*kW)
        # W.T: (C_in*kH*kW, C_out)
        out = col @ self.W.T + self.b  # (N*oh*ow, C_out)
        out = out.reshape(N, out_h, out_w, self.C_out)
        out = out.transpose(0, 3, 1, 2)  # (N, C_out, oh, ow)
        return out

    def backward(self, d_out, lr):
        # d_out: (N, C_out, out_h, out_w)
        # Returns d_x: (N, C_in, H, W)
        xp = cp.get_array_module(d_out) if CUPY_AVAILABLE else np
        N = d_out.shape[0]

        # Reshape d_out to (N*oh*ow, C_out)
        d_out_r = d_out.transpose(0, 2, 3, 1)
        d_out_r = d_out_r.reshape(-1, self.C_out)

        # Gradients
        dW = d_out_r.T @ self._col           # (C_out, C_in*kH*kW)
        db = d_out_r.sum(axis=0)             # (C_out,)

        # d_col = d_out @ W
        d_col = d_out_r @ self.W             # (N*oh*ow, C_in*kH*kW)

        # Convert back to image shape
        d_x = col2im(d_col, self._x_shape,
                     self.kH, self.kW, self.stride, self.pad)

        # Update parameters
        self.W -= lr * dW
        self.b -= lr * db

        return d_x

    def to(self, device):
        self.device = device
        if device == 'cuda' and CUPY_AVAILABLE:
            self.W = cp.array(self.W)
            self.b = cp.array(self.b)
        else:
            self.W = cp.asnumpy(self.W) if isinstance(self.W, cp.ndarray) \
                     else self.W
            self.b = cp.asnumpy(self.b) if isinstance(self.b, cp.ndarray) \
                     else self.b
        return self


class MaxPool2D:
    # 2D Max Pooling.
    # Input/Output: (N, C, H, W) → (N, C, H//pool, W//pool)
    def __init__(self, pool_size=2):
        self.pool = pool_size
        self._mask = None   # saved for backward

    def forward(self, x):
        xp = cp.get_array_module(x) if CUPY_AVAILABLE else np
        N, C, H, W = x.shape
        p  = self.pool
        oh = H // p
        ow = W // p

        # Crop to divisible size
        x_crop = x[:, :, :oh*p, :ow*p]

        # Reshape to extract pools
        x_r = x_crop.reshape(N, C, oh, p, ow, p)
        out = x_r.max(axis=(3, 5))  # (N, C, oh, ow)

        # Save mask for backward
        self._x_shape = x.shape
        self._out     = out
        self._x_crop  = x_crop
        return out

    def backward(self, d_out):
        xp = cp.get_array_module(d_out) if CUPY_AVAILABLE else np
        N, C, oh, ow = d_out.shape
        p = self.pool

        # Expand d_out to (N, C, oh, p, ow, p)
        d_expanded = d_out[:, :, :, xp.newaxis, :, xp.newaxis]
        d_expanded = xp.broadcast_to(
            d_expanded, (N, C, oh, p, ow, p))

        # Mask: 1 where max was taken
        x_r    = self._x_crop.reshape(N, C, oh, p, ow, p)
        max_v  = self._out[:, :, :, xp.newaxis, :, xp.newaxis]
        mask   = (x_r == max_v).astype(xp.float32)

        # Handle ties by normalizing the mask
        mask_sum = mask.sum(axis=(3, 5), keepdims=True)
        mask /= xp.maximum(mask_sum, 1)

        d_x = (d_expanded * mask).reshape(
            N, C, oh * p, ow * p)

        # Pad back if original was larger
        N0, C0, H0, W0 = self._x_shape
        d_full = xp.zeros((N0, C0, H0, W0), dtype=d_out.dtype)
        d_full[:, :, :oh*p, :ow*p] = d_x
        return d_full


class FCLayer:
    #Fully connected layer with optional activation.
    def __init__(self, in_size, out_size, device='cpu'):
        self.device = device
        xp  = cp if device == 'cuda' and CUPY_AVAILABLE else np
        std = xp.sqrt(2.0 / in_size)
        self.W  = xp.random.randn(in_size, out_size).astype(xp.float32) * std
        self.b  = xp.zeros((1, out_size), dtype=xp.float32)
        self._x = None  # saved for backward

    def forward(self, x):
        self._x = x
        return x @ self.W + self.b  # (N, out_size)

    def backward(self, d_out, lr):
        xp = cp.get_array_module(d_out) if CUPY_AVAILABLE else np
        dW = self._x.T @ d_out / self._x.shape[0]
        db = d_out.sum(axis=0, keepdims=True) / self._x.shape[0]
        d_x = d_out @ self.W.T
        self.W -= lr * dW
        self.b -= lr * db
        return d_x

    def to(self, device):
        self.device = device
        if device == 'cuda' and CUPY_AVAILABLE:
            self.W = cp.array(self.W)
            self.b = cp.array(self.b)
        else:
            self.W = cp.asnumpy(self.W) if isinstance(self.W, cp.ndarray) \
                     else self.W
            self.b = cp.asnumpy(self.b) if isinstance(self.b, cp.ndarray) \
                     else self.b
        return self


# ================================================================
# Activations (as stateless functions on raw arrays)
# ================================================================

def relu(x):
    xp = cp.get_array_module(x) if CUPY_AVAILABLE else np
    return xp.maximum(0, x)

def relu_backward(x, d_out):
    return d_out * (x > 0)

def softmax(x):
    xp = cp.get_array_module(x) if CUPY_AVAILABLE else np
    e = xp.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def cross_entropy_loss(probs, targets):
    """"""
    probs:   (N, C) float array
    targets: (N, C) one-hot OR (N,) int array
    Returns: scalar loss, grad (N, C)
    """"""
    xp = cp.get_array_module(probs) if CUPY_AVAILABLE else np
    N  = probs.shape[0]

    if targets.ndim == 2:
        # One-hot → combined softmax+CE gradient
        grad = (probs - targets) / N
        loss = -xp.sum(targets * xp.log(probs + 1e-9)) / N
    else:
        # Integer labels
        grad = probs.copy()
        grad[xp.arange(N), targets] -= 1
        grad /= N
        loss = -xp.sum(xp.log(probs[xp.arange(N), targets] + 1e-9)) / N

    return float(loss), grad


# ================================================================
# CNN — puts it all together
# ================================================================

class CNN:
    """"""
    Configurable CNN:
      conv_configs: list of dicts with keys:
        out_channels, kernel_size, stride, pad, pool (bool)
      fc_sizes: list of hidden FC sizes before output
      num_classes: output classes
      input_shape: (C, H, W) — single sample shape

    Example for 28x28 grayscale (MNIST):
      CNN(input_shape=(1, 28, 28),
          conv_configs=[
              {'out_channels': 32, 'kernel_size': 3, 'pad': 1, 'pool': True},
              {'out_channels': 64, 'kernel_size': 3, 'pad': 1, 'pool': True},
          ],
          fc_sizes=[128],
          num_classes=10)

    Example for 32x32 RGB letters:
      CNN(input_shape=(1, 32, 32),
          conv_configs=[
              {'out_channels': 32, 'kernel_size': 3, 'pad': 1, 'pool': True},
              {'out_channels': 64, 'kernel_size': 3, 'pad': 1, 'pool': False},
          ],
          fc_sizes=[256],
          num_classes=26)
    """"""
    def __init__(self, input_shape, conv_configs, fc_sizes,
                 num_classes, lr=0.01, device='cpu'):
        self.lr      = lr
        self.device  = device

        C, H, W = input_shape
        self.conv_layers = []
        self.pool_layers = []
        self.use_pool    = []

        # Build conv layers and compute output shape
        for cfg in conv_configs:
            oc = cfg['out_channels']
            ks = cfg['kernel_size']
            st = cfg.get('stride', 1)
            pd = cfg.get('pad', 0)
            pool = cfg.get('pool', False)

            self.conv_layers.append(
                ConvLayer(C, oc, ks, st, pd, device))
            self.pool_layers.append(MaxPool2D(2) if pool else None)
            self.use_pool.append(pool)

            H = (H + 2*pd - ks) // st + 1
            W = (W + 2*pd - ks) // st + 1
            if pool:
                H //= 2
                W //= 2
            C = oc

        # Flatten size
        flat = C * H * W
        print(f"[CNN] Flat size after conv: {flat}")

        # Build FC layers
        self.fc_layers = []
        prev = flat
        for hidden in fc_sizes:
            self.fc_layers.append(FCLayer(prev, hidden, device))
            prev = hidden
        self.fc_layers.append(FCLayer(prev, num_classes, device))

        # Saved pre-activations for backward
        self._conv_inputs  = []
        self._conv_outputs = []
        self._relu_inputs  = []
        self._pool_inputs  = []
        self._pool_outputs = []
        self._fc_inputs    = []

    def to(self, device):
        self.device = device
        for layer in self.conv_layers:
            layer.to(device)
        for layer in self.fc_layers:
            layer.to(device)
        return self

    def _get_xp(self, arr):
        return cp.get_array_module(arr) if CUPY_AVAILABLE else np

    def forward(self, x):
        #x: (N, C, H, W) numpy or cupy array
        self._conv_inputs  = []
        self._conv_outputs = []
        self._relu_inputs  = []
        self._pool_inputs  = []
        self._pool_outputs = []

        current = x
        for i, (conv, pool, use_p) in enumerate(
                zip(self.conv_layers, self.pool_layers, self.use_pool)):

            self._conv_inputs.append(current)
            z = conv.forward(current)           # (N,C,H,W)
            self._relu_inputs.append(z)
            a = relu(z)                          # (N,C,H,W)
            self._conv_outputs.append(a)

            if use_p:
                self._pool_inputs.append(a)
                current = pool.forward(a)
                self._pool_outputs.append(current)
            else:
                self._pool_inputs.append(None)
                self._pool_outputs.append(None)
                current = a

        # Flatten: (N, C*H*W)
        N = x.shape[0]
        flat = current.reshape(N, -1)

        # FC layers with ReLU on hidden layers
        self._fc_inputs = []
        for i, fc in enumerate(self.fc_layers[:-1]):
            self._fc_inputs.append(flat)
            flat = relu(fc.forward(flat))

        # Last FC — no activation (softmax applied in loss)
        self._fc_inputs.append(flat)
        logits = self.fc_layers[-1].forward(flat)
        probs  = softmax(logits)
        return probs

    def backward(self, d_out):
        #d_out: gradient from loss (N, num_classes)
        # Backward through FC layers
        grad = d_out
        for i in range(len(self.fc_layers) - 1, -1, -1):
            fc   = self.fc_layers[i]
            grad = fc.backward(grad, self.lr)
            if i > 0:
                # Backprop through ReLU
                grad = relu_backward(self._fc_inputs[i], grad)

        # Reshape grad back to conv output shape
        N = d_out.shape[0]
        last_conv_out = self._pool_outputs[-1] \
            if self.use_pool[-1] \
            else self._conv_outputs[-1]
        grad = grad.reshape(last_conv_out.shape)

        # Backward through conv layers
        for i in range(len(self.conv_layers) - 1, -1, -1):
            conv   = self.conv_layers[i]
            pool   = self.pool_layers[i]
            use_p  = self.use_pool[i]

            if use_p:
                grad = pool.backward(grad)

            # Backprop through ReLU
            grad = relu_backward(self._relu_inputs[i], grad)

            # Backprop through conv (updates W, b internally)
            grad = conv.backward(grad, self.lr)

    def train_step(self, x, y):
        #Single batch forward + backward. Returns loss.
        probs      = self.forward(x)
        loss, grad = cross_entropy_loss(probs, y)
        self.backward(grad)
        return loss

    def predict(self, x):
        xp    = self._get_xp(x)
        probs = self.forward(x)
        preds = xp.argmax(probs, axis=1)
        if CUPY_AVAILABLE and isinstance(preds, cp.ndarray):
            preds = cp.asnumpy(preds)
        return preds

    def evaluate(self, x, y_onehot, batch_size=256):
        xp = self._get_xp(x)
        N  = x.shape[0]
        true_labels = xp.argmax(y_onehot, axis=1)
        if CUPY_AVAILABLE and isinstance(true_labels, cp.ndarray):
            true_labels = cp.asnumpy(true_labels)

        preds = []
        for start in range(0, N, batch_size):
            batch = x[start : start + batch_size]
            preds.append(self.predict(batch))

        preds = np.concatenate(preds)
        acc   = np.mean(preds == true_labels)
        print(f"Accuracy: {acc * 100:.4f}%")
        return acc

    def train(self, x, y, epochs=10, batch_size=64):
        xp = self._get_xp(x)
        N  = x.shape()[0]

        for epoch in range(epochs):
            indices    = np.random.permutation(N)
            epoch_loss = 0.0
            n_batches  = 0

            for start in range(0, N, batch_size):
                idx     = indices[start : start + batch_size]
                x_batch = x[idx]
                y_batch = y[idx]

                loss        = self.train_step(x_batch, y_batch)
                epoch_loss += loss
                n_batches  += 1

            avg_loss = epoch_loss / n_batches
            print(f"Epoch {epoch+1}  Loss: {avg_loss:.6f}")
            self.evaluate(x, y, batch_size)
"""