from architectures import MLP
from tensor import Tensor as t, CUPY_AVAILABLE

# ---- Load data (always on CPU first) ----
print("loading training data")
training_data = t([])
training_data.load_csv("training_letters.csv", 31123, 1025)

print("loading test data")
test_data = t([])
test_data.load_csv("test_letters.csv", 31200, 1025)

print("normalizing")
training_data.data[:, 1:] = 2.0 * training_data.data[:, 1:] / 255.0 - 1.0
test_data.data[:, 1:]     = 2.0 * test_data.data[:, 1:] / 255.0 - 1.0

print("separating labels")
training_pixels = t(training_data.data[:, 1:])
training_labels = t([[0.0] * 26] * 31123)
test_pixels     = t(test_data.data[:, 1:])
test_labels     = t([[0.0] * 26] * 31200)

training_labels_score = training_data.data[:, 0].astype(int)
test_labels_score     = test_data.data[:, 0].astype(int)

import numpy as np
for i in range(31123):
    training_labels[i][training_labels_score[i]] = 1.0
for i in range(31200):
    test_labels[i][test_labels_score[i]] = 1.0

# ---- Pick device ----
device = 'cuda' if CUPY_AVAILABLE else 'cpu'
print(f"Using device: {device}")

# Move data to GPU
training_pixels = training_pixels.cuda() if device == 'cuda' else training_pixels
training_labels = training_labels.cuda() if device == 'cuda' else training_labels
test_pixels     = test_pixels.cuda()     if device == 'cuda' else test_pixels
test_labels     = test_labels.cuda()     if device == 'cuda' else test_labels

# ---- Train ----
mlp = MLP.MLP(1024, [512, 256], 26,
               learning_rate=0.01,
               name="mlp",
               device=device)

mlp.train(training_pixels, training_labels, 20, 128)
mlp.evaluate(test_pixels, test_labels)