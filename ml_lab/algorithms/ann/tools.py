"""Reusable NumPy helpers for small, inspectable neural networks."""
import numpy as np


def _sigmoid(z):
    return np.exp(-np.logaddexp(0.0, -z))


ACTIVATIONS = {
    "relu": (lambda z: np.maximum(z, 0), lambda z, _a: (z > 0).astype(float)),
    "leaky_relu": (lambda z: np.where(z > 0, z, 0.05 * z),
                   lambda z, _a: np.where(z > 0, 1.0, 0.05)),
    "tanh": (np.tanh, lambda _z, a: 1 - a ** 2),
    "sigmoid": (_sigmoid, lambda z, a: a * (1 - a)),
}

ACTIVATION_LIBRARY = {
    "step": (lambda z: (z >= 0).astype(float), lambda z, _a: np.zeros_like(z)),
    "identity": (lambda z: z, lambda z, _a: np.ones_like(z)),
    "sigmoid": ACTIVATIONS["sigmoid"],
    "tanh": ACTIVATIONS["tanh"],
    "relu": ACTIVATIONS["relu"],
    "leaky_relu": ACTIVATIONS["leaky_relu"],
    "elu": (lambda z: np.where(z >= 0, z, np.expm1(z)),
            lambda z, _a: np.where(z >= 0, 1.0, np.exp(z))),
}


def softmax(logits):
    logits = np.asarray(logits, dtype=float)
    if logits.ndim != 2:
        raise ValueError("softmax expects a 2-D array of batch-by-class logits")
    exp_logits = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp_logits / exp_logits.sum(axis=1, keepdims=True)


def parameter_count(layer_sizes, recurrent_hidden=False):
    """Count weights and biases in dense layers, optionally adding one hidden-state matrix."""
    if len(layer_sizes) < 2 or any(size < 1 for size in layer_sizes):
        raise ValueError("layer_sizes must contain at least two positive layer widths")
    count = sum(left * right + right for left, right in zip(layer_sizes[:-1], layer_sizes[1:]))
    if recurrent_hidden:
        if len(layer_sizes) < 3:
            raise ValueError("a recurrent hidden layer requires at least one hidden layer")
        count += layer_sizes[1] ** 2
    return count


def multiclass_cross_entropy(probabilities, labels):
    """Mean sparse categorical cross-entropy for integer class labels."""
    probabilities = np.asarray(probabilities, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if probabilities.ndim != 2 or labels.shape != (len(probabilities),):
        raise ValueError("expected an (n, classes) probability matrix and n class labels")
    return float(-np.log(np.clip(probabilities[np.arange(len(labels)), labels], 1e-12, 1.0)).mean())


def gradient_check(model, X, Y, l2=0.0, epsilon=1e-5):
    """Return flattened analytical and central-difference parameter gradients."""
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")

    weight_grads, bias_grads, _ = model.backward(X, Y, l2)
    analytical = np.concatenate([g.ravel() for g in weight_grads + bias_grads])
    numerical = []
    for parameter in model.W + model.b:
        for index in np.ndindex(parameter.shape):
            original = parameter[index]
            try:
                parameter[index] = original + epsilon
                loss_plus = model.backward(X, Y, l2)[2]
                parameter[index] = original - epsilon
                loss_minus = model.backward(X, Y, l2)[2]
            finally:
                parameter[index] = original
            numerical.append((loss_plus - loss_minus) / (2 * epsilon))
    return analytical, np.asarray(numerical)
