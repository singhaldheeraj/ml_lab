"""Step through a complete MLP training cycle on the XOR problem."""
import numpy as np

from ml_lab.algorithms.ann.tools import ACTIVATIONS
from ml_lab.algorithms.supervised.mlp import MLP
from ml_lab.core import plotting as P
from ml_lab.core.base import ClassificationDemo
from ml_lab.core.params import Choice, Float, Int
from ml_lab.core.registry import register


@register
class BackpropagationXORDemo(ClassificationDemo):
    name = "XOR: Forward & Backpropagation"
    category = "Artificial Neural Networks"
    group = "Training Tools"
    order = 10
    click_to_add = False
    params = [
        Int("hidden_units", 4, 2, 16),
        Choice("activation", "tanh", list(ACTIVATIONS)),
        Choice("optimizer", "Adam", ["SGD", "Momentum", "Adam"]),
        Choice("training_mode", "mini-batch", ["online", "mini-batch", "full-batch"]),
        Int("batch_size", 2, 1, 4),
        Float("learning_rate", 0.05, 0.001, 0.5, 0.001),
        Int("epochs", 300, 10, 2000, 10),
        Int("draw_every", 10, 1, 100),
        Int("seed", 5, 0, 999),
    ]
    info = """
    ## Why XOR matters
    A single linear decision boundary cannot separate the XOR truth table. A hidden layer
    creates intermediate nonlinear features that let the output layer separate the classes.

    ## One complete training cycle
    1. Forward propagation computes each layer's weighted sums and activations.
    2. Softmax probabilities are compared with one-hot labels using cross-entropy.
    3. Backpropagation applies the chain rule from output error through hidden layers.
    4. The optimizer updates weights and biases; repeat for each epoch.

    The gradient panel shows per-layer gradient magnitude. Compare online, mini-batch, and
    full-batch updates, or change the learning rate/optimizer. Batch size affects update
    frequency; too-large learning rates can destabilize training.
    """

    def data_params(self):
        return []

    def make_data(self, p):
        _ = p
        X = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
        y = np.array([0, 1, 1, 0])
        return {"X": X, "y": y, "Xt": X.copy(), "yt": y.copy()}

    def setup_figure(self, fig):
        fig.clear()
        self.fig = fig
        grid = fig.add_gridspec(2, 2, width_ratios=[1.35, 1])
        self.ax = fig.add_subplot(grid[:, 0])
        self.ax_history = fig.add_subplot(grid[0, 1])
        self.ax_gradient = fig.add_subplot(grid[1, 1])

    def run(self, data, p):
        X, y = data["X"], data["y"]
        Y = np.eye(2)[y]
        rng = np.random.default_rng(p.seed)
        net = MLP([2, p.hidden_units, 2], p.activation, rng)
        losses, accuracies = [], []
        batch_size = {"online": 1, "mini-batch": p.batch_size, "full-batch": len(X)}[p.training_mode]
        for epoch in range(p.epochs):
            order = rng.permutation(len(X))
            for start in range(0, len(X), batch_size):
                indices = order[start:start + batch_size]
                gW, gb, _ = net.backward(X[indices], Y[indices], 0.0)
                net.update(gW, gb, p.learning_rate, p.optimizer)

            gW, gb, loss = net.backward(X, Y, 0.0)
            accuracy = float(np.mean(net.predict(X) == y))
            losses.append(loss)
            accuracies.append(accuracy)
            if epoch % p.draw_every and epoch != p.epochs - 1:
                continue

            self.draw_model(data, net.predict, lambda grid: net.proba(grid)[:, 1],
                            title=f"XOR MLP · {p.training_mode}", res=90)
            P.textbox(self.ax, f"epoch {epoch + 1}\nloss {loss:.4f}\naccuracy {accuracy:.0%}\n"
                               f"parameters {sum(w.size + b.size for w, b in zip(net.W, net.b))}")
            self.ax_history.clear()
            self.ax_history.plot(losses, color=P.color(3), label="cross-entropy")
            self.ax_history.set_yscale("log")
            self.ax_history.set_ylim(bottom=max(min(losses) * 0.7, 1e-6))
            P.style(self.ax_history, "Training loss", "epoch", "cross-entropy")
            self.ax_gradient.clear()
            gradient_norms = [float(np.sqrt(np.sum(gw ** 2) + np.sum(gb ** 2)))
                              for gw, gb in zip(gW, gb)]
            self.ax_gradient.bar(np.arange(len(gradient_norms)), gradient_norms, color=P.color(2))
            self.ax_gradient.set_xticks(np.arange(len(gradient_norms)))
            self.ax_gradient.set_xticklabels([f"layer {i + 1}" for i in range(len(gradient_norms))])
            P.style(self.ax_gradient, "Backpropagated gradient norm", "layer", "gradient norm")
            yield (f"epoch {epoch + 1}/{p.epochs}: loss={loss:.4f}, accuracy={accuracy:.0%}, "
                   f"layer gradient norms={[round(value, 3) for value in gradient_norms]}")
            if accuracy == 1.0 and loss < 0.02:
                break
        yield f"XOR training finished: final loss={losses[-1]:.4f}, accuracy={accuracies[-1]:.0%}"
