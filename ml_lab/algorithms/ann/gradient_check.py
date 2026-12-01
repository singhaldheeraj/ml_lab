"""Numerically verify back-propagation gradients in the existing MLP."""
import numpy as np

from ml_lab.algorithms.ann.tools import ACTIVATIONS, gradient_check
from ml_lab.algorithms.supervised.mlp import MLP
from ml_lab.core import plotting as P
from ml_lab.core.base import AlgorithmDemo
from ml_lab.core.params import Choice, Float, Int
from ml_lab.core.registry import register


@register
class GradientCheckDemo(AlgorithmDemo):
    name = "Backpropagation Gradient Check"
    category = "Artificial Neural Networks"
    group = "Training Tools"
    order = 20
    params = [
        Choice("activation", "tanh", list(ACTIVATIONS)),
        Float("l2", 0.01, 0.0, 0.2, 0.01),
        Float("epsilon", 0.00001, 0.000001, 0.001, 0.000001),
        Int("seed", 7, 0, 999),
    ]
    info = """
    ## Idea
    Back-propagation computes gradients efficiently with the chain rule. This tool checks
    those gradients against central finite differences on a tiny network:
        numerical gradient ~= (loss(w + epsilon) - loss(w - epsilon)) / (2 * epsilon)

    The scatter should lie on the diagonal and relative errors should be small. This is a
    debugging tool for the implementation, not a way to train or benchmark a network.
    """

    def setup_figure(self, fig):
        fig.clear()
        self.fig = fig
        self.ax = fig.add_subplot(1, 2, 1)
        self.ax_error = fig.add_subplot(1, 2, 2)

    def run(self, data, p):
        rng = np.random.default_rng(p.seed)
        X = rng.normal(size=(5, 2))
        labels = np.array([0, 1, 1, 0, 1])
        Y = np.eye(2)[labels]
        net = MLP([2, 3, 2], p.activation, rng)
        analytic, numeric = gradient_check(net, X, Y, p.l2, p.epsilon)
        relative = np.abs(analytic - numeric) / np.maximum(1e-8, np.abs(analytic) + np.abs(numeric))
        maximum = float(relative.max())

        lo = min(analytic.min(), numeric.min())
        hi = max(analytic.max(), numeric.max())
        padding = max((hi - lo) * 0.08, 1e-8)
        self.ax.scatter(numeric, analytic, s=24, alpha=0.8, color=P.color(0))
        self.ax.plot([lo - padding, hi + padding], [lo - padding, hi + padding], "k--", lw=1)
        P.style(self.ax, "Analytical vs numerical gradients", "finite-difference gradient",
                "back-propagation gradient")

        self.ax_error.bar(np.arange(len(relative)), relative, color=P.color(3))
        self.ax_error.set_yscale("log")
        P.style(self.ax_error, "Relative error per parameter", "parameter index", "relative error")
        yield (f"{len(analytic)} parameters checked; maximum relative error "
               f"{maximum:.2e} (epsilon={p.epsilon:g})")
