"""Explore the parts of a single artificial neuron."""
import numpy as np

from ml_lab.algorithms.ann.tools import ACTIVATION_LIBRARY
from ml_lab.core import plotting as P
from ml_lab.core.base import AlgorithmDemo
from ml_lab.core.params import Choice, Float
from ml_lab.core.registry import register


@register
class ArtificialNeuronDemo(AlgorithmDemo):
    name = "Artificial Neuron"
    category = "Artificial Neural Networks"
    group = "Fundamentals"
    order = 1
    params = [
        Float("input_1", 0.8, -2.0, 2.0, 0.1),
        Float("input_2", -0.5, -2.0, 2.0, 0.1),
        Float("input_3", 0.4, -2.0, 2.0, 0.1),
        Float("weight_1", 1.2, -3.0, 3.0, 0.1),
        Float("weight_2", -0.7, -3.0, 3.0, 0.1),
        Float("weight_3", 0.5, -3.0, 3.0, 0.1),
        Float("bias", 0.2, -3.0, 3.0, 0.1),
        Choice("activation", "sigmoid", list(ACTIVATION_LIBRARY)),
    ]
    info = """
    ## From a biological idea to a mathematical model
    A biological neuron receives many signals and may fire when their combined effect is
    strong enough. An artificial neuron is a simplified computation, not a literal simulation:
        z = x\u2081w\u2081 + x\u2082w\u2082 + x\u2083w\u2083 + b
        output = activation(z)

    Inputs carry features, weights encode learned importance, and the bias shifts the
    threshold. A network represents knowledge in its learned weights and biases.

    ## Training data
    Labeled examples pair features with target classes or values (supervised learning).
    Unlabeled examples contain features only; clustering and self-organising maps discover
    structure without target labels. The existing Unsupervised and Robotics tabs demonstrate
    both styles of data-driven modeling.

    ## Applications
    ANN models can classify images or motor faults, estimate robot motion, and combine sensor
    features. Their predictions are learned from examples; they do not automatically enforce
    physical laws or safety constraints.
    """

    def setup_figure(self, fig):
        fig.clear()
        self.fig = fig
        self.ax = fig.add_subplot(1, 2, 1)
        self.ax_response = fig.add_subplot(1, 2, 2)

    def run(self, data, p):
        _ = data
        inputs = np.array([p.input_1, p.input_2, p.input_3])
        weights = np.array([p.weight_1, p.weight_2, p.weight_3])
        contributions = inputs * weights
        z = float(contributions.sum() + p.bias)
        activation, _ = ACTIVATION_LIBRARY[p.activation]
        output = float(activation(np.array([z]))[0])

        self.ax.clear()
        y_positions = np.array([0.75, 0.0, -0.75])
        for index, (y, x_value, weight, contribution) in enumerate(
                zip(y_positions, inputs, weights, contributions)):
            self.ax.plot([0.1, 1.4], [y, 0], color=P.color(index), lw=1.5 + abs(weight))
            self.ax.scatter(0.1, y, s=440, color="white", edgecolors=P.color(index), zorder=3)
            self.ax.text(0.1, y, f"x{index + 1}\n{x_value:.2f}", ha="center", va="center", fontsize=8)
            self.ax.text(0.62, y / 2 + 0.05, f"w{index + 1}={weight:.2f}", fontsize=8,
                         rotation=np.degrees(np.arctan2(-y, 1.3)))
            self.ax.text(1.0, y / 2 - 0.13, f"xw={contribution:.2f}", fontsize=7)
        self.ax.scatter(1.4, 0, s=900, color="#fdae6b", edgecolors="k", zorder=3)
        self.ax.text(1.4, 0, "Σ + b\n" + p.activation, ha="center", va="center", fontsize=8)
        self.ax.annotate("", xy=(2.35, 0), xytext=(1.75, 0),
                         arrowprops=dict(arrowstyle="->", lw=1.5))
        self.ax.scatter(2.55, 0, s=500, color="#9ecae1", edgecolors="k", zorder=3)
        self.ax.text(2.55, 0, f"output\n{output:.3f}", ha="center", va="center", fontsize=8)
        self.ax.text(1.4, -1.05, f"z = Σ(xᵢwᵢ) + b = {z:.3f}", ha="center", fontsize=9)
        self.ax.set(xlim=(-0.4, 3.05), ylim=(-1.35, 1.2), title="Signals, weights, bias, output")
        self.ax.axis("off")

        extent = max(3.0, abs(z) + 1.0)
        xs = np.linspace(-extent, extent, 500)
        self.ax_response.clear()
        self.ax_response.plot(xs, activation(xs), color=P.color(0))
        self.ax_response.scatter([z], [output], color=P.color(3), edgecolors="k", zorder=3)
        P.style(self.ax_response, f"{p.activation}: output at z={z:.2f}", "weighted sum z", "activation(z)")
        yield f"z={z:.3f}; activation={p.activation}; output={output:.3f}"
