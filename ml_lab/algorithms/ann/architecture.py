"""Explore dense feedforward layers and a recurrent hidden-state connection."""
import numpy as np
from matplotlib.patches import FancyArrowPatch

from ml_lab.algorithms.ann.tools import ACTIVATIONS, parameter_count
from ml_lab.algorithms.supervised.mlp import MLP, draw_network
from ml_lab.core import plotting as P
from ml_lab.core.base import AlgorithmDemo
from ml_lab.core.params import Choice, Int
from ml_lab.core.registry import register


@register
class NetworkArchitectureDemo(AlgorithmDemo):
    name = "Network Architecture & Parameters"
    category = "Artificial Neural Networks"
    group = "Building Blocks"
    order = 2
    params = [
        Int("hidden_layers", 2, 1, 4),
        Int("neurons_per_layer", 4, 1, 12),
        Choice("topology", "feedforward", ["feedforward", "recurrent"]),
        Choice("activation", "tanh", list(ACTIVATIONS)),
        Int("seed", 3, 0, 999),
    ]
    info = """
    ## Topology and information flow
    A fully connected layer connects every neuron to every neuron in the next layer.
    Feedforward networks pass information input -> hidden layers -> output, with no cycles.
    A recurrent network adds a hidden-to-hidden connection so state from the previous time
    step influences the next one.

    ## Trainable parameter count
    A dense layer with `n_in` inputs and `n_out` neurons has
        n_in * n_out weights + n_out biases
    The recurrent option adds one `hidden_units * hidden_units` recurrent weight matrix.
    The right panel shows activations for one input or the hidden state across a sequence.
    """

    def setup_figure(self, fig):
        fig.clear()
        self.fig = fig
        self.ax = fig.add_subplot(1, 2, 1)
        self.ax_states = fig.add_subplot(1, 2, 2)

    def run(self, data, p):
        _ = data
        sizes = [2] + [p.neurons_per_layer] * p.hidden_layers + [2]
        rng = np.random.default_rng(p.seed)
        net = MLP(sizes, p.activation, rng)
        recurrent = p.topology == "recurrent"
        count = parameter_count(sizes, recurrent)
        self.ax_states.clear()
        draw_network(self.ax, net)
        self.ax.set_title(f"{p.topology}: {sizes}, {count} trainable parameters",
                          fontsize=10, fontweight="bold")
        if recurrent:
            self.ax.add_patch(FancyArrowPatch(
                (0.82, 0.88), (1.18, 0.88), connectionstyle="arc3,rad=-1.0",
                arrowstyle="-|>", mutation_scale=10, color=P.color(3), lw=1.5,
                transform=self.ax.transData))
            self.ax.text(1.0, 1.03, "state feedback", ha="center", color=P.color(3), fontsize=8)

        inputs = np.array([[0.8, -0.5], [-0.5, 0.9], [0.6, 0.7], [-0.9, -0.4]])
        if recurrent:
            recurrent_weights = rng.normal(0, 1 / np.sqrt(p.neurons_per_layer),
                                           (p.neurons_per_layer, p.neurons_per_layer))
            hidden = np.zeros(p.neurons_per_layer)
            states = []
            for x in inputs:
                z = x @ net.W[0] + hidden @ recurrent_weights + net.b[0]
                hidden = net.act(z)
                states.append(hidden.copy())
            state_matrix = np.asarray(states)
            self.ax_states.plot(np.arange(1, len(states) + 1), state_matrix)
            P.style(self.ax_states, "Hidden state across input sequence", "time step", "activation")
            self.ax_states.legend([f"neuron {i + 1}" for i in range(min(8, p.neurons_per_layer))],
                                  fontsize=7, ncol=2)
        else:
            activations, _ = net.forward(inputs[:1])
            magnitudes = [float(np.mean(np.abs(layer[0]))) for layer in activations]
            self.ax_states.bar(np.arange(len(magnitudes)), magnitudes, color=P.color(0))
            self.ax_states.set_xticks(np.arange(len(magnitudes)))
            self.ax_states.set_xticklabels(["input"] + [f"layer {i}" for i in range(1, len(sizes))])
            P.style(self.ax_states, "Mean |activation| as one input flows forward",
                    "network layer", "mean absolute activation")
        mode = "with a recurrent hidden state" if recurrent else "with feedforward information flow"
        yield f"{mode}: layer sizes {sizes}, {count} trainable parameters"
