"""Visual comparison of common neural-network activations and their derivatives."""
import numpy as np

from ml_lab.algorithms.ann.tools import ACTIVATION_LIBRARY, softmax
from ml_lab.core import plotting as P
from ml_lab.core.base import AlgorithmDemo
from ml_lab.core.params import Float
from ml_lab.core.registry import register


@register
class ActivationFunctionsDemo(AlgorithmDemo):
    name = "Activation Functions"
    category = "Artificial Neural Networks"
    group = "Building Blocks"
    order = 10
    params = [Float("input_range", 6.0, 2.0, 12.0, 0.5)]
    info = """
    ## Idea
    An activation function adds non-linearity after a neuron's weighted sum. Without one,
    stacking layers is equivalent to a single linear transformation. Its derivative controls
    how much gradient can flow backward during training.

    ## Compare
    ReLU is simple but has zero gradient for negative inputs. Leaky ReLU keeps a small
    negative-side gradient. Tanh is centered around zero, while sigmoid saturates at both ends.
    ELU has a smooth negative side; the step function is useful for a perceptron but has zero
    derivative almost everywhere. Saturated sigmoid/tanh can cause vanishing gradients; a ReLU
    neuron that stays negative receives no gradient (the dying-ReLU problem). Softmax acts on a
    vector of logits, not one scalar.
    """

    def setup_figure(self, fig):
        fig.clear()
        self.fig = fig
        self.ax = fig.add_subplot(1, 3, 1)
        self.ax_derivative = fig.add_subplot(1, 3, 2)
        self.ax_softmax = fig.add_subplot(1, 3, 3)

    def run(self, data, p):
        _ = data
        self.ax.clear()
        self.ax_derivative.clear()
        self.ax_softmax.clear()
        x = np.linspace(-p.input_range, p.input_range, 500)
        for index, (name, (activation, derivative)) in enumerate(ACTIVATION_LIBRARY.items()):
            y = activation(x)
            grad = derivative(x, y)
            color = P.color(index)
            self.ax.plot(x, y, color=color, label=name)
            self.ax_derivative.plot(x, grad, color=color, label=name)
        logits = np.c_[x, np.zeros_like(x), np.full_like(x, -0.5)]
        probabilities = softmax(logits)
        for class_index in range(probabilities.shape[1]):
            self.ax_softmax.plot(x, probabilities[:, class_index],
                                 color=P.color(class_index), label=f"class {class_index}")
        P.style(self.ax, "Activation output", "weighted input", "activation")
        P.style(self.ax_derivative, "Activation derivative", "weighted input", "derivative")
        P.style(self.ax_softmax, "Softmax (three logits)", "class-0 logit", "probability")
        self.ax.legend(fontsize=8)
        self.ax_derivative.legend(fontsize=8)
        self.ax_softmax.legend(fontsize=8)
        yield f"Compared {len(ACTIVATION_LIBRARY)} scalar activations, derivatives, and softmax"
