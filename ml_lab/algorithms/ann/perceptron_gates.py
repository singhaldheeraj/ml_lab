"""Use the perceptron learning rule on AND, OR, and XOR truth tables."""
import numpy as np

from ml_lab.algorithms.supervised.perceptron import Perceptron
from ml_lab.core import plotting as P
from ml_lab.core.base import AlgorithmDemo
from ml_lab.core.params import Bool, Choice, Float, Int
from ml_lab.core.registry import register


@register
class PerceptronLogicGatesDemo(AlgorithmDemo):
    name = "Perceptron Logic Gates"
    category = "Artificial Neural Networks"
    group = "Perceptron"
    order = 10
    params = [
        Choice("gate", "AND", ["AND", "OR", "XOR"]),
        Float("learning_rate", 1.0, 0.05, 2.0, 0.05),
        Int("epochs", 30, 1, 200),
        Bool("shuffle", False),
        Bool("animate_each_update", False),
    ]
    info = """
    ## Learning a logic gate
    The four input pairs are the truth table. A single perceptron predicts
        step(w\u2081x\u2081 + w\u2082x\u2082 + b)
    For a misclassified example, its signed error changes both weights and bias. The
    decision line moves until all points are separated, if a separating line exists.

    ## Convergence and the XOR limitation
    AND and OR are linearly separable, so the perceptron convergence theorem applies to these
    finite, separable examples. XOR is not linearly separable: its errors keep cycling, which
    demonstrates why a hidden layer and nonlinear activations are useful.
    """

    def setup_figure(self, fig):
        fig.clear()
        self.fig = fig
        self.ax = fig.add_subplot(1, 2, 1)
        self.ax_errors = fig.add_subplot(1, 2, 2)

    def _draw(self, X, y, gate, model, errors, epoch):
        self.ax.clear()
        P.plot_regions(self.ax, model.predict, X, 2, res=90)
        P.scatter_classes(self.ax, X, y, s=90)
        P.set_limits(self.ax, X, pad=0.8)
        predictions = model.predict(X)
        P.style(self.ax, f"{gate} truth table: epoch {epoch + 1}",
                "input x1", "input x2")
        self.ax.legend(fontsize=7, loc="lower right")
        P.textbox(self.ax, f"w = [{model.w[0]:.2f}, {model.w[1]:.2f}]\nb = {model.b:.2f}\n"
                           f"predictions {predictions.tolist()}")
        self.ax_errors.clear()
        self.ax_errors.plot(np.arange(1, len(errors) + 1), errors, "o-", color=P.color(3))
        P.style(self.ax_errors, "Mistakes per epoch", "epoch", "misclassified rows")

    def run(self, data, p):
        _ = data
        X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
        y = {
            "AND": np.array([0, 0, 0, 1]),
            "OR": np.array([0, 1, 1, 1]),
            "XOR": np.array([0, 1, 1, 0]),
        }[p.gate]
        model = Perceptron(p.learning_rate)
        errors, updates = [], 0
        rng = np.random.default_rng(0)
        for epoch, sample, mistakes in model.fit_steps(X, y, p.epochs, p.shuffle, rng):
            if sample is not None:
                updates += 1
                if p.animate_each_update and not self.fast_forward:
                    self._draw(X, y, p.gate, model, errors + [mistakes], epoch)
                    yield f"epoch {epoch + 1}: update {updates} on truth-table row {sample}"
                continue
            errors.append(mistakes)
            self._draw(X, y, p.gate, model, errors, epoch)
            if mistakes == 0:
                yield f"{p.gate} converged in {epoch + 1} epochs ({updates} updates)"
                return
            yield f"epoch {epoch + 1}: {mistakes} mistakes; w={model.w.round(2)}, b={model.b:.2f}"
        self.log(f"{p.gate} did not converge after {p.epochs} epochs")
        yield f"{p.gate} stopped after {p.epochs} epochs without convergence"
