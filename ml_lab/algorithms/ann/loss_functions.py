"""Compare regression and classification loss functions."""
import numpy as np

from ml_lab.core import plotting as P
from ml_lab.core.base import AlgorithmDemo
from ml_lab.core.params import Choice, Float
from ml_lab.core.registry import register


@register
class LossFunctionsDemo(AlgorithmDemo):
    name = "Loss Functions"
    category = "Artificial Neural Networks"
    group = "Training Tools"
    order = 30
    params = [
        Float("residual", 1.5, 0.0, 4.0, 0.1),
        Choice("true_class", "class 1", ["class 0", "class 1"]),
        Float("probability", 0.8, 0.01, 0.99, 0.01),
    ]
    info = """
    ## Regression losses
    For four residuals `[e, -e, 0, 0]`, the panels compare mean squared error (MSE),
    mean absolute error (MAE), and root mean squared error (RMSE). Squaring penalizes large
    errors more; MAE grows linearly; RMSE has the target's original units.

    ## Classification losses
    Binary cross-entropy (BCE) scores the predicted probability for a binary label. Categorical
    cross-entropy (CCE) scores a one-hot target against a softmax probability vector; sparse
    CCE stores the same target as a class index. For two classes, these losses reduce to the
    same expression. Sigmoid+BCE and softmax+CCE give a simple output-layer gradient of
    predicted probability minus target.
    """

    def setup_figure(self, fig):
        fig.clear()
        self.fig = fig
        self.ax_regression = fig.add_subplot(1, 2, 1)
        self.ax = fig.add_subplot(1, 2, 2)

    def run(self, data, p):
        _ = data
        self.ax_regression.clear()
        self.ax.clear()
        magnitude = np.linspace(0.0, 4.0, 300)
        mse = magnitude ** 2 / 2
        mae = magnitude / 2
        rmse = magnitude / np.sqrt(2)
        self.ax_regression.plot(magnitude, mse, label="MSE", color=P.color(0))
        self.ax_regression.plot(magnitude, mae, label="MAE", color=P.color(1))
        self.ax_regression.plot(magnitude, rmse, label="RMSE", color=P.color(2))
        residual = abs(p.residual)
        self.ax_regression.scatter(
            [residual] * 3, [residual ** 2 / 2, residual / 2, residual / np.sqrt(2)],
            color=[P.color(0), P.color(1), P.color(2)], zorder=3)
        P.style(self.ax_regression, "Regression loss on a four-sample batch",
                "|residual|", "batch loss")
        self.ax_regression.legend(fontsize=8)

        probability_true = np.linspace(0.01, 0.99, 300)
        self.ax.plot(probability_true, -np.log(probability_true), label="true class 1",
                     color=P.color(0))
        self.ax.plot(probability_true, -np.log1p(-probability_true), label="true class 0",
                     color=P.color(1))
        q = p.probability if p.true_class == "class 1" else 1 - p.probability
        loss = float(-np.log(q))
        self.ax.scatter([p.probability], [loss], color=P.color(3), edgecolors="k", zorder=3)
        P.style(self.ax, "Classification cross-entropy", "predicted P(class 1)", "loss")
        self.ax.set_ylim(0, min(8, max(5, loss + 1)))
        self.ax.legend(fontsize=8)
        yield (f"regression residual={p.residual:g}; {p.true_class}, "
               f"P(class 1)={p.probability:.2f}: cross-entropy={loss:.4f}")
