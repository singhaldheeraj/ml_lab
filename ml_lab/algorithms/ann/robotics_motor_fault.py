"""Train a small ANN to classify synthetic motor sensor features."""
import numpy as np

from ml_lab.algorithms.ann.tools import ACTIVATIONS
from ml_lab.algorithms.supervised.mlp import MLP
from ml_lab.core import plotting as P
from ml_lab.core.base import ClassificationDemo
from ml_lab.core.params import Choice, Float, Int
from ml_lab.core.registry import register


@register
class MotorFaultDetectionDemo(ClassificationDemo):
    name = "Motor Fault Detection"
    category = "Artificial Neural Networks"
    group = "Robotics & AI"
    order = 10
    click_to_add = False
    params = [
        Choice("activation", "tanh", list(ACTIVATIONS)),
        Float("learning_rate", 0.02, 0.001, 0.2, 0.001),
        Int("epochs", 250, 10, 1500, 10),
        Int("batch_size", 32, 1, 256),
        Int("draw_every", 10, 1, 100),
    ]
    info = """
    ## A small robotics/industrial example
    Two illustrative sensor features (normalized vibration and temperature rise) are used to
    classify nominal operation, a bearing fault, or imbalance. The toy data is generated from
    three noisy clusters; an MLP learns decision regions and is evaluated on separately
    generated test examples.

    Real fault detection needs measured time-series, careful feature engineering, representative
    fault labels, and validation across machines and operating conditions. This visualization
    is not a safety-certified detector. Other robotics examples in the Robotics Demos tab
    cover sensor fusion, localization, mapping, terrain recognition, and actuator calibration.
    Similar data-driven models can estimate inverse kinematics or drone attitude and classify
    object-recognition features. When accurate physical equations are available, compare a
    learned model with them and retain physics-based constraints for safety-critical control.
    """

    def data_params(self):
        return [
            Int("samples_per_condition", 100, 20, 500, 10, group="Data"),
            Float("sensor_noise", 0.35, 0.05, 1.5, 0.05, group="Data"),
            Int("seed", 2, 0, 999, group="Data"),
        ]

    def make_data(self, p):
        centers = np.array([[0.25, 0.25], [1.65, 0.45], [0.75, 1.7]])

        def sample(seed):
            rng = np.random.default_rng(seed)
            X = np.concatenate([
                center + rng.normal(0, p.sensor_noise, (p.samples_per_condition, 2))
                for center in centers
            ])
            y = np.repeat(np.arange(len(centers)), p.samples_per_condition)
            order = rng.permutation(len(X))
            return X[order], y[order]

        X, y = sample(p.seed)
        Xt, yt = sample(p.seed + 1000)
        return {"X": X, "y": y, "Xt": Xt, "yt": yt}

    def setup_figure(self, fig):
        fig.clear()
        self.fig = fig
        self.ax = fig.add_subplot(1, 2, 1)
        self.ax_history = fig.add_subplot(1, 2, 2)

    def run(self, data, p):
        X, y = data["X"], data["y"]
        Y = np.eye(self.n_classes(data))[y]
        rng = np.random.default_rng(p.seed + 1)
        net = MLP([2, 8, self.n_classes(data)], p.activation, rng)
        losses = []
        for epoch in range(p.epochs):
            order = rng.permutation(len(X))
            for start in range(0, len(X), p.batch_size):
                indices = order[start:start + p.batch_size]
                gW, gb, _ = net.backward(X[indices], Y[indices], 0.001)
                net.update(gW, gb, p.learning_rate, "Adam")
            _, _, loss = net.backward(X, Y, 0.001)
            losses.append(loss)
            if epoch % p.draw_every and epoch != p.epochs - 1:
                continue
            self.draw_model(data, net.predict, title="Synthetic motor-condition classifier", res=90)
            self.ax.set_xlabel("normalized vibration feature")
            self.ax.set_ylabel("temperature-rise feature")
            self.ax.legend(["nominal", "bearing fault", "imbalance"], fontsize=7, loc="lower right")
            train_accuracy, test_accuracy = self.accuracy(data, net.predict)
            P.textbox(self.ax, f"epoch {epoch + 1}\nloss {loss:.4f}\n"
                               f"train acc {train_accuracy:.1%}\ntest acc {test_accuracy:.1%}")
            self.ax_history.clear()
            self.ax_history.plot(losses, color=P.color(3))
            self.ax_history.set_yscale("log")
            P.style(self.ax_history, "Training cross-entropy + L2", "epoch", "loss")
            yield (f"epoch {epoch + 1}/{p.epochs}: loss={loss:.4f}, "
                   f"train={train_accuracy:.1%}, test={test_accuracy:.1%}")
