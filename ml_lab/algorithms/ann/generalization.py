"""Explore validation, generalization, and early stopping with an MLP."""
import numpy as np

from ml_lab.algorithms.ann.tools import ACTIVATIONS
from ml_lab.algorithms.supervised.mlp import MLP
from ml_lab.core import plotting as P
from ml_lab.core.base import ClassificationDemo
from ml_lab.core.params import Choice, Float, Int
from ml_lab.core.registry import register


@register
class GeneralizationDemo(ClassificationDemo):
    name = "Validation & Early Stopping"
    category = "Artificial Neural Networks"
    group = "Generalization"
    order = 10
    default_dataset = "moons"
    default_n = 180
    default_noise = 0.25
    params = [
        Int("hidden_units", 16, 2, 64),
        Choice("activation", "tanh", list(ACTIVATIONS)),
        Choice("optimizer", "Adam", ["SGD", "Momentum", "Adam"]),
        Float("learning_rate", 0.02, 0.001, 0.2, 0.001),
        Int("batch_size", 32, 1, 256),
        Float("validation_fraction", 0.25, 0.1, 0.5, 0.05),
        Float("l2", 0.0, 0.0, 0.1, 0.001),
        Int("epochs", 300, 10, 2000, 10),
        Int("patience", 30, 1, 200),
        Float("min_delta", 0.0001, 0.0, 0.01, 0.0001),
        Int("draw_every", 10, 1, 100),
    ]
    info = """
    ## Three separate roles for data
    The training subset updates weights. The validation subset tracks model selection and
    early stopping. The independently generated test set is held out until the best validation
    checkpoint has been restored; it is not used to choose when to stop.

    ## Underfitting, overfitting, and generalization
    Compare training and validation loss while changing hidden-unit count, noise, and L2
    regularization. High errors on both can indicate underfitting; a widening gap can signal
    overfitting. This is a visual diagnostic, not a formal bias-variance decomposition.

    Early stopping retains the weights with the best validation loss and stops after `patience`
    epochs without an improvement of at least `min_delta`. This demo uses one hold-out
    validation split; K-fold cross-validation is a separate model-selection procedure.
    """

    def setup_figure(self, fig):
        fig.clear()
        self.fig = fig
        self.ax = fig.add_subplot(1, 2, 1)
        self.ax_history = fig.add_subplot(1, 2, 2)

    def run(self, data, p):
        rng = np.random.default_rng(p.seed + 23)
        order = rng.permutation(len(data["X"]))
        n_validation = min(len(order) - 1, max(1, int(round(len(order) * p.validation_fraction))))
        validation_indices, training_indices = order[:n_validation], order[n_validation:]
        X_train, y_train = data["X"][training_indices], data["y"][training_indices]
        X_validation, y_validation = data["X"][validation_indices], data["y"][validation_indices]
        Y_train = np.eye(self.n_classes(data))[y_train]
        net = MLP([X_train.shape[1], p.hidden_units, self.n_classes(data)], p.activation, rng)
        training_losses, validation_losses = [], []
        best_loss, best_epoch, best_weights, stale_epochs = float("inf"), 0, None, 0

        for epoch in range(p.epochs):
            batch_order = rng.permutation(len(X_train))
            for start in range(0, len(X_train), p.batch_size):
                indices = batch_order[start:start + p.batch_size]
                gW, gb, _ = net.backward(X_train[indices], Y_train[indices], p.l2)
                net.update(gW, gb, p.learning_rate, p.optimizer)

            _, _, train_loss = net.backward(X_train, Y_train, p.l2)
            _, _, validation_loss = net.backward(
                X_validation, np.eye(self.n_classes(data))[y_validation], p.l2)
            training_losses.append(train_loss)
            validation_losses.append(validation_loss)
            if validation_loss < best_loss - p.min_delta:
                best_loss, best_epoch, stale_epochs = validation_loss, epoch + 1, 0
                best_weights = ([weight.copy() for weight in net.W],
                               [bias.copy() for bias in net.b])
            else:
                stale_epochs += 1

            should_draw = (epoch % p.draw_every == 0 or epoch == p.epochs - 1
                           or stale_epochs >= p.patience)
            if should_draw and (not self.fast_forward or stale_epochs >= p.patience
                                or epoch == p.epochs - 1):
                self._draw(data, net, X_train, y_train, X_validation, y_validation,
                           training_losses, validation_losses, epoch + 1, best_epoch)
                yield (f"epoch {epoch + 1}: train loss={train_loss:.4f}, "
                       f"validation loss={validation_loss:.4f}, best epoch={best_epoch}")
            if stale_epochs >= p.patience:
                break

        net.W, net.b = best_weights
        final_train = float(np.mean(net.predict(X_train) == y_train))
        final_validation = float(np.mean(net.predict(X_validation) == y_validation))
        test_accuracy = float(np.mean(net.predict(data["Xt"]) == data["yt"]))
        self._draw(data, net, X_train, y_train, X_validation, y_validation,
                   training_losses, validation_losses, len(training_losses), best_epoch,
                   restored=True)
        P.textbox(self.ax, f"best epoch {best_epoch}\ntrain acc {final_train:.1%}\n"
                           f"validation acc {final_validation:.1%}\ntest acc {test_accuracy:.1%}")
        yield (f"restored epoch {best_epoch}: train={final_train:.1%}, "
               f"validation={final_validation:.1%}, held-out test={test_accuracy:.1%}")

    def _draw(self, data, net, X_train, y_train, X_validation, y_validation,
              training_losses, validation_losses, epoch, best_epoch, restored=False):
        fit_data = dict(data, X=X_train, y=y_train)
        self.draw_model(fit_data, net.predict, lambda grid: net.proba(grid)[:, 1],
                        title=(f"Restored best checkpoint: epoch {best_epoch}" if restored
                               else f"Current epoch {epoch}; best so far: {best_epoch}"),
                        res=90)
        self.ax.scatter(X_validation[:, 0], X_validation[:, 1], s=40, marker="x",
                        c=P.colors_for(y_validation), linewidths=1.5, zorder=5)
        self.ax_history.clear()
        self.ax_history.plot(np.maximum(training_losses, 1e-12), label="training", color=P.color(0))
        self.ax_history.plot(np.maximum(validation_losses, 1e-12), label="validation", color=P.color(3))
        self.ax_history.axvline(best_epoch - 1, color="0.35", linestyle="--", label="best checkpoint")
        self.ax_history.set_yscale("log")
        P.style(self.ax_history, f"Loss history through epoch {epoch}", "epoch", "cross-entropy + L2")
        self.ax_history.legend(fontsize=8)
