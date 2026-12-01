"""Use K-fold validation to compare MLP sizes without touching the test set."""
import numpy as np

from ml_lab.algorithms.ann.tools import ACTIVATIONS, multiclass_cross_entropy
from ml_lab.algorithms.supervised.mlp import MLP
from ml_lab.core import plotting as P
from ml_lab.core.base import ClassificationDemo
from ml_lab.core.params import Choice, Float, Int
from ml_lab.core.registry import register


@register
class CrossValidationDemo(ClassificationDemo):
    name = "K-Fold Model Selection"
    category = "Artificial Neural Networks"
    group = "Generalization"
    order = 20
    default_dataset = "moons"
    default_n = 120
    default_noise = 0.25
    params = [
        Int("folds", 3, 3, 5),
        Choice("activation", "tanh", list(ACTIVATIONS)),
        Int("epochs", 100, 10, 500, 10),
        Int("batch_size", 32, 1, 256),
        Float("learning_rate", 0.02, 0.001, 0.2, 0.001),
        Float("l2", 0.001, 0.0, 0.1, 0.001),
    ]
    info = """
    ## K-fold cross-validation
    Split the training pool into K folds. Each fold is held out once while candidate MLP
    widths [2, 8, 24] train on the other K-1 folds. Compare mean validation cross-entropy
    (and its fold-to-fold spread) to select a width.

    The separate test set is not used during selection; it is evaluated once after training
    the selected width on the full training pool. This is model selection, not a guarantee
    that the selected network will generalize to a new domain.
    """

    def setup_figure(self, fig):
        fig.clear()
        self.fig = fig
        self.ax = fig.add_subplot(1, 2, 1)
        self.ax_cv = fig.add_subplot(1, 2, 2)

    def run(self, data, p):
        X, y = data["X"], data["y"]
        classes = self.n_classes(data)
        rng = np.random.default_rng(p.seed + 71)
        folds = np.array_split(rng.permutation(len(X)), p.folds)
        widths = [2, 8, 24]
        fold_losses = np.zeros((len(widths), p.folds))

        for width_index, width in enumerate(widths):
            for fold_index, validation_indices in enumerate(folds):
                training_indices = np.concatenate([
                    fold for index, fold in enumerate(folds) if index != fold_index
                ])
                model_rng = np.random.default_rng(p.seed + 100 * width + fold_index)
                model = MLP([X.shape[1], width, classes], p.activation, model_rng)
                for _ in model.fit_steps(
                        X[training_indices], y[training_indices], p.epochs,
                        p.learning_rate, p.batch_size, "Adam", p.l2, model_rng):
                    pass
                fold_losses[width_index, fold_index] = multiclass_cross_entropy(
                    model.proba(X[validation_indices]), y[validation_indices])

        mean_losses = fold_losses.mean(axis=1)
        std_losses = fold_losses.std(axis=1)
        selected_width = widths[int(np.argmin(mean_losses))]
        final_rng = np.random.default_rng(p.seed + 999)
        final_model = MLP([X.shape[1], selected_width, classes], p.activation, final_rng)
        for _ in final_model.fit_steps(
                X, y, p.epochs, p.learning_rate, p.batch_size, "Adam", p.l2, final_rng):
            pass
        test_accuracy = float(np.mean(final_model.predict(data["Xt"]) == data["yt"]))

        self.draw_model(data, final_model.predict,
                        title=f"Selected width {selected_width} after {p.folds}-fold CV", res=90)
        self.ax_cv.clear()
        P.textbox(self.ax, f"selected hidden width {selected_width}\n"
                           f"held-out test accuracy {test_accuracy:.1%}")
        positions = np.arange(len(widths))
        self.ax_cv.bar(positions, mean_losses, yerr=std_losses, capsize=5,
                       color=[P.color(index) for index in range(len(widths))])
        self.ax_cv.set_xticks(positions)
        self.ax_cv.set_xticklabels([str(width) for width in widths])
        P.style(self.ax_cv, f"{p.folds}-fold validation loss (mean ± std)",
                "candidate hidden width", "cross-entropy")
        yield (f"{p.folds}-fold CV selected width {selected_width}; "
               f"mean losses={[round(float(value), 4) for value in mean_losses]}; "
               f"held-out test accuracy={test_accuracy:.1%}")
