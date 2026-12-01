"""Correctness tests for reusable ANN helpers."""
import unittest

import numpy as np

from ml_lab.algorithms.ann.tools import (
    ACTIVATIONS,
    ACTIVATION_LIBRARY,
    gradient_check,
    multiclass_cross_entropy,
    parameter_count,
    softmax,
)
from ml_lab.algorithms.supervised.mlp import MLP


class ANNToolsTests(unittest.TestCase):
    def test_activation_derivatives(self):
        x = np.array([-1.3, -0.2, 0.4, 1.1])
        epsilon = 1e-6
        for name, (activation, derivative) in ACTIVATIONS.items():
            with self.subTest(activation=name):
                expected = (activation(x + epsilon) - activation(x - epsilon)) / (2 * epsilon)
                np.testing.assert_allclose(derivative(x, activation(x)), expected, atol=1e-6)

    def test_sigmoid_and_softmax_are_stable(self):
        sigmoid, _ = ACTIVATIONS["sigmoid"]
        values = sigmoid(np.array([-1000.0, 0.0, 1000.0]))
        self.assertTrue(np.all(np.isfinite(values)))
        np.testing.assert_allclose(values, [0.0, 0.5, 1.0])

        probabilities = softmax(np.array([[1000.0, 999.0], [-1000.0, -999.0]]))
        self.assertTrue(np.all(np.isfinite(probabilities)))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)

    def test_activation_library_derivatives_and_parameter_count(self):
        x = np.array([-1.3, -0.2, 0.4, 1.1])
        epsilon = 1e-6
        for name, (activation, derivative) in ACTIVATION_LIBRARY.items():
            with self.subTest(activation=name):
                expected = (activation(x + epsilon) - activation(x - epsilon)) / (2 * epsilon)
                np.testing.assert_allclose(derivative(x, activation(x)), expected, atol=1e-6)
        self.assertEqual(parameter_count([2, 3, 2]), 17)
        self.assertEqual(parameter_count([2, 3, 2], recurrent_hidden=True), 26)

    def test_sparse_categorical_cross_entropy(self):
        probabilities = np.array([[0.8, 0.2], [0.1, 0.9]])
        self.assertAlmostEqual(multiclass_cross_entropy(probabilities, [0, 1]),
                               -np.log(0.8 * 0.9) / 2)

    def test_gradient_check_includes_l2_and_preserves_parameters(self):
        rng = np.random.default_rng(12)
        model = MLP([2, 3, 2], "tanh", rng)
        X = rng.normal(size=(4, 2))
        Y = np.eye(2)[[0, 1, 1, 0]]
        before = [parameter.copy() for parameter in model.W + model.b]

        analytical, numerical = gradient_check(model, X, Y, l2=0.1)

        np.testing.assert_allclose(analytical, numerical, atol=1e-7, rtol=1e-5)
        for actual, expected in zip(model.W + model.b, before):
            np.testing.assert_array_equal(actual, expected)

    def test_softmax_rejects_non_matrix_input(self):
        with self.assertRaises(ValueError):
            softmax(np.array([1.0, 2.0]))


if __name__ == "__main__":
    unittest.main()
