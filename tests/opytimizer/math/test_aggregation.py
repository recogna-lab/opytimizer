import numpy as np

from opytimizer.math.aggregation import ModifiedTchebycheff


def test_modified_tchebycheff():
    g = ModifiedTchebycheff()
    z = np.array([1.0, 2.0])
    weights = np.array([[0.5, 0.5], [0.2, 0.8]])
    fits = np.array([[2.0, 2.5], [1.5, 6.0]])

    np.testing.assert_allclose(g(fits, weights, np, z=z), [2.0, 5.0])
    np.testing.assert_allclose(g(fits[0], weights[1], np, z=z), 5.0)


def test_modified_tchebycheff_optimum_follows_the_weights():
    g = ModifiedTchebycheff()
    f1 = np.linspace(0, 1, 1001)
    front = np.stack([f1, 1 - f1], axis=1)

    for w in ([0.2, 0.8], [0.5, 0.5], [0.9, 0.1]):
        best = front[np.argmin(g(front, np.array(w), np, z=np.zeros(2)))]
        np.testing.assert_allclose(best, w, atol=1e-3)


def test_modified_tchebycheff_null_weight():
    value = ModifiedTchebycheff()(np.ones(2), np.array([0.0, 1.0]), np, z=np.zeros(2))

    assert np.isfinite(value) and value > 1e5
