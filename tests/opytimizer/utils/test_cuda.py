import numpy as np
import pytest

from opytimizer.utils import cuda


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("n_agents, size", [(1, 1), (5, 3), (256, 256), (1000, 700)])
def test_update_best(n_agents, size, dtype):
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("no CUDA device")
    except Exception:
        pytest.skip("no CUDA device")

    rng = np.random.default_rng(0)
    X = cp.asarray(rng.random((n_agents, size, 1)), dtype=dtype)
    position = cp.full((size, 1), -1, dtype=dtype)
    # Few distinct values, so there are ties, and the lowest index is the best one
    F = rng.integers(0, 20, n_agents).astype(dtype)

    def run(F, fit):
        best = cuda.update_best(
            cp, X, cp.asarray(F), position, cp.asarray(fit, dtype=dtype)
        )
        return best[0], float(best[1])

    for incumbent in (np.inf, F.min() + 1):
        new_position, fit = run(F, incumbent)
        assert fit == F.min()
        assert (new_position == X[int(F.argmin())]).all()

    # Neither a tie nor NaN replaces the best solution so far
    for values, incumbent in ((F, F.min()), (np.full_like(F, np.nan), np.inf)):
        new_position, fit = run(values, incumbent)
        assert fit == incumbent
        assert (new_position == position).all()

    F[0] = np.nan
    if n_agents > 1:
        new_position, fit = run(F, np.inf)
        assert fit == np.nanmin(F)
        assert (new_position == X[int(np.nanargmin(F))]).all()
