import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from backend.experiments.local_sdf_independent.project_boundaries import (
    run_boundary_projection,
)


@pytest.mark.parametrize('smoothness', [0., 10.])
def test_projection_enforces_actual_interpolant_boundary_conditions(smoothness):
    t = np.arange(33) * .25
    path = np.column_stack((t + .03*np.sin(2*t), 1.5*np.sin(np.pi*t/8)**2))
    original = path.copy()
    goal = np.array([8., 0.])
    projected = run_boundary_projection(path, goal, 1., .25, smoothness=smoothness)
    curve = CubicSpline(t, projected, axis=0)
    np.testing.assert_allclose(curve(0), [0., 0.], atol=1e-9, rtol=0)
    np.testing.assert_allclose(curve(8), goal, atol=1e-9, rtol=0)
    np.testing.assert_allclose(curve(0, 1), [1., 0.], atol=1e-9, rtol=0)
    assert abs(curve(0, 2)[1]) < 1e-9
    np.testing.assert_array_equal(path, original)


def test_boundary_only_projection_is_identity_on_admissible_path():
    t = np.arange(33)*.25
    path = np.column_stack((t, np.zeros_like(t)))
    projected = run_boundary_projection(path, path[-1], 1., .25)
    np.testing.assert_allclose(projected, path, atol=1e-12, rtol=0)
    np.testing.assert_allclose(run_boundary_projection(projected, path[-1], 1., .25),
                               projected, atol=1e-12, rtol=0)


def test_smoothing_reduces_third_differences_without_changing_boundaries():
    t = np.arange(33)*.25
    path = np.column_stack((t, np.sin(np.pi*t/8)**2 + .04*np.sin(9*t)))
    plain = run_boundary_projection(path, [8., 0.], 1., .25)
    smooth = run_boundary_projection(path, [8., 0.], 1., .25, smoothness=10.)
    assert np.linalg.norm(np.diff(smooth, n=3, axis=0)) < np.linalg.norm(np.diff(plain, n=3, axis=0))


@pytest.mark.parametrize('speed,dt,smoothness', [(0., .25, 0.), (1., 0., 0.), (1., .25, -1.),
                                                (1., .25, np.nan)])
def test_invalid_projection_parameters_are_rejected(speed, dt, smoothness):
    with pytest.raises(ValueError, match='Invalid boundary projection'):
        run_boundary_projection(np.zeros((33, 2)), [8., 0.], speed, dt, smoothness=smoothness)


def test_nonfinite_path_is_rejected():
    path = np.zeros((33, 2))
    path[3, 1] = np.nan
    with pytest.raises(ValueError, match='Invalid boundary projection'):
        run_boundary_projection(path, [8., 0.], 1., .25)
