"""Rational quadratic spline bijection in MLX (https://arxiv.org/abs/1906.04032).

Port of the flowjax ``RationalQuadraticSpline``. The transformation is applied
elementwise: every entry of the input is pushed through the same scalar spline.
"""

import math

import mlx.core as mx
import mlx.nn as nn


def _inv_softplus(x: float) -> float:
    return math.log(math.expm1(x))


def _clip_preserving_boundary_grad(x: mx.array, lower: float, upper: float) -> mx.array:
    """Clip whilst preserving the input gradient on the closed interval."""
    return mx.where(x < lower, lower, mx.where(x > upper, upper, x))


def _searchsorted(sorted_arr: mx.array, v: mx.array) -> mx.array:
    """Equivalent of jnp.searchsorted(side="left") for a 1D sorted array.

    MLX has no searchsorted, so count how many knots are strictly below v.
    """
    return mx.sum(v[..., None] > sorted_arr, axis=-1).astype(mx.int32)


def _rqs_derivative(dk, dk1, sk, xi, in_bounds) -> mx.array:
    """The derivative dy/dx of the forward transformation (eq. 5)."""
    num = sk**2 * (dk1 * xi**2 + 2 * sk * xi * (1 - xi) + dk * (1 - xi) ** 2)
    den = (sk + (dk1 + dk - 2 * sk) * xi * (1 - xi)) ** 2
    return mx.where(in_bounds, num / den, 1.0)


class RationalQuadraticSpline(nn.Module):
    """Scalar (elementwise) rational quadratic spline.

    Args:
        knots: Number of inner knots.
        interval: Interval to transform. A scalar uses [-interval, interval], a
            tuple uses [interval[0], interval[1]]. Outside the interval the
            transformation is the identity.
        min_derivative: Minimum derivative. Defaults to 1e-3.
        min_width: Minimum bin width, as a fraction of the interval length.
            Defaults to 1e-3.
    """

    def __init__(
        self,
        *,
        knots: int,
        interval: float | int | tuple[float, float],
        min_derivative: float = 1e-3,
        min_width: float = 1e-3,
    ):
        super().__init__()
        if not isinstance(interval, tuple):
            interval = (-interval, interval)
        n_bins = knots + 1
        if min_width * n_bins >= 1:
            raise ValueError("min_width * (knots + 1) must be < 1.")

        self.knots = knots
        self.lower = float(interval[0])
        self.upper = float(interval[1])
        self.min_derivative = min_derivative
        self.min_width = min_width

        # Unconstrained parameters (zeros -> evenly spaced bins, derivatives of 1)
        self.x_raw = mx.zeros(n_bins)
        self.y_raw = mx.zeros(n_bins)
        self.derivatives_raw = mx.full(
            (knots + 2,), _inv_softplus(1 - min_derivative)
        )

    # ---- constrained parameters -------------------------------------------------
    def _positions(self, raw: mx.array) -> mx.array:
        """Map unconstrained values to increasing knot positions incl. endpoints."""
        n_bins = raw.shape[0]
        widths = mx.softmax(raw, axis=-1)
        widths = self.min_width + (1 - self.min_width * n_bins) * widths
        widths = widths * (self.upper - self.lower)
        pos = self.lower + mx.cumsum(widths)
        pos = mx.concatenate([mx.array([self.lower]), pos[:-1], mx.array([self.upper])])
        return pos

    @property
    def x_pos(self) -> mx.array:
        return self._positions(self.x_raw)

    @property
    def y_pos(self) -> mx.array:
        return self._positions(self.y_raw)

    @property
    def derivatives(self) -> mx.array:
        return nn.softplus(self.derivatives_raw) + self.min_derivative

    # ---- bijection --------------------------------------------------------------
    def _in_bounds(self, v):
        return mx.logical_and(v >= self.lower, v <= self.upper)

    def transform_and_log_det(self, x: mx.array, axis=None):
        """Forward transform. Returns (y, log_det), log_det summed over ``axis``
        (all axes by default, matching the original scalar-sum behaviour)."""
        x_pos, y_pos, derivs = self.x_pos, self.y_pos, self.derivatives
        in_bounds = self._in_bounds(x)
        x_clipped = _clip_preserving_boundary_grad(x, self.lower, self.upper)

        k = _searchsorted(x_pos, x_clipped) - 1
        k = mx.stop_gradient(mx.clip(k, 0, x_pos.shape[0] - 2))

        xk, xk1 = mx.take(x_pos, k), mx.take(x_pos, k + 1)
        yk, yk1 = mx.take(y_pos, k), mx.take(y_pos, k + 1)
        dk, dk1 = mx.take(derivs, k), mx.take(derivs, k + 1)

        xi = (x_clipped - xk) / (xk1 - xk)
        sk = (yk1 - yk) / (xk1 - xk)
        num = (yk1 - yk) * (sk * xi**2 + dk * xi * (1 - xi))
        den = sk + (dk1 + dk - 2 * sk) * xi * (1 - xi)
        y = yk + num / den  # eq. 4

        # avoid numerical precision issues transforming from in -> out of bounds
        y = _clip_preserving_boundary_grad(y, self.lower, self.upper)
        y = mx.where(in_bounds, y, x)

        deriv = _rqs_derivative(dk, dk1, sk, xi, in_bounds)
        return y, mx.log(deriv).sum(axis=axis)

    def inverse_and_log_det(self, y: mx.array, axis=None):
        """Inverse transform. Returns (x, log_det of the inverse)."""
        x_pos, y_pos, derivs = self.x_pos, self.y_pos, self.derivatives
        in_bounds = self._in_bounds(y)
        y_clipped = _clip_preserving_boundary_grad(y, self.lower, self.upper)

        k = _searchsorted(y_pos, y_clipped) - 1
        k = mx.stop_gradient(mx.clip(k, 0, x_pos.shape[0] - 2))

        xk, xk1 = mx.take(x_pos, k), mx.take(x_pos, k + 1)
        yk, yk1 = mx.take(y_pos, k), mx.take(y_pos, k + 1)
        dk, dk1 = mx.take(derivs, k), mx.take(derivs, k + 1)

        sk = (yk1 - yk) / (xk1 - xk)
        y_delta_s_term = (y_clipped - yk) * (dk1 + dk - 2 * sk)
        a = (yk1 - yk) * (sk - dk) + y_delta_s_term
        b = (yk1 - yk) * dk - y_delta_s_term
        c = -sk * (y_clipped - yk)
        sqrt_term = mx.sqrt(b**2 - 4 * a * c)
        xi = (2 * c) / (-b - sqrt_term)
        x = xi * (xk1 - xk) + xk

        # avoid numerical precision issues transforming from in -> out of bounds
        x = _clip_preserving_boundary_grad(x, self.lower, self.upper)
        x = mx.where(in_bounds, x, y)

        deriv = _rqs_derivative(dk, dk1, sk, xi, in_bounds)
        return x, -mx.log(deriv).sum(axis=axis)

    def __call__(self, x: mx.array) -> mx.array:
        return self.transform_and_log_det(x)[0]


if __name__ == "__main__":
    mx.random.seed(0)
    spline = RationalQuadraticSpline(knots=8, interval=3.0)
    # Perturb the parameters so the spline is non-trivial
    spline.x_raw = mx.random.normal((9,))
    spline.y_raw = mx.random.normal((9,))
    spline.derivatives_raw = mx.random.normal((10,))

    x = mx.random.uniform(-4, 4, (1000,))  # includes out-of-bounds values
    y, ld = spline.transform_and_log_det(x)
    x_rec, ld_inv = spline.inverse_and_log_det(y)
    print("max round-trip error:", mx.abs(x - x_rec).max().item())
    print("log-det consistency :", abs(ld.item() + ld_inv.item()))

    # log-det vs autograd derivative
    grad_fn = mx.vmap(mx.grad(lambda v: spline(v)))
    ld_ad = mx.log(grad_fn(x)).sum()
    print("log-det vs autograd :", abs(ld.item() - ld_ad.item()))
