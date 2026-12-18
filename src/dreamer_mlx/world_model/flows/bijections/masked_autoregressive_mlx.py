"""Masked autoregressive network and bijection in MLX.

Port of the flowjax ``MaskedAutoregressive``
(https://arxiv.org/abs/1705.07057, https://arxiv.org/abs/1502.03509).
"""

import math
from collections.abc import Callable

import mlx.core as mx
import mlx.nn as nn
import numpy as np


# --------------------------------------------------------------------------------
# Masked MLP
# --------------------------------------------------------------------------------
def rank_based_mask(in_ranks, out_ranks, eq: bool = True) -> np.ndarray:
    """Boolean mask of shape (out, in). Edge kept if out_rank >= in_rank (eq) or >."""
    in_ranks, out_ranks = np.asarray(in_ranks), np.asarray(out_ranks)
    if eq:
        return out_ranks[:, None] >= in_ranks[None, :]
    return out_ranks[:, None] > in_ranks[None, :]


class MaskedLinear(nn.Module):
    """Linear layer whose weight matrix is multiplied by a fixed boolean mask."""

    def __init__(self, in_features: int, out_features: int, mask, key=None):
        super().__init__()
        scale = 1 / math.sqrt(in_features)  # same init as equinox.nn.Linear
        kw, kb = mx.random.split(key) if key is not None else (None, None)
        self.weight = mx.random.uniform(
            -scale, scale, (out_features, in_features), key=kw
        )
        self.bias = mx.random.uniform(-scale, scale, (out_features,), key=kb)
        # Leading underscore -> not a trainable parameter
        self._mask = mx.array(mask)

    def __call__(self, x: mx.array) -> mx.array:
        weight = mx.where(self._mask, self.weight, 0.0)
        return x @ weight.T + self.bias


class MaskedAutoregressiveMLP(nn.Module):
    """MLP with autoregressive masks (a la MADE). ``depth`` = number of hidden layers."""

    def __init__(
        self,
        in_ranks,
        hidden_ranks,
        out_ranks,
        *,
        depth: int,
        activation: Callable = nn.relu,
        key=None,
    ):
        super().__init__()
        ranks = [np.asarray(in_ranks), *[np.asarray(hidden_ranks)] * depth]
        ranks.append(np.asarray(out_ranks))
        keys = mx.random.split(key, depth + 1) if key is not None else [None] * (depth + 1)

        self.layers = [
            MaskedLinear(
                len(ranks[i]),
                len(ranks[i + 1]),
                rank_based_mask(ranks[i], ranks[i + 1], eq=i != depth),
                key=keys[i],
            )
            for i in range(depth + 1)
        ]
        self.activation = activation

    def __call__(self, x: mx.array) -> mx.array:
        for layer in self.layers[:-1]:
            x = self.activation(layer(x))
        return self.layers[-1](x)


# --------------------------------------------------------------------------------
# Transformers: elementwise bijections whose parameters come from the network.
# ``params`` has shape (..., dim, num_params); x has shape (..., dim).
# Both methods return (output, elementwise_log_det).
# --------------------------------------------------------------------------------
class Affine:
    """y = x * exp(log_scale) + loc."""

    num_params = 2

    def forward(self, x, params):
        loc, log_scale = params[..., 0], params[..., 1]
        return x * mx.exp(log_scale) + loc, log_scale

    def inverse(self, y, params):
        loc, log_scale = params[..., 0], params[..., 1]
        return (y - loc) * mx.exp(-log_scale), -log_scale


def _clip_preserving_boundary_grad(x, lower, upper):
    return mx.where(x < lower, lower, mx.where(x > upper, upper, x))


def _take(arr, k):
    """arr[..., k] with k of shape arr.shape[:-1]."""
    return mx.take_along_axis(arr, k[..., None], axis=-1)[..., 0]


def _rqs_derivative(dk, dk1, sk, xi, in_bounds):
    num = sk**2 * (dk1 * xi**2 + 2 * sk * xi * (1 - xi) + dk * (1 - xi) ** 2)
    den = (sk + (dk1 + dk - 2 * sk) * xi * (1 - xi)) ** 2
    return mx.where(in_bounds, num / den, 1.0)


class RationalQuadraticSpline:
    """Rational quadratic spline (https://arxiv.org/abs/1906.04032) transformer.

    Each parameter vector holds ``3 * knots + 4`` values:
    ``knots + 1`` x-widths, ``knots + 1`` y-widths and ``knots + 2`` derivatives.
    """

    def __init__(self, *, knots: int, interval, min_derivative=1e-3, min_width=1e-3):
        if not isinstance(interval, tuple):
            interval = (-interval, interval)
        if min_width * (knots + 1) >= 1:
            raise ValueError("min_width * (knots + 1) must be < 1.")
        self.knots = knots
        self.lower, self.upper = float(interval[0]), float(interval[1])
        self.min_derivative = min_derivative
        self.min_width = min_width
        self.num_params = 3 * knots + 4

    def _positions(self, raw):
        n = raw.shape[-1]
        widths = mx.softmax(raw, axis=-1)
        widths = self.min_width + (1 - self.min_width * n) * widths
        pos = self.lower + mx.cumsum(widths * (self.upper - self.lower), axis=-1)
        lead = mx.full(pos.shape[:-1] + (1,), self.lower)
        last = mx.full(pos.shape[:-1] + (1,), self.upper)
        return mx.concatenate([lead, pos[..., :-1], last], axis=-1)

    def _unpack(self, params):
        nb = self.knots + 1
        x_pos = self._positions(params[..., :nb])
        y_pos = self._positions(params[..., nb : 2 * nb])
        derivs = nn.softplus(params[..., 2 * nb :]) + self.min_derivative
        return x_pos, y_pos, derivs

    def _in_bounds(self, v):
        return mx.logical_and(v >= self.lower, v <= self.upper)

    def _bin(self, pos, v_clipped):
        k = mx.sum(v_clipped[..., None] > pos, axis=-1).astype(mx.int32) - 1
        return mx.stop_gradient(mx.clip(k, 0, pos.shape[-1] - 2))

    def forward(self, x, params):
        x_pos, y_pos, derivs = self._unpack(params)
        in_bounds = self._in_bounds(x)
        xc = _clip_preserving_boundary_grad(x, self.lower, self.upper)
        k = self._bin(x_pos, xc)
        k1 = k + 1
        xk, xk1 = _take(x_pos, k), _take(x_pos, k1)
        yk, yk1 = _take(y_pos, k), _take(y_pos, k1)
        dk, dk1 = _take(derivs, k), _take(derivs, k1)

        xi = (xc - xk) / (xk1 - xk)
        sk = (yk1 - yk) / (xk1 - xk)
        num = (yk1 - yk) * (sk * xi**2 + dk * xi * (1 - xi))
        den = sk + (dk1 + dk - 2 * sk) * xi * (1 - xi)
        y = yk + num / den
        y = _clip_preserving_boundary_grad(y, self.lower, self.upper)
        y = mx.where(in_bounds, y, x)
        deriv = _rqs_derivative(dk, dk1, sk, xi, in_bounds)
        return y, mx.log(deriv)

    def inverse(self, y, params):
        x_pos, y_pos, derivs = self._unpack(params)
        in_bounds = self._in_bounds(y)
        yc = _clip_preserving_boundary_grad(y, self.lower, self.upper)
        k = self._bin(y_pos, yc)
        k1 = k + 1
        xk, xk1 = _take(x_pos, k), _take(x_pos, k1)
        yk, yk1 = _take(y_pos, k), _take(y_pos, k1)
        dk, dk1 = _take(derivs, k), _take(derivs, k1)

        sk = (yk1 - yk) / (xk1 - xk)
        y_delta_s_term = (yc - yk) * (dk1 + dk - 2 * sk)
        a = (yk1 - yk) * (sk - dk) + y_delta_s_term
        b = (yk1 - yk) * dk - y_delta_s_term
        c = -sk * (yc - yk)
        xi = (2 * c) / (-b - mx.sqrt(b**2 - 4 * a * c))
        x = xi * (xk1 - xk) + xk
        x = _clip_preserving_boundary_grad(x, self.lower, self.upper)
        x = mx.where(in_bounds, x, y)
        deriv = _rqs_derivative(dk, dk1, sk, xi, in_bounds)
        return x, -mx.log(deriv)


# --------------------------------------------------------------------------------
# Masked autoregressive bijection
# --------------------------------------------------------------------------------
class MaskedAutoregressive(nn.Module):
    """Masked autoregressive bijection.

    The transformer's parameters are the output of a neural network whose weights
    are masked to give an autoregressive structure. Supports arbitrary leading
    batch dimensions: ``x`` has shape (..., dim), ``condition`` (..., cond_dim).

    Args:
        transformer: Elementwise transformer (see ``Affine``,
            ``RationalQuadraticSpline``) exposing ``num_params``, ``forward`` and
            ``inverse``.
        dim: Dimension.
        cond_dim: Dimension of any conditioning variables. Defaults to None.
        nn_width: Neural network width.
        nn_depth: Number of hidden layers.
        nn_activation: Neural network activation. Defaults to ``nn.relu``.
        key: Optional ``mx.random.key`` for reproducible initialisation.
    """

    def __init__(
        self,
        *,
        transformer,
        dim: int,
        cond_dim: int | None = None,
        nn_width: int,
        nn_depth: int,
        nn_activation: Callable = nn.relu,
        key=None,
    ):
        super().__init__()
        self.transformer = transformer
        self.dim = dim
        self.cond_dim = cond_dim
        num_params = transformer.num_params

        if cond_dim is None:
            in_ranks = np.arange(dim)
            # If dim=1, hidden ranks all zero -> all weights masked in final layer
            hidden_ranks = np.arange(nn_width) % max(dim - 1, 1)
        else:
            # conditioning variables get rank -1 (no masking of edges to output)
            in_ranks = np.concatenate([np.arange(dim), -np.ones(cond_dim, int)])
            # If dim=1, hidden ranks all -1 -> outputs only depend on condition
            hidden_ranks = (np.arange(nn_width) % dim) - 1
        out_ranks = np.repeat(np.arange(dim), num_params)

        self.mlp = MaskedAutoregressiveMLP(
            in_ranks,
            hidden_ranks,
            out_ranks,
            depth=nn_depth,
            activation=nn_activation,
            key=key,
        )

    def _transformer_params(self, x, condition):
        nn_input = x if condition is None else mx.concatenate([x, condition], axis=-1)
        params = self.mlp(nn_input)
        return params.reshape(*x.shape[:-1], self.dim, -1)

    def transform_and_log_det(self, x: mx.array, condition=None):
        params = self._transformer_params(x, condition)
        y, log_dets = self.transformer.forward(x, params)
        return y, log_dets.sum(axis=-1)

    def inverse_and_log_det(self, y: mx.array, condition=None):
        # One pass per dimension: dimension i only depends on dimensions < i, which
        # have been solved by the time we reach it.
        x = y
        for rank in range(self.dim):
            params = self._transformer_params(x, condition)
            x_new, _ = self.transformer.inverse(x, params)
            onehot = mx.arange(self.dim) == rank
            x = mx.where(onehot, x_new, x)
        log_det = self.transform_and_log_det(x, condition)[1]
        return x, -log_det

    def __call__(self, x, condition=None):
        return self.transform_and_log_det(x, condition)[0]


if __name__ == "__main__":
    dim, cond_dim = 4, 2
    for name, tf in [
        ("affine", Affine()),
        ("rqs", RationalQuadraticSpline(knots=6, interval=4.0)),
    ]:
        mx.random.seed(0)
        flow = MaskedAutoregressive(
            transformer=tf,
            dim=dim,
            cond_dim=cond_dim,
            nn_width=32,
            nn_depth=2,
            key=mx.random.key(1),
        )
        x = mx.random.normal((5, dim))
        cond = mx.random.normal((5, cond_dim))

        y, ld = flow.transform_and_log_det(x, cond)
        x_rec, ld_inv = flow.inverse_and_log_det(y, cond)
        print(f"[{name}] round-trip error  :", mx.abs(x - x_rec).max().item())
        print(f"[{name}] log-det consistent:", mx.abs(ld + ld_inv).max().item())

        # Jacobian structure for a single sample: must be lower triangular, with
        # log|det J| equal to the returned log-det.
        x0, c0 = x[0], cond[0]
        f = lambda v: flow(v, c0)
        jac_cols = mx.vmap(lambda t: mx.jvp(f, [x0], [t])[1][0])(mx.eye(dim))
        # jac_cols[j, i] = dy_i / dx_j  -> nonzero only for j <= i
        print(f"[{name}] upper-triangle max :", mx.abs(mx.tril(jac_cols, -1)).max().item())
        ld_diag = mx.log(mx.abs(mx.diagonal(jac_cols))).sum()
        print(f"[{name}] log-det vs jacobian:", mx.abs(ld[0] - ld_diag).item())
