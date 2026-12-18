"""Abstract base class for bijections in MLX.

Note when implementing bijections, by convention we try to i) implement the "transform"
methods as the faster/more intuitive approach (compared to the inverse methods); and ii)
implement only the forward methods if an inverse is not available.
"""

import functools
import math
from abc import ABC, abstractmethod

import mlx.core as mx
import mlx.nn as nn
import numpy as np


def arraylike_to_array(arr, err_name: str = "input") -> mx.array:
    """Convert to an mx.array, casting non-floating dtypes to float32."""
    if not isinstance(arr, mx.array | np.ndarray | list | tuple | int | float | np.generic):
        raise TypeError(f"Expected {err_name} to be array-like; got {type(arr)}.")
    arr = mx.array(arr)
    if not mx.issubdtype(arr.dtype, mx.floating):
        arr = arr.astype(mx.float32)
    return arr


def _check_condition(bijection: "AbstractBijection", condition):
    if condition is not None:
        condition = arraylike_to_array(condition, err_name="condition")
    elif bijection.cond_shape is not None:
        raise ValueError("Expected condition to be provided.")

    if bijection.cond_shape is not None and tuple(condition.shape) != tuple(
        bijection.cond_shape
    ):
        raise ValueError(
            f"Expected condition.shape {tuple(bijection.cond_shape)}; got "
            f"{tuple(condition.shape)}"
        )
    return condition


def _check_x(bijection: "AbstractBijection", x):
    x = arraylike_to_array(x)
    if tuple(x.shape) != tuple(bijection.shape):
        raise ValueError(
            f"Expected input shape {tuple(bijection.shape)}; got {tuple(x.shape)}"
        )
    return x


def _check_and_cast(method):
    """Decorator that performs argument casting and checking."""

    @functools.wraps(method)
    def wrapper(bijection: "AbstractBijection", x, condition=None):
        return method(bijection, _check_x(bijection, x), _check_condition(bijection, condition))

    return wrapper


class AbstractBijection(nn.Module, ABC):
    """Bijection abstract class.

    Bijections have a ``shape`` and a ``cond_shape`` attribute. To allow easy
    composing of bijections, all bijections support passing of conditioning variables
    (even if ignored).

    Bijections are MLX modules, so trainable ``mx.array`` attributes are picked up by
    ``parameters()`` / ``nn.value_and_grad`` as usual. The methods of bijections act
    on a single input of exactly ``shape`` (no extra batch dimensions); use
    ``bijection._vectorize`` to apply a bijection over leading batch dimensions.

    Implementing a bijection:

    - Inherit from ``AbstractBijection``.
    - Define the attributes ``shape`` and ``cond_shape``. A ``cond_shape`` of
      ``None`` is used to represent unconditional bijections.
    - Implement the abstract methods, ``transform_and_log_det``, and
      ``inverse_and_log_det``. These should act on inputs compatible with the shapes
      ``shape`` for ``x``, and ``cond_shape`` for ``condition``.
    """

    # Annotations only: subclasses set these as class or instance attributes.
    shape: tuple[int, ...]
    cond_shape: tuple[int, ...] | None

    def __new__(cls, *args, **kwargs):
        # ABC's abstract-method check is skipped for dict subclasses (nn.Module is
        # one), so enforce it here.
        if cls.__abstractmethods__:
            missing = ", ".join(sorted(cls.__abstractmethods__))
            raise TypeError(
                f"Can't instantiate abstract class {cls.__name__} with abstract "
                f"methods: {missing}"
            )
        return super().__new__(cls)

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        # We wrap the class methods with argument checking
        for meth in ("transform_and_log_det", "inverse_and_log_det"):
            fn = cls.__dict__.get(meth)
            if fn is not None and not getattr(fn, "__isabstractmethod__", False):
                setattr(cls, meth, _check_and_cast(fn))

    def transform(self, x, condition=None) -> mx.array:
        """Apply the forward transformation.

        Args:
            x: Input with shape matching ``bijection.shape``.
            condition: Condition, with shape matching ``bijection.cond_shape``, required
                for conditional bijections and ignored for unconditional bijections.
                Defaults to None.
        """
        return self.transform_and_log_det(x, condition)[0]

    def inverse(self, y, condition=None) -> mx.array:
        """Compute the inverse transformation.

        Args:
            y: Input array with shape matching bijection.shape
            condition: Condition array with shape matching bijection.cond_shape.
                Required for conditional bijections. Defaults to None.
        """
        return self.inverse_and_log_det(y, condition)[0]

    @abstractmethod
    def transform_and_log_det(self, x, condition=None) -> tuple[mx.array, mx.array]:
        """Apply transformation and compute the log absolute Jacobian determinant.

        Args:
            x: Input with shape matching the bijections shape
            condition: Defaults to None.
        """

    @abstractmethod
    def inverse_and_log_det(self, y, condition=None) -> tuple[mx.array, mx.array]:
        """Inverse transformation and corresponding log absolute jacobian determinant.

        Args:
            y: Input array with shape matching bijection.shape.
            condition: Condition array with shape matching bijection.cond_shape.
                Required for conditional bijections. Defaults to None.
        """

    @property
    def _vectorize(self):
        return _VectorizedBijection(self)


class _VectorizedBijection:
    """Wrap a bijection to support (broadcasting) leading batch dimensions.

    Leading dimensions of ``x`` and ``condition`` are broadcast against each other,
    flattened into one axis and mapped over with ``mx.vmap``. The returned log
    determinant has the broadcast batch shape.

    Args:
        bijection: Bijection to be wrapped.
    """

    def __init__(self, bijection: AbstractBijection):
        self.bijection = bijection

    def transform(self, x, condition=None):
        return self.transform_and_log_det(x, condition)[0]

    def inverse(self, y, condition=None):
        return self.inverse_and_log_det(y, condition)[0]

    def transform_and_log_det(self, x, condition=None):
        return self._vectorize(self.bijection.transform_and_log_det, x, condition)

    def inverse_and_log_det(self, y, condition=None):
        return self._vectorize(self.bijection.inverse_and_log_det, y, condition)

    def _vectorize(self, func, x, condition):
        b = self.bijection
        shape = tuple(b.shape)
        x = arraylike_to_array(x)
        n_core = len(shape)
        batch = tuple(x.shape[: x.ndim - n_core])
        if tuple(x.shape[x.ndim - n_core :]) != shape:
            raise ValueError(
                f"Expected input shape (..., {', '.join(map(str, shape))}); "
                f"got {tuple(x.shape)}"
            )

        cond = None
        if b.cond_shape is not None:
            if condition is None:
                raise ValueError("Expected condition to be provided.")
            cond_shape = tuple(b.cond_shape)
            cond = arraylike_to_array(condition, err_name="condition")
            c_core = len(cond_shape)
            if tuple(cond.shape[cond.ndim - c_core :]) != cond_shape:
                raise ValueError(
                    f"Expected condition shape (..., "
                    f"{', '.join(map(str, cond_shape))}); got {tuple(cond.shape)}"
                )
            batch = tuple(
                np.broadcast_shapes(batch, tuple(cond.shape[: cond.ndim - c_core]))
            )

        n = math.prod(batch)
        x = mx.broadcast_to(x, batch + shape).reshape((n, *shape))
        if cond is None:
            y, log_det = mx.vmap(lambda xi: func(xi))(x)
        else:
            cond = mx.broadcast_to(cond, batch + cond_shape).reshape((n, *cond_shape))
            y, log_det = mx.vmap(func)(x, cond)
        return y.reshape(batch + shape), log_det.reshape(batch)


if __name__ == "__main__":

    class Affine(AbstractBijection):
        """Unconditional elementwise affine bijection."""

        def __init__(self, loc: mx.array, scale: mx.array):
            super().__init__()
            self.loc, self.scale = loc, scale
            self.shape = tuple(loc.shape)
            self.cond_shape = None

        def transform_and_log_det(self, x, condition=None):
            return x * self.scale + self.loc, mx.log(mx.abs(self.scale)).sum()

        def inverse_and_log_det(self, y, condition=None):
            return (y - self.loc) / self.scale, -mx.log(mx.abs(self.scale)).sum()

    class CondShift(AbstractBijection):
        """y = x + sum(condition); condition has shape (2,)."""

        shape = (3,)
        cond_shape = (2,)

        def transform_and_log_det(self, x, condition=None):
            return x + condition.sum(), mx.array(0.0)

        def inverse_and_log_det(self, y, condition=None):
            return y - condition.sum(), mx.array(0.0)

    # --- basic behaviour ---------------------------------------------------------
    b = Affine(mx.array([1.0, 2.0, 3.0]), mx.array([2.0, 0.5, 1.0]))
    x = mx.array([0.1, 0.2, 0.3])
    y, ld = b.transform_and_log_det(x)
    x_rec, ld_inv = b.inverse_and_log_det(y)
    print("round trip     :", mx.abs(x - x_rec).max().item(), (ld + ld_inv).item())
    print("list input ok  :", b.transform([0.1, 0.2, 0.3]).shape)
    print("trainable keys :", list(nn.utils.tree_flatten(b.parameters()))[0][0],
          "|", [k for k, _ in nn.utils.tree_flatten(b.parameters())])

    # --- checks ------------------------------------------------------------------
    for label, thunk in [
        ("bad shape", lambda: b.transform(mx.ones(4))),
        ("missing cond", lambda: CondShift().transform(mx.ones(3))),
        ("bad cond shape", lambda: CondShift().transform(mx.ones(3), mx.ones(5))),
        ("abstract", lambda: AbstractBijection()),
    ]:
        try:
            thunk()
            print(f"{label:15}: NO ERROR (bad)")
        except (ValueError, TypeError) as e:
            print(f"{label:15}: {type(e).__name__}")

    # --- vectorisation -----------------------------------------------------------
    xb = mx.random.normal((5, 7, 3))
    yb, ldb = b._vectorize.transform_and_log_det(xb)
    print("vectorised     :", yb.shape, ldb.shape, mx.abs(yb[2, 4] - b.transform(xb[2, 4])).max().item())

    cs = CondShift()
    cond = mx.random.normal((7, 2))  # broadcasts against (5, 7, 3)
    yc, ldc = cs._vectorize.transform_and_log_det(xb, cond)
    expected = xb[1, 3] + cond[3].sum()
    print("vectorised cond:", yc.shape, ldc.shape, mx.abs(yc[1, 3] - expected).max().item())
    print("no batch dims  :", b._vectorize.transform(x).shape)
