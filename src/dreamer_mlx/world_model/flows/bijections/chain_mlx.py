"""Chain bijection which allows sequential application of arbitrary bijections (MLX)."""

from collections.abc import Sequence

import mlx.core as mx

from bijection_mlx import AbstractBijection


def check_shapes_match(shapes: Sequence[tuple[int, ...]]) -> None:
    """Raise a ValueError if the shapes are not all identical."""
    shapes = [tuple(s) for s in shapes]
    if any(s != shapes[0] for s in shapes):
        raise ValueError(f"Expected shapes to match; got {shapes}.")


def merge_cond_shapes(shapes: Sequence[tuple[int, ...] | None]):
    """Merge condition shapes. Ignores None; all non-None shapes must match."""
    non_none = [tuple(s) for s in shapes if s is not None]
    if not non_none:
        return None
    check_shapes_match(non_none)
    return non_none[0]


class Chain(AbstractBijection):
    """Compose arbitrary bijections to form another bijection.

    Args:
        bijections: Sequence of bijections. The bijection shapes must match, and any
            non-None condition shapes must match.
    """

    def __init__(self, bijections: Sequence[AbstractBijection]):
        super().__init__()
        bijections = list(bijections)
        if len(bijections) == 0:
            raise ValueError("Chain requires at least one bijection.")
        check_shapes_match([b.shape for b in bijections])
        self.shape = tuple(bijections[0].shape)
        self.cond_shape = merge_cond_shapes([b.cond_shape for b in bijections])
        # A list (not a tuple) so that MLX registers the children as sub-modules,
        # making their parameters visible to ``parameters()`` and optimisers.
        self.bijections = bijections

    def transform_and_log_det(
        self, x: mx.array, condition: mx.array | None = None
    ) -> tuple[mx.array, mx.array]:
        log_abs_det_jac = mx.array(0.0)
        for bijection in self.bijections:
            x, log_abs_det_jac_i = bijection.transform_and_log_det(x, condition)
            log_abs_det_jac = log_abs_det_jac + log_abs_det_jac_i.sum()
        return x, log_abs_det_jac

    def inverse_and_log_det(
        self, y: mx.array, condition: mx.array | None = None
    ) -> tuple[mx.array, mx.array]:
        log_abs_det_jac = mx.array(0.0)
        for bijection in reversed(self.bijections):
            y, log_abs_det_jac_i = bijection.inverse_and_log_det(y, condition)
            log_abs_det_jac = log_abs_det_jac + log_abs_det_jac_i.sum()
        return y, log_abs_det_jac

    def __getitem__(self, i):
        # nn.Module is a dict and MLX internals index it with string keys.
        if isinstance(i, str):
            return super().__getitem__(i)
        if isinstance(i, int):
            return self.bijections[i]
        if isinstance(i, slice):
            return Chain(self.bijections[i])
        raise TypeError(f"Indexing with type {type(i)} is not supported.")

    def __iter__(self):
        yield from self.bijections

    def __len__(self):
        return len(self.bijections)

    def merge_chains(self) -> "Chain":
        """Returns an equivalent Chain object, in which nested chains are flattened."""
        bijections = self.bijections
        while any(isinstance(b, Chain) for b in bijections):
            bij = []
            for b in bijections:
                if isinstance(b, Chain):
                    bij.extend(b.bijections)
                else:
                    bij.append(b)
            bijections = bij
        return Chain(bijections)


if __name__ == "__main__":
    import mlx.nn as nn
    import mlx.optimizers as optim

    class Affine(AbstractBijection):
        def __init__(self, loc, scale):
            super().__init__()
            self.loc, self.scale = loc, scale
            self.shape, self.cond_shape = tuple(loc.shape), None

        def transform_and_log_det(self, x, condition=None):
            return x * self.scale + self.loc, mx.log(mx.abs(self.scale)).sum()

        def inverse_and_log_det(self, y, condition=None):
            return (y - self.loc) / self.scale, -mx.log(mx.abs(self.scale)).sum()

    class CondShift(AbstractBijection):
        shape, cond_shape = (3,), (2,)

        def transform_and_log_det(self, x, condition=None):
            return x + condition.sum(), mx.array(0.0)

        def inverse_and_log_det(self, y, condition=None):
            return y - condition.sum(), mx.array(0.0)

    mx.random.seed(0)
    a1 = Affine(mx.array([1.0, 2.0, 3.0]), mx.array([2.0, 0.5, 1.5]))
    a2 = Affine(mx.array([-1.0, 0.0, 1.0]), mx.array([0.3, 1.2, 2.0]))
    chain = Chain([a1, CondShift(), a2])

    x, cond = mx.random.normal((3,)), mx.random.normal((2,))
    y, ld = chain.transform_and_log_det(x, cond)
    x_rec, ld_inv = chain.inverse_and_log_det(y, cond)
    manual = a2.transform(CondShift().transform(a1.transform(x), cond))
    ld_manual = mx.log(mx.abs(a1.scale)).sum() + mx.log(mx.abs(a2.scale)).sum()
    print("order/forward  :", mx.abs(y - manual).max().item())
    print("round trip     :", mx.abs(x - x_rec).max().item(), (ld + ld_inv).item())
    print("log-det        :", abs(ld.item() - ld_manual.item()))
    print("merged cond    :", chain.cond_shape, "| shape:", chain.shape)

    # sequence protocol
    print("len/getitem    :", len(chain), chain[0] is a1, len(chain[1:]), len(list(chain)))

    # nested chains flatten
    nested = Chain([Chain([a1, a1]), Chain([Chain([a2]), a2])])
    flat = nested.merge_chains()
    print("merge_chains   :", len(nested), "->", len(flat), all(not isinstance(b, Chain) for b in flat))

    # validation
    for label, thunk in [
        ("shape mismatch", lambda: Chain([a1, Affine(mx.zeros(2), mx.ones(2))])),
        ("cond mismatch", lambda: Chain([CondShift(), type("C", (CondShift,), {"cond_shape": (5,)})()])),
        ("missing cond", lambda: chain.transform(x)),
        ("bad index", lambda: chain["a"] if False else chain[1.5]),
    ]:
        try:
            thunk()
            print(f"{label:15}: NO ERROR (bad)")
        except (ValueError, TypeError) as e:
            print(f"{label:15}: {type(e).__name__}")

    # children are trainable through the chain
    print("param keys     :", [k for k, _ in nn.utils.tree_flatten(chain.parameters())])

    def loss_fn(model, x, c):
        y, ld = model.transform_and_log_det(x, c)
        return (y**2).sum() - ld

    before = chain[0].loc
    loss_and_grad = nn.value_and_grad(chain, loss_fn)
    opt = optim.SGD(learning_rate=0.1)
    loss, grads = loss_and_grad(chain, x, cond)
    opt.update(chain, grads)
    mx.eval(chain.parameters(), opt.state)
    print("train step     : loss", round(loss.item(), 4),
          "| a1.loc changed:", bool(mx.any(chain[0].loc != before).item()))
