import mlx.core as mx
from mlx import nn


class ConditionalAffineCoupling(nn.Module):
    def __init__(self, latent_dim, context_dim, hidden_dim=128):
        super().__init__()
        self.half_dim = latent_dim // 2
        self.net = nn.Sequential(
            nn.Linear(self.half_dim + context_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, latent_dim)
        )

    def forward(self, z, context, reverse=False):
        z1, z2 = z[..., :self.half_dim], z[..., self.half_dim:]
        net_input = mx.concatenate([z1, context], axis=-1)
        out = self.net(net_input)
        s, t = out[..., :self.half_dim], out[..., self.half_dim:]
        s = mx.tanh(s)
        if not reverse:
            return mx.concatenate([z1, z2 * mx.exp(s) + t], axis=-1), mx.sum(s, axis=-1)
        else:
            return mx.concatenate([z1, (z2 - t) * mx.exp(-s)], axis=-1), mx.sum(-s, axis=-1)

class ConditionalNormalizingFlow(nn.Module):
    def __init__(self, latent_dim, context_dim, num_layers=4):
        super().__init__()
        self.layers = [ConditionalAffineCoupling(latent_dim, context_dim) for _ in range(num_layers)]
        self.latent_dim = latent_dim

    def log_prob(self, z, context):
        log_det_total = 0.0
        current_z = z
        for i, layer in enumerate(self.layers):
            if i % 2 == 1:
                current_z = mx.concatenate([current_z[..., current_z.shape[-1]//2:], current_z[..., :current_z.shape[-1]//2]], axis=-1)
            current_z, log_det = layer.forward(current_z, context, reverse=False)
            log_det_total += log_det
        base_log_prob = -0.5 * mx.sum(current_z**2 + mx.log(2 * mx.pi), axis=-1)
        return base_log_prob + log_det_total

    def sample(self, context):
        current_z = mx.random.normal(shape=context.shape[:-1] + (self.latent_dim,))
        for i, layer in enumerate(reversed(self.layers)):
            current_z, _ = layer.forward(current_z, context, reverse=True)
            if (len(self.layers) - 1 - i) % 2 == 1:
                current_z = mx.concatenate([current_z[..., current_z.shape[-1]//2:], current_z[..., :current_z.shape[-1]//2]], axis=-1)
        return current_z
