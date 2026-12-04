import mlx.core as mx
import mlx.optimizers as optim
from mlx import nn


class ConvBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 2,
        padding: int = 1,
    ):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        # groups == channels, matching the original (per-channel / instance-style norm)
        self.norm = nn.GroupNorm(out_channels, out_channels, pytorch_compatible=True)

    def __call__(self, x: mx.array) -> mx.array:
        # x: (B, H, W, C)
        x = self.conv(x)
        x = self.norm(x)
        return nn.silu(x)


class Encoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        hid_channels: int = 64,
        num_spatial_layers: int = 4,
    ):
        super().__init__()
        self.blocks = [
            ConvBlock(in_channels if i == 0 else hid_channels, hid_channels)
            for i in range(num_spatial_layers)
        ]

    def __call__(self, x: mx.array) -> mx.array:
        # Input: (B, H, W, C)  ->  Output: (B, FlattenedDim)
        for block in self.blocks:
            x = block(x)
        return x.reshape(x.shape[0], -1)


class Decoder(nn.Module):
    def __init__(
        self,
        out_channels: int = 3,
        hid_channels: int = 64,
        num_spatial_layers: int = 4,
        latent_size: int = 4,  # spatial size of the encoder's final feature map
    ):
        super().__init__()
        self.hid_channels = hid_channels
        self.latent_size = latent_size

        # Each layer exactly doubles H and W: (H-1)*2 - 2*1 + 3 + 1 = 2H
        self.blocks = [
            nn.ConvTranspose2d(
                hid_channels, hid_channels, kernel_size=3, stride=2, padding=1, output_padding=1
            )
            for _ in range(num_spatial_layers)
        ]
        self.readout = nn.Conv2d(hid_channels, out_channels, kernel_size=1, stride=1, padding=0)

    def __call__(self, x: mx.array) -> mx.array:
        # Input: (B, FlattenedDim)  ->  Output: (B, H, W, OutC)
        # NHWC flatten order, consistent with Encoder above
        x = x.reshape(x.shape[0], self.latent_size, self.latent_size, self.hid_channels)
        for block in self.blocks:
            x = nn.silu(block(x))
        return self.readout(x)


class VariationalEncoder(nn.Module):
    def __init__(self, in_channels=3, hid_channels=64, num_spatial_layers=4,
                 latent_size=4, latent_dim=128):
        super().__init__()
        self.trunk = Encoder(in_channels, hid_channels, num_spatial_layers)
        flat_dim = hid_channels * latent_size * latent_size
        self.mean_head = nn.Linear(flat_dim, latent_dim)
        self.std_head = nn.Linear(flat_dim, latent_dim)

    def __call__(self, x):
        h = self.trunk(x)                          # (B, flat_dim)
        mean = self.mean_head(h)                   # (B, latent_dim)
        std = nn.softplus(self.std_head(h)) + 1e-4 # strictly positive
        return mean, std


class VAEDecoder(nn.Module):
    def __init__(self, out_channels=3, hid_channels=64, num_spatial_layers=4,
                 latent_size=4, latent_dim=128):
        super().__init__()
        self.proj = nn.Linear(latent_dim, hid_channels * latent_size * latent_size)
        self.decoder = Decoder(out_channels, hid_channels, num_spatial_layers, latent_size)

    def __call__(self, z):
        return self.decoder(self.proj(z))


def sample(mean, std):
    # Reparameterization trick: gradients flow through mean and std
    return mean + std * mx.random.normal(mean.shape)


def kl_divergence(mean, std):
    kl = 0.5 * (mx.square(mean) + mx.square(std) - 1.0 - 2.0 * mx.log(std))
    return kl.sum(axis=-1).mean()


class VAE(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, hid_channels=64,
                 num_spatial_layers=4, latent_size=4, latent_dim=128):
        super().__init__()
        self.encoder = VariationalEncoder(
            in_channels, hid_channels, num_spatial_layers, latent_size, latent_dim
        )
        self.decoder = VAEDecoder(
            out_channels, hid_channels, num_spatial_layers, latent_size, latent_dim
        )
 
    def __call__(self, x):
        mean, std = self.encoder(x)
        z = sample(mean, std)
        return self.decoder(z), mean, std

def loss_fn(model, x, beta):
    recon, mean, std = model(x)
    recon_loss = mx.square(recon - x).sum(axis=(1, 2, 3)).mean()
    kl = kl_divergence(mean, std)
    return recon_loss + beta * kl, recon_loss, kl   # flat tuple

def make_batch(batch_size, img_size, channels):
    coords = mx.linspace(0, 1, img_size)
    freq = mx.random.uniform(1, 4, (batch_size, 1, 1, channels))
    phase = mx.random.uniform(0, 6.28, (batch_size, 1, 1, channels))
    xx = coords.reshape(1, 1, img_size, 1)
    yy = coords.reshape(1, img_size, 1, 1)
    return mx.sin(6.28 * freq * (xx + yy) + phase)


class DreamerV3Encoder(nn.Module):
    """Your conv ``Encoder`` trunk + a Gaussian posterior head q(z | features, context).

    Interface used by main.py / FlowRSSM:
      * ``features(image=...)``: (..., H, W, 3) uint8 -> (..., embed_dim), deterministic
      * ``embed_dim``
      * ``posterior(features, context=...)``: -> (mean, std), each (..., latent_dim)
    """

    def __init__(
        self,
        image_shape: tuple[int, int, int] = (64, 64, 3),
        cnn_depth: int = 32,
        latent_dim: int = 32,
        context_dim: int = 256,
        min_std: float = 0.1,
        max_std: float = 1.0,
        std_activation: str = "softplus",
        hidden_dim: int = 256,
        num_spatial_layers: int = 4,
    ):
        super().__init__()
        H, W, C = image_shape
        factor = 2 ** num_spatial_layers
        if H % factor or W % factor:
            raise ValueError(f"image size must be divisible by {factor}.")
        if std_activation not in ("softplus", "sigmoid"):
            raise ValueError(f"unknown std_activation: {std_activation}")

        self.min_std, self.max_std, self.std_activation = min_std, max_std, std_activation
        self.trunk = Encoder(C, cnn_depth, num_spatial_layers)
        self.embed_dim = (H // factor) * (W // factor) * cnn_depth

        self.fc1 = nn.Linear(self.embed_dim + context_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 2 * latent_dim)

    def features(self, image: mx.array) -> mx.array:
        """(..., H, W, 3) uint8 (or floats in [0, 255]) -> (..., embed_dim)."""
        lead = image.shape[:-3]
        x = image.reshape(-1, *image.shape[-3:]).astype(mx.float32) / 255.0 - 0.5
        return self.trunk(x).reshape(*lead, -1)

    def posterior(self, features: mx.array, context: mx.array) -> tuple[mx.array, mx.array]:
        x = nn.silu(self.fc1(mx.concatenate([features, context], axis=-1)))
        mean, raw = mx.split(self.fc2(x), 2, axis=-1)
        if self.std_activation == "softplus":
            std = nn.softplus(raw) + self.min_std
        else:
            std = (self.max_std - self.min_std) * mx.sigmoid(raw) + self.min_std
        return mean, std


class ImageDecoder(nn.Module):
    """(N, F) RSSM features -> (N, H, W, out_channels) in [0, 1], via your ``Decoder``."""

    def __init__(
        self,
        latent_dim: int,
        out_channels: int = 3,
        depth: int = 32,
        image_size: int = 64,
        num_spatial_layers: int = 4,
    ):
        super().__init__()
        latent_size = image_size // (2 ** num_spatial_layers)
        self.proj = nn.Linear(latent_dim, depth * latent_size * latent_size)
        self.decoder = Decoder(out_channels, depth, num_spatial_layers, latent_size)

    def __call__(self, z: mx.array) -> mx.array:
        return mx.sigmoid(self.decoder(self.proj(z)))


def main():
    enc, dec = Encoder(), Decoder()
    img = mx.random.normal((2, 64, 64, 3))  # (B, H, W, C)
    z = enc(img)
    out = dec(z)
    mx.eval(z, out)
    assert z.shape == (2, 1024) 
    assert out.shape == (2, 64, 64, 3)

    mx.random.seed(0)
 
    # Config
    batch_size = 16
    img_size = 64          # 64 -> 4 after 4 stride-2 layers
    channels = 3
    latent_dim = 128
    num_steps = 2000
    beta_target = 1e-2
    warmup_steps = 50
 
    model = VAE(in_channels=channels, out_channels=channels, latent_dim=latent_dim)
    mx.eval(model.parameters())
 
    #optimizer = optim.Adam(learning_rate=1e-3)
    optimizer = optim.Adam(learning_rate=optim.cosine_decay(1e-3, num_steps))
    #lr = optim.cosine_decay(1e-4, num_steps)
    #optimizer = optim.Lion(learning_rate=lr)
    loss_and_grad = nn.value_and_grad(model, loss_fn)
 
    for step in range(1, num_steps + 1):
        # Placeholder data: replace with your real (B, H, W, C) frames
        #x = mx.random.normal((batch_size, img_size, img_size, channels))
        x = make_batch(batch_size, img_size, channels) 
 
        beta = beta_target * min(1.0, step / warmup_steps)  # KL warmup
        (loss, recon_loss, kl), grads = loss_and_grad(model, x, beta)
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state, loss)
 
        if step % 100 == 0 or step == 1:
            print(
                f"step {step:4d} | loss {loss.item():.4f} | "
                f"recon {recon_loss.item():.4f} | kl {kl.item():.4f} | beta {beta:.4f}"
            )
 
    # Encode a batch to get the (mean, std) the dynamics model will consume
    x = mx.random.normal((batch_size, img_size, img_size, channels))
    mean, std = model.encoder(x)
    z = sample(mean, std)
    recon = model.decoder(z)
    mx.eval(mean, std, z, recon)
    print("mean:", mean.shape, "std:", std.shape, "z:", z.shape, "recon:", recon.shape)
 
    # Save weights
    model.save_weights("vae.safetensors")
 
 
if __name__ == "__main__":
    main()