"""Plan2Explore-style world-model training from pixels on dm_control's acrobot (swingup), MLX.

Loop:
    1. prefill the replay buffer with bang-bang random episodes
    2. pretrain the world model on that data
    3. repeat: collect one episode with the *exploration* actor, then do a batch of
       gradient steps, each consisting of
         a. a world-model update (recon + KL + reward/continue heads)
         b. an exploration actor/critic update on imagined rollouts whose reward is the
            *intrinsic* reward  r_t = -log p_flow(z_{t+1} | h_{t+1}) / latent_dim,
            i.e. the surprise of the flow prior about the state the action leads to.

No ensemble: the conditional-flow prior supplies the density directly.

Rendering: macOS works out of the box. On headless Linux set MUJOCO_GL=egl or osmesa.

    python main.py
    python main.py --episodes 100 --train-steps 100
"""

import argparse
import os
import time

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx import nn

from dreamer_mlx.policies import ContinuousActor, ContinuousCritic
from dreamer_mlx.simulator.generate_data import (
    ACTION_REPEAT,
    IMAGE_SIZE,
    BangBangPolicy,
    collect_episode,
    make_buffer,
    make_env,
    prefill,
    render,
)
from dreamer_mlx.utils import TwoHotDist, symexp, symlog
from dreamer_mlx.world_model import FlowRSSM
from dreamer_mlx.world_model.codecs import DreamerV3Encoder, ImageDecoder


# --------------------------------------------------------------------------- #
# World model over pixels
# --------------------------------------------------------------------------- #
class ImageWorldModel(nn.Module):
    """FlowRSSM + conv encoder/decoder + reward and continue heads."""

    def __init__(
        self,
        action_dim: int,
        num_heads: int = 4,
        head_dim: int = 64,
        latent_dim: int = 32,
        cnn_depth: int = 32,
        num_bins: int = 255,
        image_size: int = IMAGE_SIZE,
        recon_weight: float = 100.0,
        kl_weight: float = 0.1,
        free_nats: float = 0.5,
        min_std: float = 0.1,
        max_std: float = 1.0,
        std_activation: str = "softplus",
        dyn_weight: float = 0.1,
    ):
    ):
        super().__init__()
        hidden_dim = num_heads * head_dim
        self.hidden_dim, self.latent_dim = hidden_dim, latent_dim
        feature_dim = hidden_dim + latent_dim
        self.recon_weight, self.kl_weight, self.free_nats = recon_weight, kl_weight, free_nats


        self.rssm = FlowRSSM(
            action_dim, num_heads=num_heads, head_dim=head_dim,
            latent_dim=latent_dim, flow_posterior=False,
        )
        self.encoder = DreamerV3Encoder(
            image_shape=(image_size, image_size, 3),
            cnn_depth=cnn_depth,
            latent_dim=latent_dim,
            context_dim=hidden_dim,
            min_std=min_std,
            max_std=max_std,
            std_activation=std_activation,
        )
        self.decoder = ImageDecoder(
            latent_dim=feature_dim, out_channels=3, depth=cnn_depth, image_size=image_size
        )
        self.reward_predictor = nn.Sequential(
            nn.Linear(feature_dim, 128), nn.ELU(), nn.Linear(128, num_bins)
        )
        self.continue_predictor = nn.Sequential(
            nn.Linear(feature_dim, 128), nn.ELU(), nn.Linear(128, 1)
        )

    def embed(self, image: mx.array) -> mx.array:
        return self.encoder.features(image=image)

    def loss(self, image, actions, rewards, continues):
        """Returns (total, recon, reward, continue, kl_raw, features, states, post_std).

        ``features`` (B, T, F) = [hidden, latent] and ``states`` = stacked mLSTM states
        (C, n, m) with leading (B, T). Together they are the imagination start points.
        """
        B, T = image.shape[:2]
        rewards = mx.squeeze(rewards, axis=-1)
        continues = mx.squeeze(continues, axis=-1)
        embeds = self.embed(image)

        latent = mx.zeros((B, self.latent_dim))
        state = None  # mLSTMCell.step initialises (C, n, m) itself
        
        features, states = [], []
        kl, dyn, post_std = 0.0, 0.0, 0.0
        for t in range(T):
            prev_act = actions[:, t - 1] if t > 0 else mx.zeros_like(actions[:, 0])
            hidden, state, latent, mean, std = self.rssm.observe_step_gaussian(
                latent, prev_act, state, embeds[:, t], self.encoder
            )
            kl = kl + mx.mean(self.rssm.gaussian_kl(mean, std, latent, hidden))
            # prior learns to predict the posterior sample; no free-nats clamp
            dyn = dyn - mx.mean(self.rssm.prior_flow.log_prob(mx.stop_gradient(latent), hidden))
            post_std = post_std + mx.mean(std)
            features.append(mx.concatenate([hidden, latent], axis=-1))
            states.append(state)
        dyn = dyn / T
        features = mx.stack(features, axis=1)  # (B, T, F)
        states = tuple(mx.stack([s[i] for s in states], axis=1) for i in range(3))
        kl_raw = kl / T
        post_std = post_std / T
        kl = mx.maximum(kl_raw, self.free_nats)

        flat = features.reshape(B * T, -1)
        pred = self.decoder(flat)
        target = image.reshape(B * T, *image.shape[2:]).astype(mx.float32) / 255.0
        recon_loss = mx.mean((pred - target) ** 2)

        reward_dist = TwoHotDist(self.reward_predictor(features))
        reward_loss = mx.mean((reward_dist.mean() - symlog(rewards)) ** 2)

        cont_logits = mx.squeeze(self.continue_predictor(features), axis=-1)
        cont_loss = mx.mean(nn.losses.binary_cross_entropy(cont_logits, continues))

        total = (self.recon_weight * recon_loss + reward_loss + cont_loss
            + self.kl_weight * kl + self.dyn_weight * dyn)
        return total, recon_loss, reward_loss, cont_loss, kl_raw, features, states, post_std, dyn


# --------------------------------------------------------------------------- #
# Acting
# --------------------------------------------------------------------------- #
class LearnedPolicy:
    def __init__(self, env, wm, actor, low, high):
        self.env, self.wm, self.actor = env, wm, actor
        self.low, self.high = low, high
        self.reset()

    def reset(self):
        self.state = None
        self.latent = mx.zeros((1, self.wm.latent_dim))
        self.prev_action = mx.zeros((1, self.low.shape[0]))

    def __call__(self) -> np.ndarray:
        frame = mx.array(np.ascontiguousarray(render(self.env)))[None]
        features = self.wm.embed(frame)
        hidden, self.state, self.latent, _, _ = self.wm.rssm.observe_step_gaussian(
            self.latent, self.prev_action, self.state, features, self.wm.encoder
        )
        feat = mx.concatenate([hidden, self.latent], axis=-1)
        action, _, _ = self.actor.sample_and_log_prob(feat)
        mx.eval(action, self.latent, *self.state)
        self.prev_action = action
        a = np.asarray(action)[0]
        return (self.low + (a + 1.0) * 0.5 * (self.high - self.low)).astype(np.float32)


# --------------------------------------------------------------------------- #
# Exploration actor / critic objectives (flow-surprise intrinsic reward)
# --------------------------------------------------------------------------- #
CRITIC_BINS = mx.linspace(-20.0, 20.0, 255)  # symlog space


def two_hot(x, bins):
    """x: (...,) -> (..., n_bins) two-hot probabilities over uniformly spaced bins."""
    n = bins.shape[0]
    step = (bins[-1] - bins[0]) / (n - 1)
    x = mx.clip(x, bins[0], bins[-1])
    pos = (x - bins[0]) / step
    lo = mx.clip(mx.floor(pos), 0, n - 2)
    w_hi = pos - lo
    idx = mx.arange(n)
    lo_i = lo.astype(mx.int32)[..., None]
    return (1 - w_hi)[..., None] * (idx == lo_i) + w_hi[..., None] * (idx == lo_i + 1)


def imagine(wm, actor, start_feat, start_state, horizon, scale):
    """Open-loop prior rollout. start_feat (N, F) = [hidden, latent]; start_state = (C, n, m).

    Returns feats (N, H+1, F) and rewards (N, H), r_t = -scale * log p_flow(z_{t+1} | h_{t+1}) / Z.
    """
    D, Z = wm.hidden_dim, wm.latent_dim
    latent, state = start_feat[:, D:], start_state
    feats, rewards = [start_feat], []
    for _ in range(horizon):
        action, _, _ = actor.sample_and_log_prob(feats[-1])
        hidden, state, latent = wm.rssm.imagine_step(latent, action, state)
        log_p = wm.rssm.prior_flow.log_prob(latent, hidden)
        rewards.append(-scale * log_p / Z)
        feats.append(mx.concatenate([hidden, latent], axis=-1))
    return mx.stack(feats, axis=1), mx.stack(rewards, axis=1)


def lambda_returns(wm, critic, feats, rewards, gamma, lam):
    """Lambda-returns. feats (N, H+1, F), rewards (N, H) -> (N, H)."""
    conts = mx.sigmoid(wm.continue_predictor(feats))[..., 0]                 # (N, H+1)
    values = symexp(critic(feats)[0])                                        # (N, H+1)
    H = rewards.shape[1]
    rets, nxt = [None] * H, values[:, -1]
    for t in reversed(range(H)):
        nxt = rewards[:, t] + gamma * conts[:, t + 1] * ((1 - lam) * values[:, t + 1] + lam * nxt)
        rets[t] = nxt
    return mx.stack(rets, axis=1)


# --------------------------------------------------------------------------- #
# Diagnostics
# --------------------------------------------------------------------------- #
def imagination_check(wm, buffer, norm_action, ctx=10, horizon=15):
    """Filter `ctx` real frames, then dream `horizon` steps open-loop and compare to reality."""
    batch = buffer.sample_sequences(1, ctx + horizon)
    image = batch["image"]
    actions = norm_action(batch["action"])
    embeds = wm.embed(image)

    hidden = mx.zeros((1, wm.rssm.hidden_dim))
    latent = mx.zeros((1, wm.latent_dim))
    state = None
    post_feats, kls = [], []
    for t in range(ctx):
        prev_a = actions[:, t - 1] if t > 0 else mx.zeros_like(actions[:, 0])
        hidden, state, latent, mean, std = wm.rssm.observe_step_gaussian(
            latent, prev_a, state, embeds[:, t], wm.encoder
        )
        kls.append(mx.mean(wm.rssm.gaussian_kl(mean, std, latent, hidden)))
        post_feats.append(mx.concatenate([hidden, latent], axis=-1))

    dream_feats = []
    for t in range(ctx, ctx + horizon):
        hidden, state, latent = wm.rssm.imagine_step(latent, actions[:, t - 1], state)
        dream_feats.append(mx.concatenate([hidden, latent], axis=-1))

    def decode(feats):
        return wm.decoder(mx.concatenate(feats, axis=0))

    real = image[0].astype(mx.float32) / 255.0
    post_mse = mx.mean((decode(post_feats) - real[:ctx]) ** 2)
    dream_err = mx.mean((decode(dream_feats) - real[ctx:]) ** 2, axis=(1, 2, 3))
    base_err = mx.mean((real[ctx - 1] - real[ctx:]) ** 2, axis=(1, 2, 3))
    mx.eval(post_mse, dream_err, base_err, kls)

    print(f"  raw KL (unclamped): {np.mean([float(k.item()) for k in kls]):.3f}")
    print(f"  posterior recon MSE (context): {post_mse.item():.5f}")
    print("  step | dream MSE | copy-last-frame baseline")
    for i in (0, 4, 9, horizon - 1):
        if i < horizon:
            print(f"  {i + 1:4d} | {dream_err[i].item():.5f}   | {base_err[i].item():.5f}")
    
    ref = buffer.sample_sequences(16, 10)["image"]
    mean_img = mx.mean(ref.reshape(-1, *ref.shape[-3:]).astype(mx.float32) / 255.0, axis=0)
    mean_err = mx.mean((real[:ctx] - mean_img) ** 2)
    mx.eval(mean_err)
    print(f"  mean-image baseline (context): {mean_err.item():.5f}")


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=200, help="exploration episodes after prefill")
    p.add_argument("--prefill-episodes", type=int, default=40)
    p.add_argument("--pretrain-steps", type=int, default=200, help="world-model-only steps")
    p.add_argument("--train-steps", type=int, default=100, help="gradient steps per episode")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=50)
    p.add_argument("--imag-starts", type=int, default=512)
    p.add_argument("--imag-horizon", type=int, default=12)
    p.add_argument("--capacity", type=int, default=50_000)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--latent-dim", type=int, default=32)
    p.add_argument("--cnn-depth", type=int, default=32)
    p.add_argument("--recon-weight", type=float, default=1000.0)
    p.add_argument("--kl-weight", type=float, default=0.1)
    p.add_argument("--free-nats", type=float, default=0.1)
    p.add_argument("--intrinsic-scale", type=float, default=1.0,
                   help="multiplier on -log_prob / latent_dim")
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--head-dim", type=int, default=64, help="hidden_dim = num_heads * head_dim")
    p.add_argument("--max-std", type=float, default=0.5, help="actor std cap (pre-tanh)")
    p.add_argument("--post-min-std", type=float, default=0.1)
    p.add_argument("--post-max-std", type=float, default=1.0)
    p.add_argument("--post-std-act", choices=["softplus", "sigmoid"], default="softplus")
    p.add_argument("--ent-coef", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default=".")
    args = p.parse_args()

    mx.random.seed(args.seed)
    np.random.seed(args.seed)

    # ---- environment, buffer, random policy ----
    env = make_env("acrobot", "swingup", seed=args.seed)
    spec = env.action_spec()
    low = np.asarray(spec.minimum, np.float32).ravel()
    high = np.asarray(spec.maximum, np.float32).ravel()
    action_dim = low.shape[0]
    steps_per_episode = int(env._step_limit) // ACTION_REPEAT

    buffer = make_buffer(env, capacity=args.capacity, seed=args.seed)
    random_policy = BangBangPolicy(spec, rng=np.random.default_rng(args.seed))

    def norm_action(a):
        return 2.0 * (a - mx.array(low)) / mx.array(high - low) - 1.0

    # ---- models ----
    wm = ImageWorldModel(
        action_dim, args.num_heads, args.head_dim, args.latent_dim, cnn_depth=args.cnn_depth,
        recon_weight=args.recon_weight, kl_weight=args.kl_weight, free_nats=args.free_nats,
        min_std=args.post_min_std, max_std=args.post_max_std, std_activation=args.post_std_act,
        
    )
    feat_dim = wm.hidden_dim + args.latent_dim
    actor = ContinuousActor(feature_dim=feat_dim, action_dim=action_dim, max_std=args.max_std)
    critic = ContinuousCritic(feature_dim=feat_dim)
    critic.bins = CRITIC_BINS
    critic.freeze(keys=["bins"])

    wm_opt = optim.Adam(learning_rate=3e-4)
    actor_opt = optim.Adam(learning_rate=3e-5)
    critic_opt = optim.Adam(learning_rate=1e-3)

    GAMMA, LAM, HORIZON = 0.99, 0.95, args.imag_horizon
    SCALE, ENT_COEF = args.intrinsic_scale, args.ent_coef

    def actor_loss_fn(actor_, start, start_state):
        feats, rewards = imagine(wm, actor_, start, start_state, HORIZON, SCALE)
        rets = lambda_returns(wm, critic, feats, rewards, GAMMA, LAM)
        entropy = mx.mean(actor_.sample_and_log_prob(mx.stop_gradient(feats))[2])
        loss = -mx.mean(rets) - ENT_COEF * entropy
        return (loss, mx.stop_gradient(feats), mx.stop_gradient(rewards),
                entropy, mx.mean(mx.stop_gradient(rewards)))

    def critic_loss_fn(critic_, feats, rewards):
        # feats / rewards are detached; regress the critic onto lambda-return targets.
        rets = mx.stop_gradient(lambda_returns(wm, critic_, feats, rewards, GAMMA, LAM))
        logits = critic_(feats)[1][:, :-1]
        target = two_hot(symlog(rets), CRITIC_BINS)
        return mx.mean(nn.losses.cross_entropy(logits, target))

    wm_grad_fn = nn.value_and_grad(wm, lambda m, *a: m.loss(*a))
    actor_grad_fn = nn.value_and_grad(actor, actor_loss_fn)
    critic_grad_fn = nn.value_and_grad(critic, critic_loss_fn)

    def train_step(train_ac: bool):
        batch = buffer.sample_sequences(args.batch_size, args.seq_len)
        image = batch["image"]
        actions = norm_action(batch["action"])

        (total, recon, rew, cont, kl, feats, states, pstd, dyn), grads = wm_grad_fn(
            wm, image, actions, batch["reward"], batch["cont"]
        )
        grads, _ = optim.clip_grad_norm(grads, 100.0)
        wm_opt.update(wm, grads)

        metrics = {"wm": total, "recon": recon, "rew": rew, "kl": kl, "pstd": pstd,
                   "dyn": dyn / wm.latent_dim}

        if train_ac:
            N = feats.shape[0] * feats.shape[1]
            idx = mx.random.permutation(N)[: min(args.imag_starts, N)]
            start = mx.stop_gradient(feats.reshape(N, -1))[idx]
            start_state = tuple(
                mx.stop_gradient(s.reshape(N, *s.shape[2:]))[idx] for s in states
            )

            (a_loss, imag_feats, imag_rew, ent, intr), a_grads = actor_grad_fn(
                actor, start, start_state
            )
            c_loss, c_grads = critic_grad_fn(critic, imag_feats, imag_rew)
            a_grads, _ = optim.clip_grad_norm(a_grads, 10.0)
            c_grads, _ = optim.clip_grad_norm(c_grads, 10.0)
            actor_opt.update(actor, a_grads)
            critic_opt.update(critic, c_grads)
            metrics.update(actor=a_loss, critic=c_loss, ent=ent, intr=intr)

        mx.eval(wm.parameters(), actor.parameters(), critic.parameters(),
                wm_opt.state, actor_opt.state, critic_opt.state, metrics)
        return {k: float(v.item()) for k, v in metrics.items()}

    def save(tag=""):
        os.makedirs(args.out_dir, exist_ok=True)
        wm.save_weights(os.path.join(args.out_dir, f"world_model{tag}.safetensors"))
        actor.save_weights(os.path.join(args.out_dir, f"explore_actor{tag}.safetensors"))
        critic.save_weights(os.path.join(args.out_dir, f"explore_critic{tag}.safetensors"))

    # ---- 1. prefill ----
    print(f"Prefilling with {args.prefill_episodes} random episodes "
          f"({steps_per_episode} agent steps each)...")
    prefill(env, buffer, random_policy, num_episodes=args.prefill_episodes)

    # ---- 2. world-model pretraining ----
    print(f"Pretraining world model for {args.pretrain_steps} steps...")
    for i in range(args.pretrain_steps):
        m = train_step(train_ac=False)
        if (i + 1) % 25 == 0:
            print(f"  pretrain {i + 1:4d} | wm {m['wm']:.3f} recon {m['recon']:.4f} "
                  f"rew {m['rew']:.4f} kl {m['kl']:.3f} pstd {m['pstd']:.3f}")

    print("Imagination check (open-loop dreams vs. real frames):")
    imagination_check(wm, buffer, norm_action)

    # ---- 3. interleaved exploration / training ----
    agent = LearnedPolicy(env, wm, actor, low, high)
    for ep in range(1, args.episodes + 1):
        t0 = time.time()
        ep_return, _ = collect_episode(env, buffer, agent)  # extrinsic return: diagnostic only
        t_collect = time.time() - t0

        t0 = time.time()
        ms = [train_step(train_ac=True) for _ in range(args.train_steps)]
        avg = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
        t_train = time.time() - t0

        print(f"Episode {ep:4d} | ext.return {ep_return:7.2f} | buffer {len(buffer):6d} | "
              f"wm {avg['wm']:.3f} recon {avg['recon']:.4f} rew {avg['rew']:.4f} "
              f"kl {avg['kl']:.2f} pstd {avg['pstd']:.2f} | "
              f"intr {avg['intr']:+.3f} actor {avg['actor']:+.3f} critic {avg['critic']:.3f} "
              f"ent {avg['ent']:+.2f} | {t_collect:.0f}s collect, {t_train:.0f}s train")

        if ep % 25 == 0:
            save()

    save()
    print(f"Saved world_model / explore_actor / explore_critic .safetensors to '{args.out_dir}'")


if __name__ == "__main__":
    main()
