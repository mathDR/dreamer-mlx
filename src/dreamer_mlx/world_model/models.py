from typing import Protocol

import mlx.core as mx
from mlx import nn

from dreamer_mlx.utils import TwoHotDist, gaussian_entropy, gaussian_sample, symlog
from dreamer_mlx.world_model.flows import ConditionalNormalizingFlow

# =====================================================================
# RECURRENT STATE-SPACE MODEL WITH CONDITIONAL FLOW LATENTS
# =====================================================================

class PosteriorEncoder(Protocol):
    def posterior(self, features: mx.array, context: mx.array) -> tuple[mx.array, mx.array]:
        ...

class FlowRSSM(nn.Module):
    """RSSM whose prior is a conditional normalizing flow p(z_t | h_t) with mLSTM memory.

    The posterior is either
      * a conditional flow q(z_t | h_t, embed) over a fixed 128-d embedding
        (``flow_posterior=True``, the original behaviour; ``observe_step``), or
      * a Gaussian q(z_t | h_t, obs) produced by a Gaussian encoder head
        (``flow_posterior=False``; ``observe_step_gaussian`` and ``gaussian_kl``).
    """
    hidden_dim: int
    latent_dim: int

    def __init__(
        self,
        action_dim: int,
        latent_dim: int = 32,
        hidden_dim: int = 128,
        flow_posterior: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        self.memory = nn.GRU(input_size=latent_dim+action_dim, hidden_size=hidden_dim)
        self.prior_flow = ConditionalNormalizingFlow(latent_dim, self.hidden_dim)
        self.posterior_flow = (
            ConditionalNormalizingFlow(latent_dim, self.hidden_dim + 128)
            if flow_posterior
            else None
        )

    def observe_step(
        self,
        prev_latent: mx.array,
        prev_action: mx.array,
        prev_hidden: mx.array,
        embed: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Posterior step with a conditional normalizing flow.

        Returns ``(hidden, new_state, latent)``.
        """
        if self.posterior_flow is None:
            raise RuntimeError("flow_posterior=False: use observe_step_gaussian instead.")
        hidden = self.memory(x, state)
        post_context = mx.concatenate([hidden, embed], axis=-1)
        latent = self.posterior_flow.sample(post_context)
        return hidden, new_state, latent

    def observe_step_gaussian(
        self,
        prev_latent: mx.array,
        prev_action: mx.array,
        state: MLSTMState | None,
        features: mx.array,
        encoder: PosteriorEncoder,
        sample: bool = True,
    ) -> tuple[mx.array, MLSTMState, mx.array, mx.array, mx.array]:
        """Posterior step with a Gaussian encoder.

        ``encoder`` is a ``DreamerV3Encoder`` built with ``context_dim=hidden_dim`` and
        ``latent_dim=self.latent_dim``; ``features`` are its backbone features for this
        step. The posterior is conditioned on the *updated* ``hidden``, as in ``observe_step``.
        Returns ``(hidden, new_state, latent, mean, std)``. With ``sample=False`` the latent is the mean.
        """
        x = self.in_proj(mx.concatenate([prev_latent, prev_action], axis=-1))
        hidden, new_state = self.memory.step(x, state)
        mean, std = encoder.posterior(features, context=hidden)
        latent = gaussian_sample(mean, std) if sample else mean
        return hidden, new_state, latent, mean, std

    def gaussian_kl(
        self,
        mean: mx.array,
        std: mx.array,
        latent: mx.array,
        hidden: mx.array,
    ) -> mx.array:
        """Single-sample estimate of KL( N(mean, std^2) || prior_flow(. | hidden) ).

        KL = E_q[log q(z)] - E_q[log p(z)] = -H[q] - E_q[log p(z | h)].
        The entropy term is analytic; the flow term uses the reparameterized sample
        ``latent`` drawn from the same (mean, std), so gradients reach the encoder
        (through mean, std and the sample) and the flow prior. Shape: (*lead,).
        """
        return -gaussian_entropy(std) - self.prior_flow.log_prob(latent, hidden)

    def imagine_step(
        self,
        prev_latent: mx.array,
        prev_action: mx.array,
        state: MLSTMState | None,
    ) -> tuple[mx.array, MLSTMState, mx.array]:
        """Prior rollout step for imagination.

        Returns ``(hidden, new_state, latent)``.
        """
        x = self.in_proj(mx.concatenate([prev_latent, prev_action], axis=-1))
        hidden, new_state = self.memory.step(x, state)
        latent = self.prior_flow.sample(hidden)
        return hidden, new_state, latent


class ContinuousDreamerWorldModel(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_dim=256, latent_dim=32, num_bins=255):
        super().__init__()
        self.rssm = FlowRSSM(action_dim, hidden_dim, latent_dim)
        feature_dim = hidden_dim + latent_dim
        self.encoder = nn.Sequential(nn.Linear(obs_dim, 128), nn.ELU(), nn.Linear(128, 128))
        self.decoder = nn.Sequential(nn.Linear(feature_dim, 128), nn.ELU(), nn.Linear(128, obs_dim))
        self.reward_predictor = nn.Sequential(nn.Linear(feature_dim, 128), nn.ELU(), nn.Linear(128, num_bins))
        self.continue_predictor = nn.Sequential(nn.Linear(feature_dim, 128), nn.ELU(), nn.Linear(128, 1))

    def calculate_loss(self, obs, actions, rewards, continues):
        B, T, _ = obs.shape
        rewards = mx.squeeze(rewards, axis=-1)
        continues = mx.squeeze(continues, axis=-1)
        embeds = self.encoder(obs)
        
        hidden = mx.zeros((B, self.rssm.hidden_dim))
        latent = mx.zeros((B, self.rssm.latent_dim))
        features = []
        flow_kl_loss = 0.0

        for t in range(T):
            prev_act = actions[:, t-1] if t > 0 else mx.zeros_like(actions[:, 0])
            post_context = mx.concatenate([hidden, embeds[:, t]], axis=-1)
            prior_context = hidden
            
            hidden, latent = self.rssm.observe_step(latent, prev_act, hidden, embeds[:, t])
            log_prob_post = self.rssm.posterior_flow.log_prob(latent, post_context)
            log_prob_prior = self.rssm.prior_flow.log_prob(latent, prior_context)
            
            flow_kl_loss += mx.mean(log_prob_post - log_prob_prior)
            features.append(mx.concatenate([hidden, latent], axis=-1))

        features = mx.stack(features, axis=1)
        flow_kl_loss /= T

        pred_obs = self.decoder(features)
        recon_loss = mx.mean((pred_obs - obs) ** 2)

        pred_reward_logits = self.reward_predictor(features)
        reward_dist = TwoHotDist(pred_reward_logits)
        reward_loss = mx.mean((reward_dist.mean() - symlog(rewards)) ** 2)

        pred_cont_logits = self.continue_predictor(features)
        pred_cont_logits = mx.squeeze(pred_cont_logits, axis=-1)
        continue_loss = mx.mean(nn.losses.binary_cross_entropy(pred_cont_logits, continues))

        flow_kl_loss = mx.maximum(flow_kl_loss, 0.5)
        return recon_loss + reward_loss + continue_loss + 0.1 * flow_kl_loss

if __name__ == '__main__':
    batch_size, seq_len, num_heads, head_dim = 8, 64, 4, 32
    d_model = num_heads * head_dim

    model = mLSTMCell(num_heads=num_heads, head_dim=head_dim)
    x = mx.random.normal((batch_size, seq_len, d_model))

    # 1. Parallel forward pass
    y_parallel = model(x)

    # 2. Recurrent step-by-step pass (matches y_parallel within float precision)
    state = None
    step_outputs = []
    for t in range(seq_len):
        y_t, state = model.step(x[:, t, :], state)
        step_outputs.append(y_t)
    y_recurrent = mx.stack(step_outputs, axis=1)

    mx.eval(y_parallel, y_recurrent)
    print("Max diff:", mx.max(mx.abs(y_parallel - y_recurrent)).item())
