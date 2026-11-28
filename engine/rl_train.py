"""
engine/rl_train.py
==================
Two-stage PPO trainer for `RLBidder`:
  Stage A: Behavior Cloning warm-start from evolved `ShadowPriceBidder` +
           `AdaptiveRecoveryManager` teachers (fits obs normalization + actor MLP).
  Stage B: PPO fine-tuning inside `AuctionEnv` with GAE, cosine/linear LR decay,
           and deterministic validation checkpointing.

Exports pure-NumPy weights to `models/rl_ppo_policy.npz`.

Usage:
    python -m engine.rl_train --bc-episodes 100 --ppo-updates 45 --steps-per-update 1024
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from .auction import run_auction
from .export import load_pool
from .features import FEATURE_NAMES, extract_signals
from .intel import load_intel
from .pta_strategies import PTAManager, register_pta_strategies
from .rl_agent import DEFAULT_POLICY_PATH, wtp_to_action
from .rl_env import AuctionEnv
from .simulation import _wrap_marquee_pressure
from .strategies import STRATEGY_REGISTRY, instantiate

DEFAULT_CKPT_PATH = Path(__file__).resolve().parent.parent / "models" / "rl_ppo_checkpoint.pt"
DEFAULT_HISTORY_PATH = Path(__file__).resolve().parent.parent / "benchmarks" / "rl_training_history.json"


class ActorCritic(nn.Module):
    """2-hidden-layer Tanh Actor-Critic matching pure-NumPy inference."""

    def __init__(self, obs_dim: int = len(FEATURE_NAMES), hidden_dim: int = 128):
        super().__init__()
        self.actor_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.critic_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.log_std = nn.Parameter(torch.full((1,), -2.2))

        for net in (self.actor_net, self.critic_net):
            for m in net:
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                    nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor_net[-1].weight, gain=0.01)
        nn.init.orthogonal_(self.critic_net[-1].weight, gain=1.0)

    def actor_mean(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor_net(x))

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic_net(x).squeeze(-1)

    def get_action_and_value(
        self, x: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu = self.actor_mean(x)
        std = torch.exp(self.log_std).clamp(0.04, 0.25).expand_as(mu)
        dist = Normal(mu, std)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        value = self.get_value(x)
        return action, log_prob, entropy, value


def export_policy_npz(
    model: ActorCritic,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    path: str | Path = DEFAULT_POLICY_PATH,
    obs_clip: float = 10.0,
) -> Path:
    """Export Actor MLP weights + obs normalization stats to a .npz file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    linears = [m for m in model.actor_net if isinstance(m, nn.Linear)]
    payload: dict[str, np.ndarray] = {
        "obs_mean": np.asarray(obs_mean, dtype=np.float32),
        "obs_std": np.asarray(obs_std, dtype=np.float32),
        "obs_clip": np.asarray([obs_clip], dtype=np.float32),
    }
    for idx, layer in enumerate(linears):
        payload[f"W{idx}"] = layer.weight.detach().cpu().numpy().astype(np.float32)
        payload[f"b{idx}"] = layer.bias.detach().cpu().numpy().astype(np.float32)
    np.savez(out_path, **payload)
    return out_path


def _normalize_obs(
    obs: np.ndarray, obs_mean: np.ndarray, obs_std: np.ndarray, obs_clip: float = 10.0
) -> np.ndarray:
    x = (obs - obs_mean) / (obs_std + 1e-8)
    return np.clip(x, -obs_clip, obs_clip).astype(np.float32)


def collect_bc_dataset(
    pool: list[dict],
    episodes: int = 100,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Collect (obs, teacher_action) pairs using ShadowPriceBidder and ARM teachers."""
    rng = random.Random(seed)
    opp_choices = [nm for nm in STRATEGY_REGISTRY if nm != "RLBidder"]
    obs_list: list[np.ndarray] = []
    act_list: list[float] = []

    for ep in range(episodes):
        teacher_name = "ShadowPriceBidder" if ep % 2 == 0 else "AdaptiveRecoveryManager"
        teacher = instantiate(teacher_name, evolved=True)
        orig_wtp = teacher.willingness_to_pay

        def _recording_wtp(self_agent, player: dict, state: dict, rnd: int) -> float:
            raw_wtp = orig_wtp(player, state, rnd)
            if self_agent.slots > 0 and self_agent.max_bid >= player.get("base_price", 0.5):
                sig = extract_signals(
                    self_agent,
                    player,
                    state,
                    self_agent._market,
                    compute_completion=True,
                    compute_opp_standing=False,
                )
                obs_list.append(sig.to_vector())
                act_list.append(wtp_to_action(raw_wtp, self_agent))
            return raw_wtp

        teacher.willingness_to_pay = types.MethodType(_recording_wtp, teacher)

        fs = rng.randint(6, 10)
        opp_names = rng.sample([nm for nm in opp_choices if nm != teacher_name], fs - 1)
        opps = [instantiate(nm, evolved=True) for nm in opp_names]
        if rng.random() < 0.5:
            mp = rng.uniform(1.0, 1.5)
            for opp in opps:
                if not isinstance(opp, PTAManager):
                    _wrap_marquee_pressure(opp, mp)

        run_auction([p.copy() for p in pool], [teacher] + opps, verbose=False)

    obs_arr = np.asarray(obs_list, dtype=np.float32)
    act_arr = np.asarray(act_list, dtype=np.float32).reshape(-1, 1)
    return obs_arr, act_arr


def evaluate_policy(
    model: ActorCritic,
    pool: list[dict],
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    *,
    n_episodes: int = 30,
    seed: int = 1000,
) -> dict[str, float]:
    """Deterministic policy evaluation on fixed-seed validation auctions."""
    eval_env = AuctionEnv(
        pool,
        field_size=(6, 10),
        marquee_pressure=(1.0, 1.4),
        tough_table_prob=0.5,
        proj_noise_std=0.0,
        evolved_opponents=True,
    )
    wins = 0
    scores: list[float] = []
    margins: list[float] = []
    purses: list[float] = []
    fire_sales = 0

    model.eval()
    with torch.no_grad():
        for i in range(n_episodes):
            obs, _ = eval_env.reset(seed=seed + i)
            done = False
            info: dict = {}
            while not done:
                x = torch.from_numpy(_normalize_obs(obs, obs_mean, obs_std)).unsqueeze(0)
                act = model.actor_mean(x).squeeze(0).numpy()
                obs, _, terminated, truncated, info = eval_env.step(act)
                done = terminated or truncated
            wins += int(info.get("won", False))
            scores.append(float(info.get("my_score", 0.0)))
            margins.append(float(info.get("my_score", 0.0) - info.get("best_opp_score", 0.0)))
            purses.append(float(info.get("purse_remaining", 0.0)))
            fire_sales += int(info.get("fire_sales", 0))
    model.train()

    return {
        "win_rate": wins / max(1, n_episodes),
        "avg_score": float(np.mean(scores)),
        "avg_margin": float(np.mean(margins)),
        "avg_budget_util": float(1.0 - np.mean(purses) / 120.0),
        "fire_sales": fire_sales,
    }


def train_ppo(
    pool: list[dict],
    *,
    bc_episodes: int = 100,
    bc_epochs: int = 25,
    ppo_updates: int = 40,
    steps_per_update: int = 1024,
    critic_warmup_updates: int = 6,
    kl_coef: float = 0.05,
    eval_every: int = 6,
    val_episodes: int = 40,
    seed: int = 42,
    policy_path: str | Path = DEFAULT_POLICY_PATH,
    ckpt_path: str | Path = DEFAULT_CKPT_PATH,
    history_path: str | Path = DEFAULT_HISTORY_PATH,
) -> dict:
    """Run Stage A (Behavior Cloning) + Stage B (PPO) and export best checkpoint."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    t_start = time.perf_counter()
    print(f"[Stage A] Collecting BC dataset ({bc_episodes} episodes) …", flush=True)
    obs_raw, act_raw = collect_bc_dataset(pool, episodes=bc_episodes, seed=seed)
    obs_mean = obs_raw.mean(axis=0).astype(np.float32)
    obs_std = np.maximum(obs_raw.std(axis=0), 0.05).astype(np.float32)
    obs_norm = _normalize_obs(obs_raw, obs_mean, obs_std)
    print(f"  Collected {len(obs_raw)} (obs, action) pairs in {time.perf_counter() - t_start:.1f}s", flush=True)

    model = ActorCritic(obs_dim=len(FEATURE_NAMES), hidden_dim=128)
    bc_opt = torch.optim.AdamW(model.actor_net.parameters(), lr=1e-3, weight_decay=1e-4)

    n_bc = len(obs_norm)
    bc_batch = 256
    for ep in range(bc_epochs):
        perm = np.random.permutation(n_bc)
        losses = []
        for start in range(0, n_bc, bc_batch):
            idx = perm[start: start + bc_batch]
            xb = torch.from_numpy(obs_norm[idx])
            yb = torch.from_numpy(act_raw[idx])
            pred = model.actor_mean(xb)
            loss = nn.functional.mse_loss(pred, yb)
            bc_opt.zero_grad()
            loss.backward()
            bc_opt.step()
            losses.append(float(loss.item()))
        if (ep + 1) % 5 == 0 or ep == bc_epochs - 1:
            print(f"  BC epoch {ep+1:>2}/{bc_epochs}  mse={np.mean(losses):.5f}", flush=True)

    # Initial post-BC validation
    val0 = evaluate_policy(model, pool, obs_mean, obs_std, n_episodes=val_episodes, seed=1000)
    print(
        f"[Eval @ BC] win_rate={val0['win_rate']*100:.1f}%  avg_score={val0['avg_score']:.1f}  "
        f"margin={val0['avg_margin']:+.1f}  budget={val0['avg_budget_util']*100:.1f}%  fire_sales={val0['fire_sales']}",
        flush=True,
    )

    best_score = val0["win_rate"] + 0.05 * (val0["avg_score"] / 40000.0)
    export_policy_npz(model, obs_mean, obs_std, policy_path)
    Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "obs_mean": obs_mean, "obs_std": obs_std}, ckpt_path)

    history: dict = {"bc_eval": val0, "updates": []}

    # Frozen BC actor for KL regularization during PPO fine-tuning
    bc_actor = copy.deepcopy(model.actor_net)
    for p in bc_actor.parameters():
        p.requires_grad_(False)
    bc_actor.eval()

    # Stage B: PPO fine-tuning with Critic warmup & differential learning rates
    print(
        f"\n[Stage B] PPO fine-tuning ({ppo_updates} updates × {steps_per_update} steps, "
        f"warmup={critic_warmup_updates}) …",
        flush=True,
    )
    env = AuctionEnv(
        pool,
        field_size=(6, 10),
        marquee_pressure=(1.0, 1.5),
        tough_table_prob=0.45,
        proj_noise_std=0.04,
        evolved_opponents=True,
    )
    actor_params = list(model.actor_net.parameters()) + [model.log_std]
    critic_params = list(model.critic_net.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": actor_params, "lr": 5e-5},
            {"params": critic_params, "lr": 3e-4},
        ],
        eps=1e-5,
    )

    gamma = 0.995
    gae_lambda = 0.95
    clip_eps = 0.15
    vf_coef = 0.5
    ent_coef = 0.002
    ppo_epochs = 4
    minibatch_size = 256

    obs, _ = env.reset(seed=seed)
    ep_rewards: list[float] = []
    ep_wins: list[float] = []
    cur_ep_reward = 0.0

    for update in range(1, ppo_updates + 1):
        is_warmup = update <= critic_warmup_updates
        if is_warmup:
            optimizer.param_groups[0]["lr"] = 0.0
            optimizer.param_groups[1]["lr"] = 3e-4
        else:
            post_updates = max(1, ppo_updates - critic_warmup_updates)
            frac = 1.0 - (update - critic_warmup_updates - 1) / post_updates
            optimizer.param_groups[0]["lr"] = 1e-5 + frac * (5e-5 - 1e-5)
            optimizer.param_groups[1]["lr"] = 5e-5 + frac * (3e-4 - 5e-5)

        b_obs = np.zeros((steps_per_update, len(FEATURE_NAMES)), dtype=np.float32)
        b_acts = np.zeros((steps_per_update, 1), dtype=np.float32)
        b_logprobs = np.zeros(steps_per_update, dtype=np.float32)
        b_rewards = np.zeros(steps_per_update, dtype=np.float32)
        b_dones = np.zeros(steps_per_update, dtype=np.float32)
        b_values = np.zeros(steps_per_update, dtype=np.float32)

        for step in range(steps_per_update):
            x_np = _normalize_obs(obs, obs_mean, obs_std)
            b_obs[step] = x_np
            with torch.no_grad():
                xt = torch.from_numpy(x_np).unsqueeze(0)
                act_t, logp_t, _, val_t = model.get_action_and_value(xt)
            act_np = act_t.squeeze(0).numpy()
            clipped_act = np.clip(act_np, -1.0, 1.0)

            next_obs, rew, terminated, truncated, info = env.step(clipped_act)
            done = terminated or truncated

            b_acts[step] = act_np
            b_logprobs[step] = float(logp_t.item())
            b_rewards[step] = float(rew)
            b_dones[step] = float(done)
            b_values[step] = float(val_t.item())
            cur_ep_reward += float(rew)

            if done:
                ep_rewards.append(cur_ep_reward)
                ep_wins.append(1.0 if info.get("won") else 0.0)
                cur_ep_reward = 0.0
                obs, _ = env.reset()
            else:
                obs = next_obs

        # GAE advantages
        with torch.no_grad():
            next_x = torch.from_numpy(_normalize_obs(obs, obs_mean, obs_std)).unsqueeze(0)
            next_val = float(model.get_value(next_x).item())

        advantages = np.zeros(steps_per_update, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(steps_per_update)):
            if t == steps_per_update - 1:
                next_nonterminal = 1.0 - b_dones[t]
                next_v = next_val
            else:
                next_nonterminal = 1.0 - b_dones[t]
                next_v = b_values[t + 1]
            delta = b_rewards[t] + gamma * next_v * next_nonterminal - b_values[t]
            last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
            advantages[t] = last_gae
        returns = advantages + b_values

        t_obs = torch.from_numpy(b_obs)
        t_acts = torch.from_numpy(b_acts)
        t_logp = torch.from_numpy(b_logprobs)
        t_adv = torch.from_numpy(advantages)
        t_ret = torch.from_numpy(returns)

        for _ in range(ppo_epochs):
            inds = np.random.permutation(steps_per_update)
            for start in range(0, steps_per_update, minibatch_size):
                mb = inds[start: start + minibatch_size]
                if is_warmup:
                    new_val = model.get_value(t_obs[mb])
                    loss = 0.5 * ((new_val - t_ret[mb]) ** 2).mean()
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(critic_params, 0.5)
                    optimizer.step()
                else:
                    _, new_logp, entropy, new_val = model.get_action_and_value(t_obs[mb], t_acts[mb])
                    log_ratio = new_logp - t_logp[mb]
                    ratio = torch.exp(log_ratio)

                    mb_adv = t_adv[mb]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    pg_loss1 = -mb_adv * ratio
                    pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                    v_loss = 0.5 * ((new_val - t_ret[mb]) ** 2).mean()
                    ent_loss = entropy.mean()
                    with torch.no_grad():
                        bc_mu = torch.tanh(bc_actor(t_obs[mb]))
                    cur_mu = model.actor_mean(t_obs[mb])
                    kl_loss = nn.functional.mse_loss(cur_mu, bc_mu)
                    loss = pg_loss - ent_coef * ent_loss + vf_coef * v_loss + kl_coef * kl_loss

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    optimizer.step()

        recent_wr = float(np.mean(ep_wins[-25:])) if ep_wins else 0.0
        recent_rew = float(np.mean(ep_rewards[-25:])) if ep_rewards else 0.0
        rec = {
            "update": update,
            "warmup": is_warmup,
            "train_win_rate": round(recent_wr, 4),
            "train_ep_reward": round(recent_rew, 4),
            "std": round(float(torch.exp(model.log_std).clamp(0.04, 0.25).item()), 4),
            "elapsed_s": round(time.perf_counter() - t_start, 1),
        }

        if update % eval_every == 0 or update == ppo_updates:
            val = evaluate_policy(model, pool, obs_mean, obs_std, n_episodes=val_episodes, seed=1000)
            rec["val"] = val
            metric = val["win_rate"] + 0.05 * (val["avg_score"] / 40000.0)
            marker = ""
            if metric >= best_score:
                best_score = metric
                export_policy_npz(model, obs_mean, obs_std, policy_path)
                torch.save({"model": model.state_dict(), "obs_mean": obs_mean, "obs_std": obs_std}, ckpt_path)
                marker = " [SAVED BEST]"
            tag = " [CriticWarmup]" if is_warmup else ""
            print(
                f"  PPO {update:>2}/{ppo_updates}{tag}  train_wr={recent_wr*100:5.1f}%  "
                f"val_wr={val['win_rate']*100:5.1f}%  val_pts={val['avg_score']:7.1f}  "
                f"margin={val['avg_margin']:+6.1f}  std={rec['std']:.3f}  t={rec['elapsed_s']:.0f}s{marker}",
                flush=True,
            )
        else:
            tag = " [CriticWarmup]" if is_warmup else ""
            print(
                f"  PPO {update:>2}/{ppo_updates}{tag}  train_wr={recent_wr*100:5.1f}%  "
                f"ep_rew={recent_rew:+5.3f}  std={rec['std']:.3f}  t={rec['elapsed_s']:.0f}s",
                flush=True,
            )
        history["updates"].append(rec)

    Path(history_path).parent.mkdir(parents=True, exist_ok=True)
    Path(history_path).write_text(json.dumps(history, indent=2))
    print(f"\nDone in {time.perf_counter() - t_start:.1f}s -> exported {policy_path}", flush=True)
    return history


def main():
    parser = argparse.ArgumentParser(description="Train PPO RLBidder policy")
    parser.add_argument("--bc-episodes", type=int, default=100)
    parser.add_argument("--bc-epochs", type=int, default=25)
    parser.add_argument("--ppo-updates", type=int, default=40)
    parser.add_argument("--steps-per-update", type=int, default=1024)
    parser.add_argument("--critic-warmup-updates", type=int, default=6)
    parser.add_argument("--kl-coef", type=float, default=0.05)
    parser.add_argument("--eval-every", type=int, default=6)
    parser.add_argument("--val-episodes", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    register_pta_strategies()
    load_intel()
    pool = load_pool()
    train_ppo(
        pool,
        bc_episodes=args.bc_episodes,
        bc_epochs=args.bc_epochs,
        ppo_updates=args.ppo_updates,
        steps_per_update=args.steps_per_update,
        critic_warmup_updates=args.critic_warmup_updates,
        kl_coef=args.kl_coef,
        eval_every=args.eval_every,
        val_episodes=args.val_episodes,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
