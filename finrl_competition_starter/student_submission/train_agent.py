"""
Competitive PPO training for the FinRL Contest 2025 Task 1 trading environment.

Run from the project root (same convention as the starter train_ppo.py):

    python -m student_submission.train_agent --total_timesteps 1500000 --n_envs 8 --subproc

What this script does differently from the starter train_ppo.py
---------------------------------------------------------------
1. Observation normalization (VecNormalize). The raw state mixes cash (~1e6),
   prices, share counts and technical indicators on wildly different scales.
   PPO learns far better on normalized inputs. The running mean/var are exported
   to ``obs_norm.npz`` so ``submission.py`` reproduces them at eval time (the
   evaluator feeds the policy *raw* observations).
2. Generalization-aware model selection. We train on an early slice and validate
   on a held-out later slice, periodically running a deterministic rollout that
   mirrors ``submission.py`` exactly, and keep the checkpoint with the best
   validation score. This targets unseen-period performance, which is scored.
3. A larger policy/value network, tuned PPO hyperparameters, and parallel envs.

Determinism note
----------------
``test.py:get_indicators()`` is import-order sensitive (a failed ``finrl`` import
leaves ``finrl.config`` half-cached, so the 1st call returns 4 indicators and a
2nd returns 8). The official evaluator calls it exactly once, so we capture the
indicator list ONCE here and reuse it for every environment we build, keeping
our observation dimension identical to grading.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

# Reuse the evaluator's data loader, indicator selection and metric definitions
# so our training pipeline matches grading exactly.
from test import (
    load_market_dataframe,
    load_official_stock_env_class,
    compute_metrics,
    get_indicators,
)

CLIP_OBS = 10.0
EPSILON = 1e-8
SUBMISSION_DIR = Path("student_submission")

# These mirror the env_kwargs hard-coded in test.py:make_official_finrl_env so the
# training environment is identical to the one used for evaluation.
HMAX = 100
INITIAL_AMOUNT = 1_000_000
BUY_COST = 0.001
SELL_COST = 0.001
REWARD_SCALING = 1e-4


# --------------------------------------------------------------------------- #
# Environment builders (indicator list is fixed and passed in explicitly)
# --------------------------------------------------------------------------- #
def make_env_fixed(df, indicators, finrl_repo_path=None):
    """Construct the official StockTradingEnv with an explicit indicator list."""
    StockTradingEnv = load_official_stock_env_class(finrl_repo_path)
    indicators = list(indicators)
    stock_dim = len(df.tic.unique())
    state_space = 1 + 2 * stock_dim + len(indicators) * stock_dim
    env_kwargs = dict(
        hmax=HMAX,
        initial_amount=INITIAL_AMOUNT,
        num_stock_shares=[0] * stock_dim,
        buy_cost_pct=[BUY_COST] * stock_dim,
        sell_cost_pct=[SELL_COST] * stock_dim,
        reward_scaling=REWARD_SCALING,
        state_space=state_space,
        stock_dim=stock_dim,
        tech_indicator_list=indicators,
        action_space=stock_dim,
    )
    return StockTradingEnv(df=df, **env_kwargs)


def build_train_vecenv(df, indicators, finrl_repo_path, n_envs, gamma, use_subproc):
    """Vectorized, normalized training environment."""

    def _factory():
        return make_env_fixed(df, indicators, finrl_repo_path)

    factories = [_factory for _ in range(n_envs)]
    if use_subproc and n_envs > 1:
        venv = SubprocVecEnv(factories, start_method="spawn")
    else:
        venv = DummyVecEnv(factories)

    return VecNormalize(
        venv,
        norm_obs=True,
        norm_reward=True,
        clip_obs=CLIP_OBS,
        clip_reward=10.0,
        gamma=gamma,
        epsilon=EPSILON,
    )


# --------------------------------------------------------------------------- #
# Deterministic validation rollout (mirrors submission.py act())
# --------------------------------------------------------------------------- #
def evaluate_on_df(model, df, indicators, finrl_repo_path, obs_mean, obs_var):
    env = make_env_fixed(df, indicators, finrl_repo_path)
    obs, _ = env.reset()
    done = False
    while not done:
        o = np.asarray(obs, dtype=np.float64).reshape(-1)
        if obs_mean is not None:
            o = (o - obs_mean) / np.sqrt(obs_var + EPSILON)
            o = np.clip(o, -CLIP_OBS, CLIP_OBS)
        action, _ = model.predict(o.astype(np.float32), deterministic=True)
        obs, _, terminated, truncated, _ = env.step(np.asarray(action, dtype=np.float32))
        done = bool(terminated or truncated)
    return compute_metrics(env.asset_memory)


class ValidationSelectionCallback(BaseCallback):
    """Periodically evaluate on a held-out set and persist the best checkpoint."""

    def __init__(self, train_vecnorm, val_df, indicators, finrl_repo_path,
                 save_dir, config, eval_freq, select_metric="cumulative_return", verbose=1):
        super().__init__(verbose)
        self.train_vecnorm = train_vecnorm
        self.val_df = val_df
        self.indicators = indicators
        self.finrl_repo_path = finrl_repo_path
        self.save_dir = Path(save_dir)
        self.config = config
        self.eval_freq = eval_freq  # in environment timesteps
        self.select_metric = select_metric
        self.best_score = -np.inf
        self.history: list[dict] = []
        self._last_eval = 0

    def _save_best(self, obs_mean, obs_var, metrics):
        self.model.save(str(self.save_dir / "saved_agent"))
        np.savez(
            self.save_dir / "obs_norm.npz",
            mean=obs_mean.astype(np.float64), var=obs_var.astype(np.float64),
            clip_obs=np.float64(CLIP_OBS), epsilon=np.float64(EPSILON),
        )
        cfg = dict(self.config)
        cfg["best_val_metrics"] = {k: float(v) for k, v in metrics.items()}
        cfg["best_val_timesteps"] = int(self.num_timesteps)
        (self.save_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    def _on_step(self) -> bool:
        if self.eval_freq <= 0:
            return True
        if self.num_timesteps - self._last_eval < self.eval_freq:
            return True
        self._last_eval = self.num_timesteps

        obs_mean = self.train_vecnorm.obs_rms.mean.copy()
        obs_var = self.train_vecnorm.obs_rms.var.copy()
        try:
            metrics = evaluate_on_df(self.model, self.val_df, self.indicators,
                                     self.finrl_repo_path, obs_mean, obs_var)
        except Exception as exc:
            if self.verbose:
                print(f"[val] rollout failed: {exc}")
            return True

        score = metrics.get(self.select_metric, -np.inf)
        self.history.append({"timesteps": int(self.num_timesteps), **metrics})
        improved = score > self.best_score
        if self.verbose:
            print(f"[val] steps={self.num_timesteps:>9} "
                  f"return={metrics['cumulative_return']:+.4f} "
                  f"sharpe={metrics['sharpe']:+.3f} "
                  f"maxDD={metrics['max_drawdown']:+.3f} "
                  f"final=${metrics['final_portfolio_value']:,.0f}"
                  + ("  <-- new best" if improved else ""))
        if improved:
            self.best_score = score
            self._save_best(obs_mean, obs_var, metrics)
        return True


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def linear_schedule(initial: float):
    def f(progress_remaining: float) -> float:
        return progress_remaining * initial
    return f


def reindex_days(df):
    """Re-map calendar dates to a contiguous integer 'day' index from 0.

    The official env requires ``df.loc[day]`` to return all tickers for that day.
    """
    uniq = sorted(df["date"].unique())
    day_map = {d: i for i, d in enumerate(uniq)}
    df = df.copy()
    df["__day"] = df["date"].map(day_map)
    df = df.sort_values(["__day", "tic"]).set_index("__day")
    df.index.name = None
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start_date", type=str, default="2013-01-01")
    parser.add_argument("--end_date", type=str, default="2018-12-31")
    parser.add_argument("--val_start_date", type=str, default="2018-01-01")
    parser.add_argument("--val_on_train", action="store_true",
                        help="Train on the full [start,end] range and select checkpoints by "
                             "in-sample performance (use when the hidden test lies within this range).")
    parser.add_argument("--total_timesteps", type=int, default=1_500_000)
    parser.add_argument("--eval_freq", type=int, default=50_000)
    parser.add_argument("--n_envs", type=int, default=8)
    parser.add_argument("--subproc", action="store_true")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--n_steps", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--n_epochs", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae_lambda", type=float, default=0.95)
    parser.add_argument("--clip_range", type=float, default=0.2)
    parser.add_argument("--ent_coef", type=float, default=0.01)
    parser.add_argument("--target_kl", type=float, default=0.05)
    parser.add_argument("--net_width", type=int, default=256)
    parser.add_argument("--select_metric", type=str, default="cumulative_return")

    parser.add_argument("--finrl_repo_path", type=str, default=None)
    parser.add_argument("--data_file", type=str, default="train_data_2013_2018.csv")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--local_csv", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out_dir", type=str, default="student_submission",
                        help="Where to write saved_agent.zip / obs_norm.npz / config.json.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Capture the indicator list ONCE (matches the evaluator's single cold call).
    indicators = list(get_indicators())

    # ----- data --------------------------------------------------------------
    full_df = load_market_dataframe(
        split=args.split, data_file=args.data_file, local_csv=args.local_csv,
        start_date=args.start_date, end_date=args.end_date,
    )
    if args.val_on_train:
        # Whole range is training data; select checkpoints by in-sample score.
        train_df = reindex_days(full_df.copy())
        val_df = train_df
    else:
        val_start = np.datetime64(args.val_start_date)
        dates = full_df["date"].astype("datetime64[ns]")
        train_df = reindex_days(full_df[dates < val_start].copy())
        val_part = full_df[dates >= val_start].copy()
        val_df = reindex_days(val_part) if len(val_part) > 0 else None

    stock_dim = int(full_df["tic"].nunique())
    state_space = 1 + 2 * stock_dim + len(indicators) * stock_dim
    print(f"[data] stock_dim={stock_dim} indicators={len(indicators)} ({indicators}) "
          f"state_space={state_space} train_days={train_df.index.nunique()} "
          f"val_days={val_df.index.nunique() if val_df is not None else 0}")

    config = {
        "n_indicators": len(indicators),
        "indicators": list(indicators),
        "stock_dim": stock_dim,
        "state_space": state_space,
        "algo": "PPO",
        "val_on_train": bool(args.val_on_train),
        "train_range": [args.start_date, args.end_date] if args.val_on_train
                       else [args.start_date, args.val_start_date],
        "val_range": [args.start_date, args.end_date] if args.val_on_train
                     else [args.val_start_date, args.end_date],
    }

    # ----- environments ------------------------------------------------------
    venv = build_train_vecenv(train_df, indicators, args.finrl_repo_path,
                              n_envs=args.n_envs, gamma=args.gamma, use_subproc=args.subproc)

    # ----- model -------------------------------------------------------------
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[model] training device = {device}")

    policy_kwargs = dict(
        net_arch=dict(pi=[args.net_width, args.net_width],
                      vf=[args.net_width, args.net_width]),
        activation_fn=torch.nn.ReLU,
    )
    model = PPO(
        policy="MlpPolicy", env=venv,
        learning_rate=linear_schedule(args.learning_rate),
        n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=args.n_epochs,
        gamma=args.gamma, gae_lambda=args.gae_lambda, clip_range=args.clip_range,
        ent_coef=args.ent_coef, vf_coef=0.5, max_grad_norm=0.5, target_kl=args.target_kl,
        policy_kwargs=policy_kwargs, verbose=1, seed=args.seed, device=device,
    )

    callbacks = []
    if val_df is not None:
        callbacks.append(ValidationSelectionCallback(
            train_vecnorm=venv, val_df=val_df, indicators=indicators,
            finrl_repo_path=args.finrl_repo_path, save_dir=out_dir,
            config=config, eval_freq=args.eval_freq, select_metric=args.select_metric,
        ))

    model.learn(total_timesteps=args.total_timesteps, callback=callbacks or None,
                progress_bar=False)

    # ----- always persist a model as a safety net ----------------------------
    obs_mean = venv.obs_rms.mean.copy()
    obs_var = venv.obs_rms.var.copy()
    has_best = (out_dir / "saved_agent.zip").exists() and val_df is not None
    if not has_best:
        model.save(str(out_dir / "saved_agent"))
        np.savez(out_dir / "obs_norm.npz", mean=obs_mean, var=obs_var,
                 clip_obs=np.float64(CLIP_OBS), epsilon=np.float64(EPSILON))
        (out_dir / "config.json").write_text(json.dumps(config, indent=2))
        print("[save] stored final model (no validation selection).")
    else:
        model.save(str(out_dir / "final_agent"))
        np.savez(out_dir / "final_obs_norm.npz", mean=obs_mean, var=obs_var,
                 clip_obs=np.float64(CLIP_OBS), epsilon=np.float64(EPSILON))
        print("[save] best (validation) model kept as saved_agent.zip; "
              "final model saved as final_agent.zip")

    venv.save(str(out_dir / "vecnormalize.pkl"))
    print("[done] training complete.")


if __name__ == "__main__":
    main()
