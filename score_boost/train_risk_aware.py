"""
Risk-aware PPO training (isolated experiment; does NOT touch the starter folder).

Builds on the proven config (compact [64,64] MLP, VecNormalize, full-2013-2018
training) but adds:
  * reward shaping (regime-downside and/or differential Sharpe) -- training only
  * checkpoint selection by a RISK-ADJUSTED score on a held-out slice
    (default: the true 2019-2023 holdout, or an in-sample slice)

Run from this folder, e.g.:
  ../finrl_competition_starter/.venv/Scripts/python.exe train_risk_aware.py \
      --shaping regime --alpha 1.5 --select calmar \
      --total_timesteps 600000 --n_envs 10 --out_dir candidates/risk_regime

The saved files (saved_agent.zip + obs_norm.npz + config.json) are drop-in
compatible with the existing ensemble/submission loader.
"""
from __future__ import annotations
import argparse, json, sys, os
from pathlib import Path
import numpy as np
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

HERE = Path(__file__).resolve().parent
STARTER = HERE.parent / "finrl_competition_starter"
sys.path.insert(0, str(STARTER))
os.chdir(STARTER)  # so the official env path (official_repo_here/...) resolves

from test import (load_market_dataframe, load_official_stock_env_class,
                  compute_metrics, get_indicators)
sys.path.insert(0, str(HERE))
import pandas as pd

from reward_wrappers import (RegimeDownsideWrapper, DifferentialSharpeWrapper,
                             RandomStartWrapper, build_day_volatility)
from obs_wrappers import StationaryObsWrapper

CLIP_OBS, EPSILON = 10.0, 1e-8
HMAX, INIT_AMT, BUY, SELL, RSCALE = 100, 1_000_000, 0.001, 0.001, 1e-4


def reindex_days(df):
    uniq = sorted(df["date"].unique())
    dm = {d: i for i, d in enumerate(uniq)}
    df = df.copy(); df["__day"] = df["date"].map(dm)
    df = df.sort_values(["__day", "tic"]).set_index("__day"); df.index.name = None
    return df


def make_base_env(df, indicators):
    StockTradingEnv = load_official_stock_env_class(None)
    S = len(df.tic.unique())
    ss = 1 + 2 * S + len(indicators) * S
    return StockTradingEnv(
        df=df, hmax=HMAX, initial_amount=INIT_AMT, num_stock_shares=[0]*S,
        buy_cost_pct=[BUY]*S, sell_cost_pct=[SELL]*S, reward_scaling=RSCALE,
        state_space=ss, stock_dim=S, tech_indicator_list=list(indicators), action_space=S)


def make_shaped_factory(df, indicators, shaping, alpha, gain_bonus, dsr_eta, dsr_scale,
                        stationary_obs=False, random_start=False):
    day_vol = build_day_volatility(df) if shaping in ("regime", "both") else {}
    S = len(df.tic.unique())
    def _factory():
        env = make_base_env(df, indicators)
        # RandomStart must wrap the BASE env directly (uses its internals).
        if random_start:
            env = RandomStartWrapper(env)
        # ObservationWrapper next, then reward wrappers (which read env.day /
        # asset_memory through the wrapper chain via unwrapped attributes).
        if stationary_obs:
            env = StationaryObsWrapper(env, stock_dim=S)
        if shaping in ("regime", "both"):
            env = RegimeDownsideWrapper(env, day_vol, alpha=alpha, gain_bonus=gain_bonus)
        if shaping in ("dsr", "both"):
            env = DifferentialSharpeWrapper(env, eta=dsr_eta, scale=dsr_scale)
        return env
    return _factory


def risk_score(metrics, kind):
    """Higher = better. Used for checkpoint selection."""
    cr, sh = metrics["cumulative_return"], metrics["sharpe"]
    mdd = metrics["max_drawdown"]
    if kind == "return":  return cr
    if kind == "sharpe":  return sh
    if kind == "calmar":  return cr / (abs(mdd) + 1e-9)
    if kind == "sharpe_dd": return sh - 2.0 * abs(mdd)
    return cr


def eval_raw(model, df, indicators, obs_mean, obs_var, stationary_obs=False):
    """Deterministic rollout mirroring grading. If stationary_obs, apply the SAME
    obs transform the policy was trained with before normalization."""
    from obs_wrappers import stationary_transform
    env = make_base_env(df, indicators)
    S = len(df.tic.unique())
    obs, _ = env.reset(); done = False
    while not done:
        o = np.asarray(obs, np.float64).reshape(-1)
        if stationary_obs:
            o = stationary_transform(o, S).astype(np.float64)
        if obs_mean is not None:
            o = np.clip((o - obs_mean) / np.sqrt(obs_var + EPSILON), -CLIP_OBS, CLIP_OBS)
        a, _ = model.predict(o.astype(np.float32), deterministic=True)
        obs, _, term, trunc, _ = env.step(np.asarray(a, np.float32)); done = bool(term or trunc)
    return compute_metrics(env.asset_memory)


class SelectCallback(BaseCallback):
    def __init__(self, vecnorm, val_df, indicators, save_dir, config, eval_freq,
                 select="calmar", stationary_obs=False, verbose=1):
        super().__init__(verbose)
        self.vn, self.val_df, self.inds = vecnorm, val_df, indicators
        self.save_dir, self.config, self.eval_freq = Path(save_dir), config, eval_freq
        self.select, self.best, self._last = select, -np.inf, 0
        self.stationary_obs = stationary_obs

    def _save(self, om, ov, m):
        self.model.save(str(self.save_dir / "saved_agent"))
        np.savez(self.save_dir / "obs_norm.npz", mean=om.astype(np.float64),
                 var=ov.astype(np.float64), clip_obs=np.float64(CLIP_OBS), epsilon=np.float64(EPSILON))
        cfg = dict(self.config); cfg["best_val_metrics"] = {k: float(v) for k, v in m.items()}
        cfg["best_val_score"] = float(risk_score(m, self.select)); cfg["best_val_timesteps"] = int(self.num_timesteps)
        (self.save_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    def _on_step(self):
        if self.eval_freq <= 0 or self.num_timesteps - self._last < self.eval_freq:
            return True
        self._last = self.num_timesteps
        om, ov = self.vn.obs_rms.mean.copy(), self.vn.obs_rms.var.copy()
        try:
            if self.select == "minimax":
                # val_df is a list of (label, df) yearly windows. Score =
                # worst yearly return + 0.25 * mean yearly Sharpe: the first
                # term targets the adversarial hidden window, the second
                # rewards overall risk-adjusted quality as a tiebreaker.
                rets, sharpes = [], []
                worst_label = ""
                for label, vdf in self.val_df:
                    ym = eval_raw(self.model, vdf, self.inds, om, ov,
                                  stationary_obs=self.stationary_obs)
                    rets.append(ym["cumulative_return"])
                    sharpes.append(ym["sharpe"])
                    if ym["cumulative_return"] == min(rets):
                        worst_label = label
                sc = min(rets) + 0.25 * float(np.mean(sharpes))
                m = {"min_year_ret": float(min(rets)),
                     "mean_year_ret": float(np.mean(rets)),
                     "mean_year_sharpe": float(np.mean(sharpes)),
                     "worst_year": worst_label,
                     "cumulative_return": float(np.mean(rets)),
                     "sharpe": float(np.mean(sharpes)),
                     "max_drawdown": 0.0,
                     "final_portfolio_value": 0.0, "num_days": 0}
                better = sc > self.best
                if self.verbose:
                    print(f"[val] steps={self.num_timesteps:>8} score(minimax)={sc:+.3f} "
                          f"minYr={min(rets):+.3f}({worst_label}) "
                          f"meanYr={np.mean(rets):+.3f} meanSh={np.mean(sharpes):+.3f}"
                          + ("  <-- best" if better else ""))
            else:
                m = eval_raw(self.model, self.val_df, self.inds, om, ov,
                             stationary_obs=self.stationary_obs)
                sc = risk_score(m, self.select)
                better = sc > self.best
                if self.verbose:
                    print(f"[val] steps={self.num_timesteps:>8} score({self.select})={sc:+.3f} "
                          f"ret={m['cumulative_return']:+.3f} sharpe={m['sharpe']:+.3f} "
                          f"maxDD={m['max_drawdown']:+.3f}" + ("  <-- best" if better else ""))
        except Exception as e:
            if self.verbose: print(f"[val] failed: {e}");
            return True
        if better:
            self.best = sc; self._save(om, ov, m)
        return True


def linear_sched(v0):
    return lambda p: p * v0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shaping", choices=["none", "regime", "dsr", "both"], default="regime")
    ap.add_argument("--alpha", type=float, default=1.5, help="regime downside amplification")
    ap.add_argument("--gain_bonus", type=float, default=0.0)
    ap.add_argument("--dsr_eta", type=float, default=0.01)
    ap.add_argument("--dsr_scale", type=float, default=100.0)
    ap.add_argument("--select", choices=["return","sharpe","calmar","sharpe_dd","minimax"],
                    default="calmar",
                    help="minimax = worst yearly-window return (+0.25*mean Sharpe) over the training range")
    ap.add_argument("--val_source", choices=["holdout","insample"], default="holdout",
                    help="holdout = 2019-2023 trade file; insample = full 2013-2018 (ignored for minimax)")
    ap.add_argument("--train_source", choices=["2013_2018","union"], default="2013_2018",
                    help="union = concat 2013-2018 + 2019-2023 (covers every possible hidden window)")
    ap.add_argument("--random_start", action="store_true",
                    help="start each training episode at a random day (anti-overfitting)")
    ap.add_argument("--total_timesteps", type=int, default=600000)
    ap.add_argument("--eval_freq", type=int, default=25000)
    ap.add_argument("--n_envs", type=int, default=10)
    ap.add_argument("--net_width", type=int, default=64)
    ap.add_argument("--ent_coef", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stationary_obs", action="store_true",
                    help="apply log1p stationary transform to cash+price block (Track 1)")
    ap.add_argument("--out_dir", type=str, required=True)
    args = ap.parse_args()

    out_dir = (HERE / args.out_dir) if not os.path.isabs(args.out_dir) else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    indicators = list(get_indicators())

    # Load from LOCAL CSVs (downloaded once to score_boost/data) to avoid flaky
    # HuggingFace network calls that were hanging fresh processes. Absolute paths
    # because this script chdir's into the starter dir at import time.
    train_csv = str(HERE / "data" / "train_data_2013_2018.csv")
    holdout_csv = str(HERE / "data" / "trade_data_2019_2023.csv")

    df_2013_2018 = load_market_dataframe(
        split="train", data_file="train_data_2013_2018.csv", local_csv=train_csv,
        start_date="2013-01-01", end_date="2018-12-31")

    if args.train_source == "union":
        df_2019_2023 = load_market_dataframe(
            split="train", data_file="trade_data_2019_2023.csv", local_csv=holdout_csv,
            start_date="2019-01-01", end_date="2023-12-31")
        union = pd.concat([df_2013_2018.reset_index(drop=True),
                           df_2019_2023.reset_index(drop=True)], ignore_index=True)
        train_df = reindex_days(union)
    else:
        train_df = reindex_days(df_2013_2018)

    if args.select == "minimax":
        # Yearly validation windows spanning the full training range. ISO date
        # strings compare lexicographically, so string filtering is safe.
        last_year = 2023 if args.train_source == "union" else 2018
        flat = train_df.reset_index(drop=True)
        val_df = []
        for y in range(2013, last_year + 1):
            part = flat[(flat["date"] >= f"{y}-01-01") & (flat["date"] <= f"{y}-12-31")]
            if len(part) > 0:
                val_df.append((str(y), reindex_days(part)))
    elif args.val_source == "holdout":
        val_df = reindex_days(load_market_dataframe(
            split="train", data_file="trade_data_2019_2023.csv", local_csv=holdout_csv,
            start_date="2019-01-01", end_date="2023-12-31"))
    else:
        val_df = train_df

    S = int(train_df["tic"].nunique())
    val_desc = (f"minimax({len(val_df)} yearly windows)" if args.select == "minimax"
                else f"{args.val_source}({val_df.index.nunique()}d)")
    print(f"[data] stock_dim={S} indicators={len(indicators)} state={1+2*S+len(indicators)*S} "
          f"train_source={args.train_source} train_days={train_df.index.nunique()} val={val_desc} "
          f"shaping={args.shaping} alpha={args.alpha} select={args.select} "
          f"random_start={args.random_start}")

    factory = make_shaped_factory(train_df, indicators, args.shaping, args.alpha,
                                  args.gain_bonus, args.dsr_eta, args.dsr_scale,
                                  stationary_obs=args.stationary_obs,
                                  random_start=args.random_start)
    if args.n_envs > 1:
        venv = SubprocVecEnv([factory for _ in range(args.n_envs)], start_method="spawn")
    else:
        venv = DummyVecEnv([factory])
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=CLIP_OBS,
                        clip_reward=10.0, gamma=0.99, epsilon=EPSILON)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[model] device={device}")
    model = PPO("MlpPolicy", venv, learning_rate=linear_sched(3e-4), n_steps=1024,
                batch_size=256, n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
                ent_coef=args.ent_coef, vf_coef=0.5, max_grad_norm=0.5, target_kl=0.05,
                policy_kwargs=dict(net_arch=dict(pi=[args.net_width]*2, vf=[args.net_width]*2),
                                   activation_fn=torch.nn.ReLU),
                verbose=0, seed=args.seed, device=device)

    config = {"n_indicators": len(indicators), "indicators": list(indicators), "stock_dim": S,
              "state_space": 1+2*S+len(indicators)*S, "algo": "PPO",
              "shaping": args.shaping, "alpha": args.alpha, "select_metric": args.select,
              "val_source": args.val_source, "net_width": args.net_width, "ent_coef": args.ent_coef,
              "seed": args.seed, "stationary_obs": bool(args.stationary_obs),
              "train_source": args.train_source, "random_start": bool(args.random_start)}

    cb = SelectCallback(venv, val_df, indicators, out_dir, config, args.eval_freq, args.select,
                        stationary_obs=args.stationary_obs)
    model.learn(total_timesteps=args.total_timesteps, callback=cb, progress_bar=False)

    if not (out_dir / "saved_agent.zip").exists():
        model.save(str(out_dir / "saved_agent"))
        np.savez(out_dir / "obs_norm.npz", mean=venv.obs_rms.mean.copy(),
                 var=venv.obs_rms.var.copy(), clip_obs=np.float64(CLIP_OBS), epsilon=np.float64(EPSILON))
        (out_dir / "config.json").write_text(json.dumps(config, indent=2))
        print("[save] stored final model (no selection improvement seen).")
    print(f"[done] best {args.select} score = {cb.best:+.4f}")


if __name__ == "__main__":
    main()
