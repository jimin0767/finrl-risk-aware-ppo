"""
RecurrentPPO (LSTM) training with risk-aware reward shaping (Track 4).

An LSTM policy can capture momentum/regime persistence a snapshot MLP misses.
Uses the same reward wrappers + holdout/risk-adjusted checkpoint selection as
train_risk_aware.py, but the policy is sb3_contrib.RecurrentPPO with an
MlpLstmPolicy, and the eval rollout threads the LSTM hidden state through
predict() (episode_start on the first step).

Saves saved_agent.zip + obs_norm.npz + config.json (config marks
"recurrent": true) so submission.py knows to use the recurrent member path.

Run from this folder:
  ../finrl_competition_starter/.venv/Scripts/python.exe train_recurrent.py \
      --shaping regime --alpha 2.5 --select calmar --total_timesteps 500000 \
      --n_envs 8 --out_dir candidates/lstm_regime25
"""
from __future__ import annotations
import argparse, json, sys, os
from pathlib import Path
import numpy as np
import torch

from sb3_contrib import RecurrentPPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

HERE = Path(__file__).resolve().parent
STARTER = HERE.parent / "finrl_competition_starter"
sys.path.insert(0, str(STARTER)); os.chdir(STARTER)
from test import (load_market_dataframe, load_official_stock_env_class,
                  compute_metrics, get_indicators)
sys.path.insert(0, str(HERE))
from reward_wrappers import (RegimeDownsideWrapper, DifferentialSharpeWrapper,
                             build_day_volatility)
from obs_wrappers import StationaryObsWrapper

CLIP_OBS, EPSILON = 10.0, 1e-8
HMAX, INIT_AMT, BUY, SELL, RSCALE = 100, 1_000_000, 0.001, 0.001, 1e-4


def reindex_days(df):
    uniq = sorted(df["date"].unique()); dm = {d: i for i, d in enumerate(uniq)}
    df = df.copy(); df["__day"] = df["date"].map(dm)
    return df.sort_values(["__day", "tic"]).set_index("__day").rename_axis(None)


def make_base_env(df, indicators):
    StockTradingEnv = load_official_stock_env_class(None)
    S = len(df.tic.unique()); ss = 1 + 2 * S + len(indicators) * S
    return StockTradingEnv(df=df, hmax=HMAX, initial_amount=INIT_AMT, num_stock_shares=[0]*S,
        buy_cost_pct=[BUY]*S, sell_cost_pct=[SELL]*S, reward_scaling=RSCALE,
        state_space=ss, stock_dim=S, tech_indicator_list=list(indicators), action_space=S)


def make_factory(df, indicators, shaping, alpha, stationary_obs):
    day_vol = build_day_volatility(df) if shaping in ("regime", "both") else {}
    S = len(df.tic.unique())
    def _factory():
        env = make_base_env(df, indicators)
        if stationary_obs:
            env = StationaryObsWrapper(env, stock_dim=S)
        if shaping in ("regime", "both"):
            env = RegimeDownsideWrapper(env, day_vol, alpha=alpha)
        if shaping in ("dsr", "both"):
            env = DifferentialSharpeWrapper(env)
        return env
    return _factory


def risk_score(m, kind):
    cr, sh, mdd = m["cumulative_return"], m["sharpe"], m["max_drawdown"]
    return {"return": cr, "sharpe": sh, "calmar": cr/(abs(mdd)+1e-9),
            "sharpe_dd": sh-2*abs(mdd)}.get(kind, cr)


def eval_recurrent(model, df, indicators, obs_mean, obs_var, stationary_obs):
    """Deterministic rollout threading the LSTM hidden state."""
    from obs_wrappers import stationary_transform
    env = make_base_env(df, indicators); S = len(df.tic.unique())
    obs, _ = env.reset(); done = False
    lstm_states = None
    episode_start = np.ones((1,), dtype=bool)
    while not done:
        o = np.asarray(obs, np.float64).reshape(-1)
        if stationary_obs:
            o = stationary_transform(o, S).astype(np.float64)
        if obs_mean is not None:
            o = np.clip((o - obs_mean) / np.sqrt(obs_var + EPSILON), -CLIP_OBS, CLIP_OBS)
        a, lstm_states = model.predict(o.astype(np.float32), state=lstm_states,
                                       episode_start=episode_start, deterministic=True)
        episode_start = np.zeros((1,), dtype=bool)
        obs, _, term, trunc, _ = env.step(np.asarray(a, np.float32)); done = bool(term or trunc)
    return compute_metrics(env.asset_memory)


class SelectCB(BaseCallback):
    def __init__(self, vn, val_df, inds, save_dir, config, eval_freq, select, stationary_obs, verbose=1):
        super().__init__(verbose)
        self.vn, self.val_df, self.inds = vn, val_df, inds
        self.save_dir, self.config, self.eval_freq = Path(save_dir), config, eval_freq
        self.select, self.best, self._last, self.stationary_obs = select, -np.inf, 0, stationary_obs
    def _save(self, om, ov, m):
        self.model.save(str(self.save_dir / "saved_agent"))
        np.savez(self.save_dir / "obs_norm.npz", mean=om.astype(np.float64), var=ov.astype(np.float64),
                 clip_obs=np.float64(CLIP_OBS), epsilon=np.float64(EPSILON))
        cfg = dict(self.config); cfg["best_val_metrics"] = {k: float(v) for k, v in m.items()}
        cfg["best_val_timesteps"] = int(self.num_timesteps)
        (self.save_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    def _on_step(self):
        if self.eval_freq <= 0 or self.num_timesteps - self._last < self.eval_freq:
            return True
        self._last = self.num_timesteps
        om, ov = self.vn.obs_rms.mean.copy(), self.vn.obs_rms.var.copy()
        try:
            m = eval_recurrent(self.model, self.val_df, self.inds, om, ov, self.stationary_obs)
        except Exception as e:
            if self.verbose: print(f"[val] failed: {e}")
            return True
        sc = risk_score(m, self.select); better = sc > self.best
        if self.verbose:
            print(f"[val] steps={self.num_timesteps:>8} score({self.select})={sc:+.3f} "
                  f"ret={m['cumulative_return']:+.3f} sharpe={m['sharpe']:+.3f} "
                  f"maxDD={m['max_drawdown']:+.3f}" + ("  <-- best" if better else ""))
        if better:
            self.best = sc; self._save(om, ov, m)
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shaping", choices=["none","regime","dsr","both"], default="regime")
    ap.add_argument("--alpha", type=float, default=2.5)
    ap.add_argument("--select", choices=["return","sharpe","calmar","sharpe_dd"], default="calmar")
    ap.add_argument("--stationary_obs", action="store_true")
    ap.add_argument("--total_timesteps", type=int, default=500000)
    ap.add_argument("--eval_freq", type=int, default=25000)
    ap.add_argument("--n_envs", type=int, default=8)
    ap.add_argument("--lstm_hidden", type=int, default=128)
    ap.add_argument("--ent_coef", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", type=str, required=True)
    args = ap.parse_args()

    out_dir = (HERE / args.out_dir) if not os.path.isabs(args.out_dir) else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    indicators = list(get_indicators())
    train_csv = str(HERE / "data" / "train_data_2013_2018.csv")
    holdout_csv = str(HERE / "data" / "trade_data_2019_2023.csv")
    train_df = reindex_days(load_market_dataframe(split="train", data_file="train_data_2013_2018.csv",
                            local_csv=train_csv, start_date="2013-01-01", end_date="2018-12-31"))
    val_df = reindex_days(load_market_dataframe(split="train", data_file="trade_data_2019_2023.csv",
                          local_csv=holdout_csv, start_date="2019-01-01", end_date="2023-12-31"))
    S = int(train_df["tic"].nunique())
    print(f"[data] stock_dim={S} state={1+2*S+len(indicators)*S} train_days={train_df.index.nunique()} "
          f"shaping={args.shaping} alpha={args.alpha} select={args.select} stationary={args.stationary_obs} LSTM")

    factory = make_factory(train_df, indicators, args.shaping, args.alpha, args.stationary_obs)
    venv = (SubprocVecEnv([factory for _ in range(args.n_envs)], start_method="spawn")
            if args.n_envs > 1 else DummyVecEnv([factory]))
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=CLIP_OBS,
                        clip_reward=10.0, gamma=0.99, epsilon=EPSILON)

    device = "cpu"  # LSTM on CPU; matches grading and avoids GPU/host transfer overhead
    print(f"[model] device={device} RecurrentPPO MlpLstmPolicy hidden={args.lstm_hidden}")
    model = RecurrentPPO("MlpLstmPolicy", venv, learning_rate=3e-4, n_steps=512, batch_size=256,
        n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=args.ent_coef,
        vf_coef=0.5, max_grad_norm=0.5, target_kl=0.05,
        policy_kwargs=dict(lstm_hidden_size=args.lstm_hidden,
                           net_arch=dict(pi=[64], vf=[64]), activation_fn=torch.nn.ReLU),
        verbose=0, seed=args.seed, device=device)

    config = {"n_indicators": len(indicators), "indicators": list(indicators), "stock_dim": S,
              "state_space": 1+2*S+len(indicators)*S, "algo": "RecurrentPPO", "recurrent": True,
              "shaping": args.shaping, "alpha": args.alpha, "select_metric": args.select,
              "stationary_obs": bool(args.stationary_obs), "lstm_hidden": args.lstm_hidden, "seed": args.seed}
    cb = SelectCB(venv, val_df, indicators, out_dir, config, args.eval_freq, args.select, args.stationary_obs)
    model.learn(total_timesteps=args.total_timesteps, callback=cb, progress_bar=False)
    if not (out_dir / "saved_agent.zip").exists():
        model.save(str(out_dir / "saved_agent"))
        np.savez(out_dir / "obs_norm.npz", mean=venv.obs_rms.mean.copy(), var=venv.obs_rms.var.copy(),
                 clip_obs=np.float64(CLIP_OBS), epsilon=np.float64(EPSILON))
        (out_dir / "config.json").write_text(json.dumps(config, indent=2))
        print("[save] stored final model (no selection improvement).")
    print(f"[done] best {args.select} = {cb.best:+.4f}")


if __name__ == "__main__":
    main()
