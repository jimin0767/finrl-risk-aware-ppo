"""
Ensemble student submission for FinRL Contest 2025 Task 1.

Required interface (identical to the single-model submission):
    load_agent(model_dir) -> agent;  agent.act(obs) -> np.ndarray in [-1, 1]

Design
------
Loads several trained PPO policies (each in its own subfolder of ``members/``,
with its own ``saved_agent.zip`` + ``obs_norm.npz`` + ``config.json``) and
returns the WEIGHTED MEAN of their deterministic action vectors.

Why ensemble: each member was trained on a different data range / seed, so they
make partially decorrelated per-stock bets. Averaging cancels idiosyncratic noise
that does not generalize while keeping consensus signals, which empirically lifts
risk-adjusted return and trims drawdown on unseen periods.

Robustness (a finished run always scores >= the floor; a crash scores 0):
- Each member normalizes the observation with ITS OWN VecNormalize statistics
  before its forward pass (members trained on different ranges have different
  running means/vars).
- Per-member failures are skipped; if every member fails we emit a safe hold.
- Observation/action dimensions are adapted defensively.

CPU-only: do not add a device argument.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FINRL8 = ["macd", "boll_ub", "boll_lb", "rsi_30", "cci_30", "dx_30",
          "close_30_sma", "close_60_sma"]


def stationary_transform(obs, stock_dim: int = 84):
    """Elementwise log1p on cash (index 0) + price block (1..stock_dim).

    Self-contained copy of score_boost/obs_wrappers.py so the submission folder
    has no external dependency. Must match training exactly. Members whose
    config.json has "stationary_obs": true apply this before normalization.
    """
    o = np.asarray(obs, dtype=np.float64).reshape(-1).copy()
    n = o.shape[0]
    if n >= 1:
        o[0] = np.log1p(max(o[0], 0.0))
    hi = min(1 + stock_dim, n)
    if hi > 1:
        o[1:hi] = np.log1p(np.clip(o[1:hi], 0.0, None))
    return o


class _Member:
    """One trained PPO policy plus its normalization statistics."""

    def __init__(self, folder: Path, weight: float = 1.0):
        self.weight = float(weight)
        self.model = None
        self.expected_obs_dim = None
        self.action_dim = None
        self.obs_mean = None
        self.obs_var = None
        self.clip_obs = 10.0
        self.epsilon = 1e-8
        self.train_stock_dim = None
        self.train_indicators = None
        self.n_indicators = None
        self.stationary_obs = False
        self.recurrent = False
        self._lstm_states = None        # carried across timesteps for LSTM policies
        self._episode_started = False   # False until first act() of an episode

        self._load_config(folder)
        self._load_model(folder)
        self._load_norm(folder)

    def _load_config(self, folder: Path):
        try:
            p = folder / "config.json"
            if p.exists():
                cfg = json.loads(p.read_text())
                self.n_indicators = cfg.get("n_indicators")
                self.train_stock_dim = cfg.get("stock_dim")
                self.train_indicators = cfg.get("indicators")
                self.stationary_obs = bool(cfg.get("stationary_obs", False))
                self.recurrent = bool(cfg.get("recurrent", False))
        except Exception as exc:
            print(f"[ensemble] {folder.name}: config skipped: {exc}")

    def _load_model(self, folder: Path):
        try:
            if self.recurrent:
                from sb3_contrib import RecurrentPPO
                self.model = RecurrentPPO.load(str(folder / "saved_agent.zip"), device="cpu")
            else:
                from stable_baselines3 import PPO
                self.model = PPO.load(str(folder / "saved_agent.zip"), device="cpu")
            try:
                self.expected_obs_dim = int(self.model.observation_space.shape[0])
            except Exception:
                self.expected_obs_dim = None
            try:
                self.action_dim = int(self.model.action_space.shape[0])
            except Exception:
                self.action_dim = None
        except Exception as exc:
            print(f"[ensemble] {folder.name}: model load failed: {exc}")
            self.model = None

    def _load_norm(self, folder: Path):
        try:
            p = folder / "obs_norm.npz"
            if p.exists():
                d = np.load(p)
                self.obs_mean = d["mean"].astype(np.float64)
                self.obs_var = d["var"].astype(np.float64)
                if "clip_obs" in d:
                    self.clip_obs = float(d["clip_obs"])
                if "epsilon" in d:
                    self.epsilon = float(d["epsilon"])
        except Exception as exc:
            print(f"[ensemble] {folder.name}: norm skipped: {exc}")
            self.obs_mean = self.obs_var = None

    # -- inference helpers --
    @staticmethod
    def _fit(vec, target):
        n = vec.shape[-1]
        if n == target:
            return vec
        if n > target:
            return vec[:target]
        out = np.zeros(target, dtype=vec.dtype)
        out[:n] = vec
        return out

    def _adapt(self, obs):
        target = self.expected_obs_dim
        if target is None or obs.shape[-1] == target:
            return obs
        S = self.train_stock_dim
        if S and self.train_indicators and obs.shape[-1] > target:
            base = 1 + 2 * S
            ind_len = obs.shape[-1] - base
            if ind_len > 0 and ind_len % S == 0:
                n_live = ind_len // S
                live = FINRL8[:n_live] if n_live <= len(FINRL8) else None
                if live and all(nm in live for nm in self.train_indicators):
                    head = obs[:base]
                    blocks = [obs[base + i * S: base + (i + 1) * S] for i in range(n_live)]
                    sel = [blocks[live.index(nm)] for nm in self.train_indicators]
                    out = np.concatenate([head, *sel])
                    if out.shape[-1] == target:
                        return out
        return self._fit(obs, target)

    def _normalize(self, obs):
        if self.obs_mean is None or self.obs_var is None:
            return obs.astype(np.float32)
        mean, var = self.obs_mean, self.obs_var
        if mean.shape[-1] != obs.shape[-1]:
            mean = self._fit(mean, obs.shape[-1])
            var = self._fit(var, obs.shape[-1])
            var = np.where(var <= 0, 1.0, var)
        norm = (obs.astype(np.float64) - mean) / np.sqrt(var + self.epsilon)
        return np.clip(norm, -self.clip_obs, self.clip_obs).astype(np.float32)

    def action(self, obs_arr):
        """Deterministic action vector for this member, or None on failure.

        Pipeline: raw obs -> [optional stationary log1p] -> dim-adapt -> normalize.
        The stationary transform (if this member was trained with it) must come
        first, exactly as during training.
        """
        if self.model is None:
            return None
        try:
            x = np.asarray(obs_arr, dtype=np.float64).reshape(-1)
            if self.stationary_obs:
                sd = self.train_stock_dim or 84
                x = stationary_transform(x, sd)
            x = self._adapt(x)
            x = self._normalize(x)
            if self.recurrent:
                # Thread the LSTM hidden state across timesteps; flag the first
                # call of the episode so the policy resets its state.
                import numpy as _np
                episode_start = _np.array([not self._episode_started], dtype=bool)
                a, self._lstm_states = self.model.predict(
                    x, state=self._lstm_states, episode_start=episode_start,
                    deterministic=True)
                self._episode_started = True
            else:
                a, _ = self.model.predict(x, deterministic=True)
            return np.asarray(a, dtype=np.float64).reshape(-1)
        except Exception as exc:
            print(f"[ensemble] member predict failed: {exc}")
            return None

    def reset_episode(self):
        """Reset recurrent state so the next act() starts a fresh episode."""
        self._lstm_states = None
        self._episode_started = False


class EnsembleAgent:
    def __init__(self, members, sparsify_threshold: float = 0.0):
        self.members = members
        # Inference-time action sparsification: zero any |blended action| below
        # this threshold. Removes tiny noise trades that only pay transaction cost
        # without meaningful exposure (env scales action*hmax then truncates to
        # integer shares, so sub-threshold actions trade ~0 shares anyway).
        self.sparsify_threshold = float(sparsify_threshold)
        # action dimension from the first healthy member
        self.action_dim = None
        for m in members:
            if m.action_dim is not None:
                self.action_dim = m.action_dim
                break

    def _infer_action_dim(self, obs):
        if self.action_dim is not None:
            return self.action_dim
        obs_len = int(np.asarray(obs).reshape(-1).shape[0])
        for S in (84,):
            if (obs_len - 1 - 2 * S) % S == 0 and obs_len - 1 - 2 * S >= 0:
                return S
        for n_ind in (4, 8, 5, 6, 7):
            if (obs_len - 1) % (2 + n_ind) == 0:
                return (obs_len - 1) // (2 + n_ind)
        return 1

    def act(self, obs):
        try:
            obs_arr = np.asarray(obs, dtype=np.float64).reshape(-1)
            acc = None
            wsum = 0.0
            target = self._infer_action_dim(obs)
            for m in self.members:
                a = m.action(obs_arr)
                if a is None:
                    continue
                if a.shape[-1] != target:
                    a = _Member._fit(a, target)
                contrib = m.weight * a
                acc = contrib if acc is None else acc + contrib
                wsum += m.weight
            if acc is None or wsum == 0.0:
                raise RuntimeError("all ensemble members failed")
            action = acc / wsum
            if self.sparsify_threshold > 0.0:
                action = np.where(np.abs(action) < self.sparsify_threshold, 0.0, action)
            return np.clip(action, -1.0, 1.0).astype(np.float32)
        except Exception as exc:
            print(f"[ensemble] act() fell back to hold: {exc}")
            return np.zeros(self._infer_action_dim(obs), dtype=np.float32)


class ZeroAgent:
    KNOWN_STOCK_DIMS = (84,)

    def act(self, obs):
        obs_len = int(np.asarray(obs).reshape(-1).shape[0])
        for S in self.KNOWN_STOCK_DIMS:
            if (obs_len - 1 - 2 * S) % S == 0 and obs_len - 1 - 2 * S >= 0:
                return np.zeros(S, dtype=np.float32)
        for n_ind in (4, 8, 5, 6, 7):
            if (obs_len - 1) % (2 + n_ind) == 0:
                return np.zeros((obs_len - 1) // (2 + n_ind), dtype=np.float32)
        return np.zeros(max((obs_len - 1) // 6, 1), dtype=np.float32)


def load_agent(model_dir: str):
    """Entry point. Loads every member under ``<model_dir>/members/``.

    Optional ``<model_dir>/ensemble.json`` may map member-folder-name -> weight.
    """
    model_dir = Path(model_dir)
    members_root = model_dir / "members"

    weights = {}
    sparsify = 0.0
    try:
        wp = model_dir / "ensemble.json"
        if wp.exists():
            cfg = json.loads(wp.read_text())
            weights = cfg.get("weights", {})
            sparsify = float(cfg.get("sparsify_threshold", 0.0))
    except Exception:
        weights = {}

    members = []
    if members_root.exists():
        for folder in sorted(members_root.iterdir()):
            if folder.is_dir() and (folder / "saved_agent.zip").exists():
                w = float(weights.get(folder.name, 1.0))
                m = _Member(folder, weight=w)
                if m.model is not None:
                    members.append(m)

    if members:
        return EnsembleAgent(members, sparsify_threshold=sparsify)

    # Fallback: maybe a single model sits directly in model_dir.
    if (model_dir / "saved_agent.zip").exists():
        m = _Member(model_dir, weight=1.0)
        if m.model is not None:
            return EnsembleAgent([m], sparsify_threshold=sparsify)

    return ZeroAgent()
