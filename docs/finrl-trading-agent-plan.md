# FinRL Risk-Aware PPO Agent — Implementation Plan (Phase 0 + Phase 1)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a correct, normalized, risk-aware PPO trading agent that runs under the fixed `test.py` harness and generalizes to the out-of-sample 2019–2023 period.

**Architecture:** Train SB3 PPO on 2013–2018 with observation normalization (`VecNormalize`) and a drawdown-penalized reward wrapper; select the most robust checkpoint by replaying on multiple 2019–2023 windows; serve via `RiskAwareAgent.act()` that normalizes the obs, predicts deterministically on CPU, and applies a stateful crash-protection overlay.

**Tech Stack:** Python, PyTorch, Stable-Baselines3, Gymnasium, FinRL (official env), HuggingFace `datasets`, NumPy/Pandas, pytest.

**Working directory for all commands:** `finrl_competition_starter/` (where `test.py` and `official_repo_here/` live). Tests run with `python -m pytest` so the CWD is on `sys.path`.

**TDD note for ML code:** Pure, deterministic units (normalization, risk overlay, reward wrapper, data utils, defensive `act()`) are built test-first. Orchestration/IO scripts (`train_ppo.py`, `validate.py`) are inherently integration-tested via fast smoke runs (tiny timesteps) plus the real `test.py` harness — their "test" is "runs end-to-end and produces the expected artifacts."

---

## File Structure

| File | Responsibility |
|------|----------------|
| `student_submission/normalization.py` | Save/load obs-normalization stats; apply the exact `VecNormalize` formula at inference. |
| `student_submission/risk_overlay.py` | Stateful volatility/drawdown → stress factor → action de-risking. |
| `student_submission/env_wrappers.py` | `DrawdownPenaltyReward` gym wrapper (training only). |
| `student_submission/data_utils.py` | Ticker-set inspection, consistency check, universe restriction. |
| `student_submission/submission.py` | `RiskAwareAgent` (normalize→predict→overlay→defensive) + `load_agent`. |
| `student_submission/train_ppo.py` | Training driver: env + wrapper + VecNormalize + tuned PPO + checkpoints + save stats. |
| `student_submission/validate.py` | Multi-window 2019–2023 replay + robust-checkpoint selection. |
| `student_submission/config.json` | Hyperparameters + overlay params. |
| `student_submission/tests/` | pytest unit tests for the pure modules. |
| `student_submission/{saved_agent.zip,obs_norm.npz,metadata.json}` | Generated submission artifacts. |

---

## PHASE 0 — Setup & Sanity

### Task 0.1: Initialize git + ignore rules

**Files:**
- Create: `.gitignore` (at `Final_Project/`)

- [ ] **Step 1: Init repo at `Final_Project/`**

Run (from `Final_Project/`):
```bash
git init
git config user.name "jimin" 2>/dev/null || true
```

- [ ] **Step 2: Write `.gitignore`**

```gitignore
.venv/
__pycache__/
*.pyc
finrl_competition_starter/official_repo_here/
.cache/
*.log
.pytest_cache/
hf_cache/
```

- [ ] **Step 3: Commit baseline**

```bash
git add .gitignore docs finrl_competition_starter
git commit -m "chore: baseline starter + design spec and plan"
```
Expected: commit succeeds; `official_repo_here/` and `.venv/` are NOT tracked.

---

### Task 0.2: Python environment

- [ ] **Step 1: Create and activate venv** (from `finrl_competition_starter/`)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate.bat   (cmd)  |  .venv\Scripts\Activate.ps1 (pwsh)
```

- [ ] **Step 2: Install deps**

```bash
pip install -r requirements.txt
pip install pytest sb3-contrib
```
Expected: `torch`, `stable-baselines3`, `gymnasium`, `finrl`, `datasets` import cleanly.

- [ ] **Step 3: Verify torch + CUDA**

Run:
```bash
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
```
Expected: prints a torch version and `cuda True` (training uses GPU; inference will force CPU).

- [ ] **Step 4: Verify SB3 + finrl import**

```bash
python -c "import stable_baselines3 as sb3; from finrl.config import INDICATORS; print(sb3.__version__, INDICATORS)"
```
Expected: prints SB3 version and the 8-indicator list.

---

### Task 0.3: Clone official FinRL repo

- [ ] **Step 1: Run the provided cloner**

```bash
python setup_finrl_repo.py
```
Expected: creates `official_repo_here/FinRL_Contest_2025/Task_1_FinRL_DeepSeek_Stock/env_stocktrading.py`.

- [ ] **Step 2: Confirm env import path works**

```bash
python -c "import sys; sys.path.insert(0,'official_repo_here/FinRL_Contest_2025/Task_1_FinRL_DeepSeek_Stock'); from env_stocktrading import StockTradingEnv; print('env ok')"
```
Expected: prints `env ok`.

---

### Task 0.4: Data utilities + ticker-consistency check (CRITICAL)

**Files:**
- Create: `student_submission/data_utils.py`
- Test: `student_submission/tests/test_data_utils.py`
- Create: `student_submission/tests/__init__.py` (empty)

- [ ] **Step 1: Write failing tests**

`student_submission/tests/test_data_utils.py`:
```python
import pandas as pd
from student_submission.data_utils import (
    get_ticker_set, verify_ticker_consistency, restrict_to_tickers,
)


def _df(tics):
    rows = []
    for day, _ in enumerate(["d0", "d1"]):
        for t in tics:
            rows.append({"day": day, "tic": t, "close": 1.0})
    return pd.DataFrame(rows).set_index("day")


def test_get_ticker_set():
    assert get_ticker_set(_df(["A", "B"])) == {"A", "B"}


def test_verify_consistency_match():
    res = verify_ticker_consistency(_df(["A", "B"]), _df(["B", "A"]))
    assert res["match"] is True
    assert res["only_train"] == [] and res["only_trade"] == []


def test_verify_consistency_mismatch():
    res = verify_ticker_consistency(_df(["A", "B", "C"]), _df(["A", "B"]))
    assert res["match"] is False
    assert res["only_train"] == ["C"]


def test_restrict_to_tickers():
    out = restrict_to_tickers(_df(["A", "B", "C"]), ["A", "B"])
    assert get_ticker_set(out) == {"A", "B"}
    assert out.index.name == "day"
```

- [ ] **Step 2: Run, expect failure**

Run: `python -m pytest student_submission/tests/test_data_utils.py -v`
Expected: FAIL (module not found).

- [ ] **Step 3: Implement `data_utils.py`**

```python
from __future__ import annotations

import pandas as pd


def get_ticker_set(df: pd.DataFrame) -> set:
    return set(df["tic"].unique())


def verify_ticker_consistency(train_df: pd.DataFrame, trade_df: pd.DataFrame) -> dict:
    tr = get_ticker_set(train_df)
    td = get_ticker_set(trade_df)
    return {
        "match": tr == td,
        "n_train": len(tr),
        "n_trade": len(td),
        "common": sorted(tr & td),
        "only_train": sorted(tr - td),
        "only_trade": sorted(td - tr),
    }


def restrict_to_tickers(df: pd.DataFrame, tickers) -> pd.DataFrame:
    tickers = set(tickers)
    return df[df["tic"].isin(tickers)].copy()
```

- [ ] **Step 4: Run, expect pass**

Run: `python -m pytest student_submission/tests/test_data_utils.py -v`
Expected: 4 passed.

- [ ] **Step 5: Run the real ticker-consistency check on the actual data**

Run (one-off, from `finrl_competition_starter/`):
```bash
python -c "from test import load_market_dataframe; from student_submission.data_utils import verify_ticker_consistency as v; tr=load_market_dataframe('train','train_data_2013_2018.csv',None,'2013-01-01','2018-12-31'); td=load_market_dataframe('train','trade_data_2019_2023.csv',None,'2019-01-01','2023-12-31'); import json; r=v(tr,td); print(json.dumps({k:(x if not isinstance(x,list) else len(x)) for k,x in r.items()}, indent=2)); print('only_trade:', r['only_trade'])"
```
Expected: prints `match`, `n_train`, `n_trade`, and the `only_trade` list.
**Decision rule (record the result in `config.json` later):**
- If `match` is True → train on the full universe, no restriction.
- If `only_trade == []` (trade ⊆ train) → set training universe = trade's tickers (restrict train df) so dims match the likely test env.
- If `only_trade` is non-empty → flag loudly; the model cannot natively match that test universe. Fall back to training on `common` and document the residual risk.

- [ ] **Step 6: Commit**

```bash
git add student_submission/data_utils.py student_submission/tests/
git commit -m "feat: data utils + ticker consistency check"
```

---

### Task 0.5: Baseline sanity run of the harness

- [ ] **Step 1: Train the tiny default agent** (proves the env + SB3 wiring)

```bash
python -m student_submission.train_ppo --start_date 2013-01-01 --end_date 2018-12-31 --total_timesteps 2000
```
Expected: creates `student_submission/saved_agent.zip` (this is the throwaway baseline; will be overwritten).

- [ ] **Step 2: Run the evaluator end-to-end**

```bash
python test.py --submission_dir student_submission --start_date 2017-01-01 --end_date 2017-03-31
```
Expected: prints JSON with `cumulative_return`, `sharpe`, `max_drawdown`, `final_portfolio_value`, `num_days`. **Record these baseline numbers** (in-sample).

- [ ] **Step 3: Run the evaluator on out-of-sample data**

```bash
python test.py --submission_dir student_submission --data_file trade_data_2019_2023.csv --start_date 2020-01-01 --end_date 2020-06-30
```
Expected: runs without error and prints metrics for the COVID-crash window. **Record these** — this is the bar Phase 1 must beat. (If this errors with a dimension mismatch, Task 0.4's decision rule applies before proceeding.)

---

## PHASE 1 — Core Agent

### Task 1.1: Observation normalization module

**Files:**
- Create: `student_submission/normalization.py`
- Test: `student_submission/tests/test_normalization.py`

- [ ] **Step 1: Write failing tests**

```python
import numpy as np
from student_submission.normalization import (
    apply_obs_norm, save_obs_norm, load_obs_norm,
)


def test_apply_obs_norm_basic():
    stats = {"mean": np.array([0.0, 10.0]), "var": np.array([1.0, 4.0]),
             "epsilon": 0.0, "clip_obs": 10.0}
    out = apply_obs_norm([1.0, 14.0], stats)
    assert np.allclose(out, [1.0, 2.0])
    assert out.dtype == np.float32


def test_apply_obs_norm_clips():
    stats = {"mean": np.array([0.0]), "var": np.array([1.0]),
             "epsilon": 0.0, "clip_obs": 5.0}
    out = apply_obs_norm([100.0], stats)
    assert out[0] == 5.0


def test_save_load_roundtrip(tmp_path):
    p = str(tmp_path / "n.npz")
    save_obs_norm(p, mean=[1, 2, 3], var=[4, 5, 6], clip_obs=8.0, epsilon=1e-6)
    s = load_obs_norm(p)
    assert np.allclose(s["mean"], [1, 2, 3])
    assert np.allclose(s["var"], [4, 5, 6])
    assert s["clip_obs"] == 8.0 and s["epsilon"] == 1e-6
```

- [ ] **Step 2: Run, expect failure**

Run: `python -m pytest student_submission/tests/test_normalization.py -v`
Expected: FAIL (module not found).

- [ ] **Step 3: Implement `normalization.py`**

```python
from __future__ import annotations

import numpy as np

DEFAULT_CLIP = 10.0
DEFAULT_EPS = 1e-8


def save_obs_norm(path, mean, var, clip_obs=DEFAULT_CLIP, epsilon=DEFAULT_EPS):
    np.savez(
        path,
        mean=np.asarray(mean, dtype=np.float64),
        var=np.asarray(var, dtype=np.float64),
        clip_obs=np.float64(clip_obs),
        epsilon=np.float64(epsilon),
    )


def load_obs_norm(path):
    d = np.load(path)
    return {
        "mean": d["mean"],
        "var": d["var"],
        "clip_obs": float(d["clip_obs"]),
        "epsilon": float(d["epsilon"]),
    }


def apply_obs_norm(obs, stats):
    """Exact replica of SB3 VecNormalize.normalize_obs."""
    obs = np.asarray(obs, dtype=np.float64).reshape(-1)
    norm = (obs - stats["mean"]) / np.sqrt(stats["var"] + stats["epsilon"])
    norm = np.clip(norm, -stats["clip_obs"], stats["clip_obs"])
    return norm.astype(np.float32)
```

- [ ] **Step 4: Run, expect pass**

Run: `python -m pytest student_submission/tests/test_normalization.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add student_submission/normalization.py student_submission/tests/test_normalization.py
git commit -m "feat: obs normalization save/load/apply"
```

---

### Task 1.2: Risk overlay module

**Files:**
- Create: `student_submission/risk_overlay.py`
- Test: `student_submission/tests/test_risk_overlay.py`

- [ ] **Step 1: Write failing tests**

```python
import numpy as np
from student_submission.risk_overlay import RiskOverlay


def test_warmup_returns_zero_stress():
    ov = RiskOverlay(stock_dim=1, vol_window=20)
    obs = np.array([1e6, 100.0, 0.0])
    assert ov.stress(obs) == 0.0


def test_calm_market_no_change():
    ov = RiskOverlay(stock_dim=2, vol_window=5)
    a = np.array([0.5, -0.3], dtype=np.float32)
    out = None
    for _ in range(10):
        obs = np.array([1e6, 100.0, 100.0, 0.0, 0.0, 0.0, 0.0])
        out = ov.adjust(obs, a)
    assert np.allclose(out, a)


def test_crash_pushes_toward_sell():
    ov = RiskOverlay(stock_dim=1, vol_window=5, target_vol=0.2, dd_threshold=0.05)
    a = np.array([1.0], dtype=np.float32)
    out = None
    for p in [100, 101, 102, 103, 104, 105, 60]:
        out = ov.adjust(np.array([1e6, float(p), 0.0]), a)
    assert out[0] < 1.0


def test_disabled_passthrough():
    ov = RiskOverlay(stock_dim=1, vol_window=5, enabled=False)
    a = np.array([0.9], dtype=np.float32)
    for p in [100, 50, 25, 10, 5, 2, 1]:
        out = ov.adjust(np.array([1e6, float(p), 0.0]), a)
    assert np.allclose(out, a)


def test_reset_clears_state():
    ov = RiskOverlay(stock_dim=1, vol_window=3)
    for p in [100, 90, 80, 50]:
        ov.adjust(np.array([1e6, float(p), 0.0]), np.array([1.0], dtype=np.float32))
    ov.reset()
    assert ov.stress(np.array([1e6, 100.0, 0.0])) == 0.0
```

- [ ] **Step 2: Run, expect failure**

Run: `python -m pytest student_submission/tests/test_risk_overlay.py -v`
Expected: FAIL (module not found).

- [ ] **Step 3: Implement `risk_overlay.py`**

```python
from __future__ import annotations

import numpy as np


class RiskOverlay:
    """Stateful crash protection. Infers market stress from the prices visible
    in the observation (turbulence/vix are NOT in the obs), then blends the
    policy action toward liquidation as stress rises."""

    def __init__(self, stock_dim, vol_window=20, target_vol=0.20,
                 dd_threshold=0.10, max_stress=1.0, enabled=True):
        self.stock_dim = int(stock_dim)
        self.vol_window = int(vol_window)
        self.target_vol = float(target_vol)
        self.dd_threshold = float(dd_threshold)
        self.max_stress = float(max_stress)
        self.enabled = bool(enabled)
        self.reset()

    def reset(self):
        self._prices = []
        self._peak = None

    def _market_proxy(self, obs):
        prices = np.asarray(obs[1:1 + self.stock_dim], dtype=np.float64)
        return float(np.mean(prices))

    def stress(self, obs):
        p = self._market_proxy(obs)
        self._prices.append(p)
        if self._peak is None or p > self._peak:
            self._peak = p
        if len(self._prices) <= self.vol_window:
            return 0.0
        window = np.asarray(self._prices[-(self.vol_window + 1):])
        rets = window[1:] / window[:-1] - 1.0
        realized_vol = float(np.std(rets) * np.sqrt(252))
        drawdown = 0.0 if self._peak <= 0 else max(0.0, (self._peak - p) / self._peak)
        vol_stress = max(0.0, realized_vol / self.target_vol - 1.0)
        dd_stress = max(0.0, (drawdown - self.dd_threshold) / max(self.dd_threshold, 1e-8))
        return float(np.clip(max(vol_stress, dd_stress), 0.0, self.max_stress))

    def adjust(self, obs, action):
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if not self.enabled:
            return np.clip(action, -1.0, 1.0).astype(np.float32)
        r = self.stress(obs)
        if r <= 0.0:
            return np.clip(action, -1.0, 1.0).astype(np.float32)
        liquidation = -np.ones_like(action)
        final = (1.0 - r) * action + r * liquidation
        return np.clip(final, -1.0, 1.0).astype(np.float32)
```

- [ ] **Step 4: Run, expect pass**

Run: `python -m pytest student_submission/tests/test_risk_overlay.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add student_submission/risk_overlay.py student_submission/tests/test_risk_overlay.py
git commit -m "feat: stateful risk overlay for crash protection"
```

---

### Task 1.3: Drawdown-penalty reward wrapper

**Files:**
- Create: `student_submission/env_wrappers.py`
- Test: `student_submission/tests/test_env_wrappers.py`

- [ ] **Step 1: Write failing tests**

```python
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from student_submission.env_wrappers import DrawdownPenaltyReward


class _FakeEnv(gym.Env):
    """Minimal env whose asset_memory we drive directly."""
    def __init__(self, assets):
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(1,))
        self.action_space = spaces.Box(-1, 1, shape=(1,))
        self._assets = assets
        self._i = 0
        self.asset_memory = [assets[0]]

    def reset(self, *, seed=None, options=None):
        self._i = 0
        self.asset_memory = [self._assets[0]]
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action):
        self._i += 1
        prev = self.asset_memory[-1]
        cur = self._assets[self._i]
        self.asset_memory.append(cur)
        reward = (cur - prev) * 1e-4
        terminated = self._i >= len(self._assets) - 1
        return np.zeros(1, dtype=np.float32), reward, terminated, False, {}


def test_no_drawdown_no_penalty():
    env = DrawdownPenaltyReward(_FakeEnv([100, 110, 120]), lam=1.0)
    env.reset()
    _, r1, _, _, _ = env.step([0.0])   # 100->110, new peak, dd=0
    assert np.isclose(r1, (110 - 100) * 1e-4)


def test_drawdown_penalizes():
    env = DrawdownPenaltyReward(_FakeEnv([100, 80]), lam=2.0)
    env.reset()
    _, r, _, _, _ = env.step([0.0])    # 100->80, dd=0.2
    raw = (80 - 100) * 1e-4
    assert np.isclose(r, raw - 2.0 * 0.2)


def test_reset_clears_peak():
    env = DrawdownPenaltyReward(_FakeEnv([100, 50]), lam=1.0)
    env.reset(); env.step([0.0])
    env.reset()
    assert env._peak == 100
```

- [ ] **Step 2: Run, expect failure**

Run: `python -m pytest student_submission/tests/test_env_wrappers.py -v`
Expected: FAIL (module not found).

- [ ] **Step 3: Implement `env_wrappers.py`**

```python
from __future__ import annotations

import gymnasium as gym


class DrawdownPenaltyReward(gym.Wrapper):
    """Training-only reward shaping. Subtracts lam * current drawdown from the
    env reward to bias the policy toward risk-adjusted behavior. Observation is
    left completely unchanged (critical: the eval obs dim must not move)."""

    def __init__(self, env, lam: float = 0.0):
        super().__init__(env)
        self.lam = float(lam)
        self._peak = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._peak = self.env.asset_memory[-1]
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        cur = self.env.asset_memory[-1]
        if self._peak is None or cur > self._peak:
            self._peak = cur
        drawdown = 0.0 if self._peak <= 0 else max(0.0, (self._peak - cur) / self._peak)
        reward = reward - self.lam * drawdown
        return obs, reward, terminated, truncated, info
```

- [ ] **Step 4: Run, expect pass**

Run: `python -m pytest student_submission/tests/test_env_wrappers.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add student_submission/env_wrappers.py student_submission/tests/test_env_wrappers.py
git commit -m "feat: drawdown-penalty reward wrapper (training only)"
```

---

### Task 1.4: `submission.py` — RiskAwareAgent + defensive act()

**Files:**
- Modify: `student_submission/submission.py` (full rewrite)
- Test: `student_submission/tests/test_submission.py`

- [ ] **Step 1: Write failing tests** (defensive behavior + fallback, no trained model needed)

```python
import numpy as np
from student_submission.submission import ZeroAgent, load_agent


def test_zero_agent_shape_and_dtype():
    a = ZeroAgent(action_dim=5)
    out = a.act(np.zeros(10))
    assert out.shape == (5,) and out.dtype == np.float32
    assert np.all(out == 0)


def test_load_agent_missing_model_returns_zero(tmp_path):
    agent = load_agent(model_dir=str(tmp_path))  # no saved_agent.zip
    out = agent.act([0.0] * 8)
    assert isinstance(out, np.ndarray) and out.dtype == np.float32
```

- [ ] **Step 2: Run, expect failure**

Run: `python -m pytest student_submission/tests/test_submission.py -v`
Expected: FAIL (ZeroAgent signature/agent behavior not matching yet, or import error).

- [ ] **Step 3: Rewrite `submission.py`**

```python
"""Student submission. Interface: load_agent(model_dir) -> obj with act(obs).
Inference is CPU-only and must never crash the evaluator."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .normalization import load_obs_norm, apply_obs_norm
from .risk_overlay import RiskOverlay


class ZeroAgent:
    def __init__(self, action_dim: int = 1):
        self.action_dim = int(action_dim)

    def act(self, obs):
        return np.zeros(self.action_dim, dtype=np.float32)


class RiskAwareAgent:
    def __init__(self, model, obs_stats=None, overlay: RiskOverlay | None = None,
                 action_dim: int | None = None):
        self.model = model
        self.obs_stats = obs_stats
        self.overlay = overlay
        self.action_dim = action_dim

    def act(self, obs):
        try:
            obs = np.asarray(obs, dtype=np.float32).reshape(-1)
            net_obs = apply_obs_norm(obs, self.obs_stats) if self.obs_stats is not None else obs
            action, _ = self.model.predict(net_obs, deterministic=True)
            action = np.asarray(action, dtype=np.float32).reshape(-1)
            if self.overlay is not None:
                action = self.overlay.adjust(obs, action)
            return action.astype(np.float32)
        except Exception:
            dim = self.action_dim if self.action_dim is not None else 1
            return np.zeros(dim, dtype=np.float32)


def load_agent(model_dir: str):
    model_dir = Path(model_dir)
    model_path = model_dir / "saved_agent.zip"
    if not model_path.exists():
        return ZeroAgent(action_dim=1)

    from stable_baselines3 import PPO  # imported lazily so tests don't require it
    model = PPO.load(str(model_path), device="cpu")

    action_dim = int(model.action_space.shape[0])

    obs_stats = None
    norm_path = model_dir / "obs_norm.npz"
    if norm_path.exists():
        obs_stats = load_obs_norm(str(norm_path))

    cfg = {}
    cfg_path = model_dir / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
    ov_cfg = cfg.get("overlay", {})
    overlay = None
    if ov_cfg.get("enabled", True):
        overlay = RiskOverlay(
            stock_dim=action_dim,
            vol_window=ov_cfg.get("vol_window", 20),
            target_vol=ov_cfg.get("target_vol", 0.20),
            dd_threshold=ov_cfg.get("dd_threshold", 0.10),
            max_stress=ov_cfg.get("max_stress", 1.0),
            enabled=True,
        )

    return RiskAwareAgent(model=model, obs_stats=obs_stats, overlay=overlay,
                          action_dim=action_dim)
```

- [ ] **Step 4: Run, expect pass**

Run: `python -m pytest student_submission/tests/test_submission.py -v`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add student_submission/submission.py student_submission/tests/test_submission.py
git commit -m "feat: RiskAwareAgent with normalization, overlay, defensive act"
```

---

### Task 1.5: `train_ppo.py` — upgraded training driver

**Files:**
- Modify: `student_submission/train_ppo.py` (full rewrite)

- [ ] **Step 1: Rewrite `train_ppo.py`**

```python
"""Upgraded PPO training: VecNormalize + drawdown reward wrapper + tuned PPO +
checkpoints. Saves saved_agent.zip, obs_norm.npz, config.json.

Run from finrl_competition_starter/:
  python -m student_submission.train_ppo --total_timesteps 1000000 --device cuda
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback

from test import load_market_dataframe, make_official_finrl_env
from student_submission.env_wrappers import DrawdownPenaltyReward
from student_submission.data_utils import restrict_to_tickers
from student_submission.normalization import save_obs_norm

OUT = Path("student_submission")


def build_vec_env(df, lam, finrl_repo_path):
    def _factory():
        env = make_official_finrl_env(df=df, finrl_repo_path=finrl_repo_path)
        return DrawdownPenaltyReward(env, lam=lam)
    venv = DummyVecEnv([_factory])
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0)
    return venv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start_date", default="2013-01-01")
    p.add_argument("--end_date", default="2018-12-31")
    p.add_argument("--total_timesteps", type=int, default=1_000_000)
    p.add_argument("--data_file", default="train_data_2013_2018.csv")
    p.add_argument("--split", default="train")
    p.add_argument("--local_csv", default=None)
    p.add_argument("--finrl_repo_path", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--lam", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--restrict_universe", default=None,
                   help="Optional path to a JSON list of tickers to train on.")
    args = p.parse_args()

    df = load_market_dataframe(args.split, args.data_file, args.local_csv,
                               args.start_date, args.end_date)
    if args.restrict_universe:
        tickers = json.loads(Path(args.restrict_universe).read_text())
        df = restrict_to_tickers(df, tickers)

    venv = build_vec_env(df, lam=args.lam, finrl_repo_path=args.finrl_repo_path)

    policy_kwargs = dict(net_arch=[256, 256])
    model = PPO(
        "MlpPolicy", venv, verbose=1, seed=args.seed, device=args.device,
        n_steps=2048, batch_size=256, n_epochs=10, learning_rate=3e-4,
        gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.005,
        policy_kwargs=policy_kwargs,
    )

    ckpt = CheckpointCallback(save_freq=100_000, save_path=str(OUT / "checkpoints"),
                              name_prefix="ppo", save_vecnormalize=True)
    model.learn(total_timesteps=args.total_timesteps, callback=ckpt)

    model.save(str(OUT / "saved_agent"))
    obs_rms = venv.obs_rms
    save_obs_norm(str(OUT / "obs_norm.npz"), mean=obs_rms.mean, var=obs_rms.var,
                  clip_obs=10.0, epsilon=venv.epsilon)
    venv.save(str(OUT / "vecnormalize.pkl"))

    cfg = {
        "algo": "PPO", "net_arch": [256, 256], "lam": args.lam,
        "total_timesteps": args.total_timesteps, "seed": args.seed,
        "overlay": {"enabled": True, "vol_window": 20, "target_vol": 0.20,
                    "dd_threshold": 0.10, "max_stress": 1.0},
    }
    (OUT / "config.json").write_text(json.dumps(cfg, indent=2))
    print("Saved saved_agent.zip, obs_norm.npz, config.json")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Smoke test (tiny run)**

Run:
```bash
python -m student_submission.train_ppo --total_timesteps 3000 --device cpu --start_date 2013-01-01 --end_date 2014-12-31
```
Expected: completes; `saved_agent.zip`, `obs_norm.npz`, `config.json` exist in `student_submission/`.

- [ ] **Step 3: Verify the trained agent runs under the evaluator**

```bash
python test.py --submission_dir student_submission --start_date 2017-01-01 --end_date 2017-03-31
```
Expected: prints metrics JSON (no dimension error → normalization + overlay path works end-to-end).

- [ ] **Step 4: Commit**

```bash
git add student_submission/train_ppo.py student_submission/config.json
git commit -m "feat: upgraded PPO training with VecNormalize + reward shaping + checkpoints"
```

---

### Task 1.6: `validate.py` — multi-window OOS selection

**Files:**
- Create: `student_submission/validate.py`
- Test: `student_submission/tests/test_validate.py`

- [ ] **Step 1: Write failing test for the pure selection function**

```python
from student_submission.validate import select_robust_checkpoint


def test_select_prefers_best_worst_case_sharpe():
    results = {
        "ckpt_A": {"2019": {"sharpe": 2.0}, "2020H1": {"sharpe": -1.0}},
        "ckpt_B": {"2019": {"sharpe": 1.2}, "2020H1": {"sharpe": 0.5}},
    }
    # B has the better worst-case (0.5 > -1.0)
    assert select_robust_checkpoint(results) == "ckpt_B"
```

- [ ] **Step 2: Run, expect failure**

Run: `python -m pytest student_submission/tests/test_validate.py -v`
Expected: FAIL (module not found).

- [ ] **Step 3: Implement `validate.py`**

```python
"""Replay checkpoints on multiple 2019-2023 windows and pick the most robust.

Run from finrl_competition_starter/:
  python -m student_submission.validate
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from test import load_market_dataframe, make_official_finrl_env, compute_metrics
from student_submission.normalization import load_obs_norm, apply_obs_norm
from student_submission.risk_overlay import RiskOverlay

WINDOWS = {
    "2019_calm": ("2019-01-01", "2019-12-31"),
    "2020_crash": ("2020-01-01", "2020-06-30"),
    "2021_recovery": ("2020-07-01", "2021-12-31"),
    "2022_bear": ("2022-01-01", "2022-12-31"),
    "2023_late": ("2023-01-01", "2023-12-31"),
}


def select_robust_checkpoint(results: dict) -> str:
    """Pick the checkpoint whose worst per-window sharpe is highest."""
    best, best_worst = None, -np.inf
    for name, windows in results.items():
        worst = min(w["sharpe"] for w in windows.values())
        if worst > best_worst:
            best, best_worst = name, worst
    return best


def _eval_model(model, obs_stats, overlay_cfg, df, finrl_repo_path):
    env = make_official_finrl_env(df=df, finrl_repo_path=finrl_repo_path)
    overlay = None
    if overlay_cfg and overlay_cfg.get("enabled", False):
        overlay = RiskOverlay(stock_dim=int(model.action_space.shape[0]),
                              **{k: v for k, v in overlay_cfg.items() if k != "enabled"},
                              enabled=True)
        overlay.reset()
    obs, _ = env.reset()
    done = False
    while not done:
        o = np.asarray(obs, dtype=np.float32).reshape(-1)
        net = apply_obs_norm(o, obs_stats) if obs_stats is not None else o
        action, _ = model.predict(net, deterministic=True)
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if overlay is not None:
            action = overlay.adjust(o, action)
        obs, _, term, trunc, _ = env.step(action)
        done = bool(term or trunc)
    return compute_metrics(env.asset_memory)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_file", default="trade_data_2019_2023.csv")
    p.add_argument("--split", default="train")
    p.add_argument("--local_csv", default=None)
    p.add_argument("--finrl_repo_path", default=None)
    p.add_argument("--checkpoints_dir", default="student_submission/checkpoints")
    p.add_argument("--use_overlay", action="store_true")
    args = p.parse_args()

    from stable_baselines3 import PPO

    sub = Path("student_submission")
    obs_stats = load_obs_norm(str(sub / "obs_norm.npz")) if (sub / "obs_norm.npz").exists() else None
    cfg = json.loads((sub / "config.json").read_text()) if (sub / "config.json").exists() else {}
    overlay_cfg = cfg.get("overlay") if args.use_overlay else None

    ckpts = {"final": str(sub / "saved_agent.zip")}
    cdir = Path(args.checkpoints_dir)
    if cdir.exists():
        for f in sorted(cdir.glob("ppo_*_steps.zip")):
            ckpts[f.stem] = str(f)

    dfs = {name: load_market_dataframe(args.split, args.data_file, args.local_csv, s, e)
           for name, (s, e) in WINDOWS.items()}

    results = {}
    for cname, cpath in ckpts.items():
        model = PPO.load(cpath, device="cpu")
        results[cname] = {wname: _eval_model(model, obs_stats, overlay_cfg, df,
                                             args.finrl_repo_path)
                          for wname, df in dfs.items()}
        print(cname, {w: round(m["sharpe"], 3) for w, m in results[cname].items()})

    best = select_robust_checkpoint(results)
    print("BEST (robust worst-case sharpe):", best)
    (sub / "validation_results.json").write_text(json.dumps(
        {"results": results, "best": best}, indent=2))


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run, expect pass**

Run: `python -m pytest student_submission/tests/test_validate.py -v`
Expected: 1 passed.

- [ ] **Step 5: Commit**

```bash
git add student_submission/validate.py student_submission/tests/test_validate.py
git commit -m "feat: multi-window OOS validation + robust checkpoint selection"
```

---

### Task 1.7: Full training run (GPU) + validation + overlay A/B

- [ ] **Step 1: Full training run on GPU**

```bash
python -m student_submission.train_ppo --total_timesteps 1500000 --device cuda --start_date 2013-01-01 --end_date 2018-12-31 --lam 5.0
```
Expected: produces `saved_agent.zip`, `obs_norm.npz`, `config.json`, and `checkpoints/ppo_*_steps.zip`. (If Task 0.4 said restrict, add `--restrict_universe student_submission/universe.json`.)

- [ ] **Step 2: Validate without overlay**

```bash
python -m student_submission.validate
```
Record per-window sharpe + the BEST checkpoint.

- [ ] **Step 3: Validate with overlay (A/B)**

```bash
python -m student_submission.validate --use_overlay
```
Compare worst-case sharpe and the 2020_crash drawdown vs. Step 2. **Set `overlay.enabled` in `config.json` to whichever wins** (keep overlay only if it improves worst-case without badly hurting calm windows).

- [ ] **Step 4: Promote the best checkpoint to `saved_agent.zip`**

If a checkpoint beats `final`, copy it:
```bash
python -c "import shutil; shutil.copy('student_submission/checkpoints/<BEST>.zip','student_submission/saved_agent.zip')"
```
(Replace `<BEST>` with the chosen checkpoint stem.)

- [ ] **Step 5: Commit artifacts**

```bash
git add student_submission/saved_agent.zip student_submission/obs_norm.npz student_submission/config.json student_submission/validation_results.json
git commit -m "feat: trained + validated PPO agent artifacts"
```

---

### Task 1.8: Finalize submission + end-to-end verification

**Files:**
- Create: `student_submission/metadata.json`

- [ ] **Step 1: Write `metadata.json`**

```json
{
  "name": "risk-aware-ppo",
  "algo": "PPO",
  "framework": "stable-baselines3",
  "observation": "official FinRL StockTradingEnv state (finrl.config.INDICATORS)",
  "inference": "cpu",
  "notes": "obs normalization + drawdown-penalty training + stateful risk overlay"
}
```

- [ ] **Step 2: Full test suite green**

Run: `python -m pytest student_submission/tests/ -v`
Expected: all unit tests pass.

- [ ] **Step 3: Required correctness command (must pass)**

```bash
python test.py --submission_dir student_submission --start_date 2017-01-01 --end_date 2017-03-31
```
Expected: prints metrics JSON, no error.

- [ ] **Step 4: Out-of-sample verification across the full hidden-style period**

```bash
python test.py --submission_dir student_submission --data_file trade_data_2019_2023.csv --start_date 2019-01-01 --end_date 2023-12-31
```
Expected: prints metrics; cumulative return + sharpe clearly beat the Task 0.5 baseline; max drawdown is controlled.

- [ ] **Step 5: Fresh-load robustness check** (simulates the grader copying only the folder)

```bash
python -c "from student_submission.submission import load_agent; import numpy as np; a=load_agent('student_submission'); print(type(a).__name__); print(a.act(np.zeros(a.action_dim if hasattr(a,'action_dim') and a.action_dim else 841)).shape)"
```
Expected: prints `RiskAwareAgent` and a valid action shape.

- [ ] **Step 6: Commit**

```bash
git add student_submission/metadata.json
git commit -m "chore: finalize submission metadata + verified end-to-end"
```

---

## Self-Review (completed during planning)

- **Spec coverage:** §1.2 frozen obs → normalization replicated in `act()` (Task 1.1/1.4) and obs untouched by wrapper (Task 1.3); §3.1 defensive act (Task 1.4); §3.2 overlay (Task 1.2); §3.3 normalization + reward + tuned PPO (Task 1.5); §3.4 multi-window selection (Task 1.6); §4 gates (Task 1.8); §6 ticker risk (Task 0.4). All covered.
- **Placeholder scan:** no TBD/TODO; every code step contains complete code; `<BEST>` in Task 1.7 Step 4 is a runtime value the operator substitutes from Step 2 output (documented), not a plan placeholder.
- **Type consistency:** `apply_obs_norm(obs, stats)`, `RiskOverlay(stock_dim,...).adjust(obs, action)`, `load_obs_norm` keys (`mean/var/clip_obs/epsilon`), `select_robust_checkpoint(results)`, and `config.json["overlay"]` keys are used identically across train, validate, and submission.

## Notes for Phase 2/3 (separate plan, after Phase 1 validation numbers)
- If a single MLP plateaus: try `sb3-contrib` `RecurrentPPO` (LSTM) or a custom attention feature extractor.
- If variance across seeds is high: ensemble (PPO + A2C + SAC), average actions in `act()`.
- Hyperparameter sweep (`learning_rate`, `ent_coef`, `lam`, overlay params) guided by the validation harness.
