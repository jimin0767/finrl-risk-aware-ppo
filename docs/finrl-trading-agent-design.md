# FinRL Contest 2025 Task 1 — Risk-Aware PPO Trading Agent

**Date:** 2026-05-30
**Status:** Approved design, pending spec review
**Goal:** Win first place (or place highly) in a DRL trading competition evaluated with a fixed, unmodifiable `test.py` harness on a hidden 2019–2023 out-of-sample period.

---

## 1. Problem Definition & Constraints

### 1.1 The competition
- Train a deep-RL trading agent for the official FinRL Contest 2025 Task 1 stock-trading environment.
- Score = `20 + 80 * (N - Rank) / (N - 1)`. Every valid submission gets ≥ 20; the rest is pure ranking. A submission that fails to run may score 0.
- Final deadline **June 17th 23:59**. Optional weekly submissions (Wednesdays).
- Submit only the `student_submission/` folder. Minimum: `submission.py`, `saved_agent.zip`.

### 1.2 Hard constraints (non-negotiable, from the harness)
- **`test.py`, `setup_finrl_repo.py`, and `official_repo_here/` must not be modified.** The instructor uses their own `test.py` and hidden dates.
- **The observation space is frozen by `test.py`.** It always constructs the official `StockTradingEnv` with `tech_indicator_list = finrl.config.INDICATORS` (the 8 standard indicators: `macd, boll_ub, boll_lb, rsi_30, cci_30, dx_30, close_30_sma, close_60_sma`). Therefore:
  - State vector = `[cash] + prices(stock_dim) + shares_held(stock_dim) + 8_indicators × stock_dim`, length `1 + 2*stock_dim + 8*stock_dim`.
  - We **cannot** add sentiment/risk columns (the DeepSeek dataset variants) to the observation — doing so changes the input dimension and crashes inference. This is an RL-engineering problem, not a feature-engineering one.
- **Action space** = `Box(-1, 1, shape=(stock_dim,))`; the env does `actions = (action * hmax).astype(int)` with `hmax=100`. Negative = sell, positive = buy.
- **Reward** = `(end_total_asset - begin_total_asset) * reward_scaling` with `reward_scaling = 1e-4`.
- **`turbulence_threshold = None` in `test.py`** → the env's built-in "sell everything in a crash" safety net is **disabled**. The agent must manage crash risk itself.
- **Inference is CPU-only and deterministic.** `load_agent(model_dir)` returns an object with `act(obs)`.
- `env.reset()` → `(state, {})`; `env.step(a)` → `(state, reward, terminated, truncated, info)`. Metrics are computed by `test.py` from `env.asset_memory` (cumulative_return, sharpe, max_drawdown, final_portfolio_value).

### 1.3 Decisions taken (from brainstorming)
- **Evaluation assumption:** out-of-sample **2019–2023** (`trade_data_2019_2023.csv` exists in the HF dataset; the README's stated goal is generalization to unseen periods). Design for generalization and crash survival.
- **Compute:** GPU (CUDA) available for training; inference still CPU-only.
- **Ranking metric is unknown** → optimize **risk-adjusted return (Sharpe)** while keeping strong cumulative return and controlled drawdown. This dominates on most plausible metrics.
- **Strategy:** staged — build a correct, validated PPO core first; layer custom architecture / ensemble only if out-of-sample validation shows headroom.

### 1.4 Data
- HF dataset `benstaf/nasdaq_2013_2023`. Files: `train_data_2013_2018.csv` (default, ~84 tickers, balanced panel ≈ 1,509 days) and `trade_data_2019_2023.csv`, plus sentiment/risk variants (unusable, see §1.2). Base files only.

---

## 2. Architecture & Data Flow

```
2013–2018 train CSV ──► official StockTradingEnv
                          │
                    [reward-shaping wrapper]   (training only; obs UNCHANGED)
                          │
                    [VecNormalize obs]         (stats saved for inference)
                          │
                    tuned PPO (GPU) ──► checkpoints every ~100k steps
                          │
        validate.py: replay each checkpoint on 2019–2023 windows
                          │
              pick most ROBUST checkpoint ──► saved_agent.zip + obs_norm.npz
                          │
   submission.py: load_agent ──► RiskAwareAgent.act(obs):
                          │              1. normalize obs (saved stats)
                          │              2. PPO.predict(deterministic, cpu)
                          │              3. stateful risk overlay (crash protection)
                          │              4. defensive shape handling
                          ▼
              test.py (untouched) → return / Sharpe / drawdown
```

Guiding principle: the eval env is fixed, so all intelligence lives in **(a) how we train** and **(b) what `act()` does**.

---

## 3. Components

All new/modified files live in `student_submission/` (only that folder is submitted; docs and the official repo are not).

| File | Purpose | Depends on |
|------|---------|-----------|
| `submission.py` | `load_agent()` + `RiskAwareAgent` (normalize → predict → overlay → defensive) | `risk_overlay.py`, `obs_norm.npz`, `saved_agent.zip`, `config.json` |
| `train_ppo.py` | Training driver: build env, VecNormalize, reward wrapper, tuned PPO, checkpointing | `env_wrappers.py`, `test.py` helpers |
| `env_wrappers.py` | Reward-shaping gym wrapper (drawdown-penalized). **Training only.** | gymnasium |
| `risk_overlay.py` | Stateful volatility/drawdown → exposure scaler used inside `act()` | numpy |
| `validate.py` | Out-of-sample replay across 2019–2023 windows; model selection | `test.py` helpers |
| `config.json` | Hyperparameters + overlay params (reproducible inference) | — |
| `saved_agent.zip`, `obs_norm.npz`, `metadata.json` | Training outputs / submission artifacts | generated |

**Import note:** `test.py` imports the submission via `importlib.import_module("student_submission.submission")` from the project root, so intra-package imports use the relative form (`from .risk_overlay import ...`). `train_ppo.py`/`validate.py` reuse `test.py`'s `load_market_dataframe` and `make_official_finrl_env` (run via `python -m student_submission.train_ppo` from project root).

### 3.1 `submission.py` — `RiskAwareAgent.act(obs)`
1. **Normalize:** `clip((obs - mean) / sqrt(var + eps), -clip_obs, clip_obs)` using stats from `obs_norm.npz` (exact replica of SB3 `VecNormalize.normalize_obs`; no env reconstruction at inference).
2. **Predict:** `model.predict(norm_obs, deterministic=True)` on CPU.
3. **Risk overlay:** see §3.2.
4. **Defensive handling:** coerce to `float32`, flatten, validate length; wrap predict in try/except; on any failure return a safe action (e.g., zeros / liquidation) so a single bad step cannot zero the run.
- `load_agent(model_dir)` resolves all artifacts relative to `model_dir`; if `saved_agent.zip` is missing it falls back to a `ZeroAgent` (never crash).

### 3.2 `risk_overlay.py` — stateful crash protection
- Rationale: `turbulence_threshold=None` removes auto-liquidation, and `turbulence`/`vix` are **not** in the observation (not in `INDICATORS`). So the overlay must infer stress from the prices it can see.
- State: rolling buffer of the cross-sectional mean price (obs indices `1 … 1+stock_dim`), updated each `act()` call.
- Compute realized volatility and drawdown of that proxy → map to a stress factor `r ∈ [0, 1]` (0 = calm, 1 = extreme).
- Blend toward liquidation as stress rises: `final = (1 - r) * policy_action + r * (-1)`, clipped to `[-1, 1]`. Smoothly de-risks in a crash (e.g., 2020), returns control as markets calm.
- **This is a hypothesis to validate**, not dogma: parameters (`r` mapping, vol window, thresholds) are tuned on the 2019–2020 window; the overlay is kept only if it improves out-of-sample worst-case Sharpe / drawdown without unduly hurting calm-period returns.

### 3.3 `train_ppo.py` — training
- **Observation normalization (biggest single win):** `VecNormalize(norm_obs=True, norm_reward=True)`. Raw state mixes cash (~1e6) with indicators (~1); unnormalized, PPO barely learns (why the 2000-step baseline is ~random). Save `obs_rms.mean/var`, `clip_obs`, `epsilon` to `obs_norm.npz`.
- **Reward shaping (training only):** drawdown-penalized reward `r' = r - λ·max(0, drawdown)`. Nudges toward risk-adjusted behavior without diverging from raw growth. `λ` small and validated.
- **Algorithm + network:** SB3 PPO, `MlpPolicy` `net_arch=[256, 256]` (default `[64,64]` too small for the ~841-dim input). Tune `n_steps`, `batch_size`, `learning_rate`, `ent_coef`, `gae_lambda`, `n_epochs`, `clip_range`. GPU training, **0.5–3M timesteps**, checkpoint every ~100k.
- **Reproducibility:** fixed seeds; hyperparameters mirrored in `config.json`.

### 3.4 `validate.py` — out-of-sample model selection
- Train **only** on 2013–2018.
- Replay each checkpoint through `test.py`'s own functions on **multiple 2019–2023 sub-windows**: calm (2019), crash (2020 H1), recovery (2020 H2–2021), bear (2022).
- **Select the checkpoint robust across all windows** (best worst-case Sharpe / controlled max-drawdown), not the one that maxes a single window or training reward. Same harness tunes overlay params and `λ`.

---

## 4. Validation & Success Criteria

- **Correctness gate (must pass before any submission):** `python test.py --submission_dir student_submission --start_date 2017-01-01 --end_date 2017-03-31` runs without error, and the same on a 2019–2023 range.
- **Quality gate:** out-of-sample (2019–2023 windows) cumulative return and Sharpe clearly beat (a) the buy-and-hold baseline and (b) the untrained 2000-step PPO baseline, with max-drawdown controlled through the 2020 crash window.
- **Robustness gate:** no single validation window shows catastrophic loss; performance is stable across seeds.

---

## 5. Staged Roadmap (today → June 17)

- **Phase 0 — Setup & sanity:** venv + `requirements.txt`; run `setup_finrl_repo.py`; download data; **verify train vs. trade ticker sets match** (see §6); confirm GPU; run default `test.py` for a baseline number. (Recommend `git init` here for iterative version control.)
- **Phase 1 — Core agent:** §3 normalization + reward wrapper + tuned PPO + §3.4 validation + §3.1/§3.2 inference → first valid weekly submission beating baseline. **Priority.**
- **Phase 2 — Enhancements (only if validation shows headroom):** Recurrent PPO (LSTM) / attention policy; then ensemble (PPO + A2C + SAC), averaged actions; hyperparameter sweeps.
- **Phase 3 — Finalize:** select best-validated agent; full multi-window robustness check; package `student_submission/`; final `test.py` run on 2019–2023.

---

## 6. Key Risks & Mitigations

| Risk | Mitigation |
|------|-----------|
| **Ticker count differs** between 2013–2018 and 2019–2023 → input-dim mismatch → score 0 | Phase 0 verifies `tic` sets. If they differ, train on the intersection so the model dimension matches the likely test universe. Cannot recover ticker identity from the raw obs vector, so universe consistency is mandatory. |
| Overfitting to 2013–2018 | Out-of-sample model selection on 2019–2023 windows (§3.4); checkpoint selection has low capacity to overfit. |
| Crash wipeout (COVID 2020) | Stateful risk overlay (§3.2), validated on the 2020 window. |
| Inference crash during eval | Defensive `act()`, deterministic CPU predict, early + repeated end-to-end `test.py` runs, `ZeroAgent` fallback. |
| Over-aggressive reward shaping diverging from real metric | Keep `λ` small; validate against raw return/Sharpe. |
| Normalization stats mismatch between train and inference | Save exact `obs_rms`/`clip`/`eps`; unit-check that `act()`'s formula reproduces `VecNormalize.normalize_obs` on sample obs. |

---

## 7. Explicitly Out of Scope (YAGNI)

- LLM sentiment/risk features (cannot enter the frozen observation).
- Custom trading environment (forbidden, and unnecessary).
- Ensemble before the single-agent core is correct and validated.
- Any modification to `test.py` / official env.
