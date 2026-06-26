# Risk-Aware PPO Trading Agent — FinRL Contest 2025 (Task 1)

Final project for **Stochastic Processes and Sampling Techniques for Reinforcement Learning** (Korea University).
A PPO stock-trading agent trained against the official FinRL `StockTradingEnv`, hardened for **out-of-sample robustness** rather than in-sample return.

> **Result: 1st place — cumulative reward 6.655** (FinRL Contest 2025 Task 1, course leaderboard).
> Selected model `union_rs_minimax` validation metrics: worst-yearly-return **+26.3%**, mean-yearly-return **+70.6%**, mean-yearly Sharpe **2.44** (best checkpoint at 850k/1.2M steps).

## Approach

The grading harness (`test.py`) is fixed and feeds a frozen 505-dim observation
(`1 + 2·84 + 4·84`, indicators: `macd, rsi_30, cci_30, dx_30`). All gains therefore
come from *how the policy is trained*, not from feature engineering:

- **Regime-aware risk reward shaping** — negative rewards amplified (α = 2.5) in
  high-turbulence / high-VIX regimes (training-only; never touches the grading env).
- **Anti-memorization** — each training episode starts at a random day so the policy
  can't condition on absolute date.
- **Minimax checkpoint selection** — keep the checkpoint maximizing the *worst* yearly
  return (+0.25 × mean yearly Sharpe) over 11 yearly windows (2013–2023).
- **VecNormalize parity** — observation normalization stats (`obs_norm.npz`) are
  re-applied at inference, since the evaluator feeds raw observations.
- **Robust inference** — `submission.py` is self-contained, CPU-only, with dimension
  adapters and a safe-hold fallback so a finished run never crashes to 0.

See [`docs/`](docs/) for the design spec and implementation plan, and
[`score_boost/RESEARCH_NOTES.md`](score_boost/RESEARCH_NOTES.md) for the
literature-grounded decision record (how the agent went from 3rd → 1st place overall).

## Layout

```
finrl_competition_starter/
  test.py                 # official grading harness (entry: submission.load_agent)
  setup_finrl_repo.py     # fetches the official FinRL_Contest_2025 env (not vendored here)
  verify_env.py           # sanity-checks the environment
  student_submission/
    submission.py         # robust ensemble inference wrapper (the deliverable)
    metadata.json         # model card
    members/union_rs_minimax/   # trained PPO policy + VecNormalize stats + config
    train_agent.py        # baseline trainer (VecNormalize + validation selection)
score_boost/
  train_risk_aware.py     # the trainer that produced union_rs_minimax (regime shaping)
  reward_wrappers.py      # RegimeDownside + DifferentialSharpe reward wrappers
  obs_wrappers.py         # stationary observation transform
  verify_matrix.py        # 9-window exit-0 / valid-JSON robustness check
  eval_oos.py             # score any model on the 2019–2023 holdout via the official test.py
  candidates/union_rs_minimax/   # source copy of the promoted model
docs/                     # design spec + implementation plan
```

## Setup (dependencies are referenced, not committed)

```bash
pip install -r finrl_competition_starter/requirements.txt

# 1) Fetch the official FinRL environment (~138MB, not stored in this repo)
python finrl_competition_starter/setup_finrl_repo.py

# 2) Download the market data into score_boost/data/
#    HuggingFace dataset: benstaf/nasdaq_2013_2023
#      - train_data_2013_2018.csv
#      - trade_data_2019_2023.csv
```

## Run

```bash
# Grade the submission with the official harness (run from inside the starter folder
# so the `student_submission` package imports correctly)
cd finrl_competition_starter
python test.py --submission_dir student_submission --start_date 2019-01-01 --end_date 2023-12-31
#   (see `python test.py --help` for all flags)

# Evaluate the model on the true 2019–2023 out-of-sample holdout
python score_boost/eval_oos.py --model_dir "<ABS_PATH>/score_boost/candidates/union_rs_minimax"

# Retrain the risk-aware agent from scratch
python score_boost/train_risk_aware.py   # see --help for flags (shaping, alpha, select_metric)
```

## Stack

`Python` · `PyTorch` · `Stable-Baselines3 (PPO)` · `sb3-contrib (RecurrentPPO)` · `Gymnasium` · `FinRL`
