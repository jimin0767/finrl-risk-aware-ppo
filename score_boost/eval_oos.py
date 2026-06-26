"""
Out-of-sample evaluation harness (isolated experiment folder).

Reuses the OFFICIAL, unmodified test.py machinery from the starter project:
- same env construction (make_official_finrl_env)
- same metrics (compute_metrics)
- same single, cold get_indicators() call (-> 4 indicators, 505-dim)

It additionally evaluates on the TRUE holdout file trade_data_2019_2023.csv,
which the trained models never saw. This is the strongest available proxy for
the contest's hidden evaluation period.

Usage:
    python eval_oos.py --model_dir ../finrl_competition_starter/candidates/full64
    python eval_oos.py --model_dir ./ensemble_submission           # an ensemble
"""
from __future__ import annotations
import argparse, sys, statistics
from pathlib import Path
import numpy as np

# Point Python at the starter project so we can import the official evaluator and
# the student submission package, WITHOUT modifying anything there.
STARTER = Path(__file__).resolve().parent.parent / "finrl_competition_starter"
sys.path.insert(0, str(STARTER))

import importlib.util
import os

# The official test.py resolves the env via a path relative to CWD
# (official_repo_here/...). Run from the starter dir so that resolution works,
# without modifying any starter file.
os.chdir(STARTER)

from test import (  # official, unmodified evaluator
    load_market_dataframe, make_official_finrl_env, compute_metrics, get_indicators,
)

INDICATORS = list(get_indicators())  # single cold call -> 505-dim contract


def load_agent_from(model_dir: str):
    """Load an agent for an arbitrary model directory.

    Uses that directory's own submission.py if present (e.g. an ensemble folder);
    otherwise falls back to the canonical student_submission/submission.py and
    points its load_agent() at the model directory.
    """
    sub_path = Path(model_dir) / "submission.py"
    if not sub_path.exists():
        sub_path = STARTER / "student_submission" / "submission.py"
    spec = importlib.util.spec_from_file_location(f"sub_{abs(hash(str(sub_path)+model_dir))}", sub_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.load_agent(model_dir)


# (label, data_file, start, end) -- 2013-2018 is train data; 2019-2023 is true OOS.
PERIODS = [
    ("IS 2017",        "train_data_2013_2018.csv", "2017-01-01", "2017-12-31"),
    ("IS 2018",        "train_data_2013_2018.csv", "2018-01-01", "2018-12-31"),
    ("OOS 2019",       "trade_data_2019_2023.csv", "2019-01-01", "2019-12-31"),
    ("OOS 2020",       "trade_data_2019_2023.csv", "2020-01-01", "2020-12-31"),
    ("OOS 2021",       "trade_data_2019_2023.csv", "2021-01-01", "2021-12-31"),
    ("OOS 2022",       "trade_data_2019_2023.csv", "2022-01-01", "2022-12-31"),
    ("OOS 2023",       "trade_data_2019_2023.csv", "2023-01-01", "2023-12-31"),
    ("OOS 2019-2023",  "trade_data_2019_2023.csv", "2019-01-01", "2023-12-31"),
]


def run_period(agent, data_file, start, end):
    df = load_market_dataframe(split="train", data_file=data_file, local_csv=None,
                               start_date=start, end_date=end)
    env = make_official_finrl_env(df=df)
    obs, _ = env.reset()
    done = False
    while not done:
        action = agent.act(obs)
        obs, _, terminated, truncated, _ = env.step(np.asarray(action, dtype=np.float32))
        done = bool(terminated or truncated)
    return compute_metrics(env.asset_memory)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    args = ap.parse_args()

    agent = load_agent_from(args.model_dir)
    print(f"=== {args.model_dir}  (agent={type(agent).__name__}, indicators={len(INDICATORS)}) ===")
    oos_rets, oos_sharpes = [], []
    for label, data_file, s, e in PERIODS:
        m = run_period(agent, data_file, s, e)
        print(f"[{label:<13}] ret={m['cumulative_return']:+.4f} "
              f"sharpe={m['sharpe']:+.3f} maxDD={m['max_drawdown']:+.3f} "
              f"final=${m['final_portfolio_value']:,.0f}")
        if label.startswith("OOS") and "-" not in label:  # individual OOS years
            oos_rets.append(m["cumulative_return"])
            oos_sharpes.append(m["sharpe"])
    if oos_rets:
        print(f"--- OOS(2019..2023) mean return={statistics.mean(oos_rets):+.4f} "
              f"min={min(oos_rets):+.4f} mean sharpe={statistics.mean(oos_sharpes):+.3f}")


if __name__ == "__main__":
    main()
