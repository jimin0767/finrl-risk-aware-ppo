"""
Fixed evaluation script.

Important:
- This file uses the official FinRL GitHub environment directly:
  official_repo_here/FinRL_Contest_2025/Task_1_FinRL_DeepSeek_Stock/env_stocktrading.py

- This file does NOT define a custom environment.
- This file has NO --device option.
- Evaluation always loads the submitted agent on CPU via load_agent(model_dir).
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset


def add_official_finrl_env_to_path(finrl_repo_path: str | None = None):
    """
    Add the official Task 1 folder to sys.path.

    Default expected path:
      official_repo_here/FinRL_Contest_2025/Task_1_FinRL_DeepSeek_Stock
    """

    if finrl_repo_path is None:
        repo_root = Path("official_repo_here") / "FinRL_Contest_2025"
    else:
        repo_root = Path(finrl_repo_path)

    task1_dir = repo_root / "Task_1_FinRL_DeepSeek_Stock"
    env_file = task1_dir / "env_stocktrading.py"

    if not env_file.exists():
        raise FileNotFoundError(
            "Official FinRL env_stocktrading.py was not found.\n"
            f"Expected: {env_file}\n\n"
            "Run first:\n"
            "  python setup_finrl_repo.py\n\n"
            "or pass:\n"
            "  --finrl_repo_path C:\\path\\to\\FinRL_Contest_2025"
        )

    sys.path.insert(0, str(task1_dir))
    return task1_dir


def load_official_stock_env_class(finrl_repo_path: str | None = None):
    add_official_finrl_env_to_path(finrl_repo_path)
    from env_stocktrading import StockTradingEnv
    return StockTradingEnv


def get_indicators():
    """
    Use FinRL's official indicator list when available.
    The official train_ppo.py imports INDICATORS from finrl.config.
    """
    try:
        from finrl.config import INDICATORS
        return list(INDICATORS)
    except Exception:
        # Minimal fallback matching common FinRL columns.
        # This is not an environment replacement; it only selects dataframe columns.
        return ["macd", "rsi_30", "cci_30", "dx_30"]


def load_market_dataframe(
    split: str,
    data_file: str,
    local_csv: str | None,
    start_date: str,
    end_date: str,
):
    """
    Load market data.

    Default follows the official Task 1 training style:
      load_dataset("benstaf/nasdaq_2013_2023", data_files=...)

    Students/instructor may also pass --local_csv if they have a prepared
    FinRL-compatible CSV.
    """

    if local_csv is not None:
        df = pd.read_csv(local_csv)
    else:
        dataset = load_dataset(
            "benstaf/nasdaq_2013_2023",
            data_files=data_file,
            split=split,
        )
        df = pd.DataFrame(dataset)

    if df.columns[0] not in ["date", "tic"]:
        # Official train_ppo.py does:
        # train = train.set_index(train.columns[0])
        # train.index.names = ['']
        # Here we keep the column but normalize below.
        pass

    if "date" not in df.columns:
        # Some FinRL-preprocessed files have the first unnamed/index column.
        first_col = df.columns[0]
        if first_col.lower() in ["", "index", "unnamed: 0", "day"]:
            df = df.drop(columns=[first_col])

    if "date" not in df.columns:
        raise ValueError(
            "Could not find a 'date' column in the market dataframe. "
            "Please provide a FinRL-compatible local CSV using --local_csv."
        )

    df["date"] = pd.to_datetime(df["date"])
    df = df[
        (df["date"] >= pd.to_datetime(start_date))
        & (df["date"] <= pd.to_datetime(end_date))
    ].copy()

    if df.empty:
        raise ValueError(
            f"No data after date filtering: start_date={start_date}, end_date={end_date}"
        )

    df = df.sort_values(["date", "tic"]).reset_index(drop=True)

    unique_dates = sorted(df["date"].unique())
    day_map = {d: i for i, d in enumerate(unique_dates)}
    df["day"] = df["date"].map(day_map)

    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    df = df.set_index("day")

    return df


def make_official_finrl_env(
    df: pd.DataFrame,
    finrl_repo_path: str | None = None,
):
    """
    Create the official StockTradingEnv from FinRL GitHub.
    No custom environment is used here.
    """

    StockTradingEnv = load_official_stock_env_class(finrl_repo_path)
    indicators = get_indicators()

    missing = [col for col in indicators if col not in df.columns]
    if missing:
        raise ValueError(
            "The dataframe does not contain the required FinRL indicator columns:\n"
            f"{missing}\n\n"
            "Use the official preprocessed dataset, or pass a compatible --local_csv."
        )

    stock_dim = len(df.tic.unique())
    state_space = 1 + 2 * stock_dim + len(indicators) * stock_dim

    env_kwargs = {
        "hmax": 100,
        "initial_amount": 1_000_000,
        "num_stock_shares": [0] * stock_dim,
        "buy_cost_pct": [0.001] * stock_dim,
        "sell_cost_pct": [0.001] * stock_dim,
        "reward_scaling": 1e-4,
        "state_space": state_space,
        "stock_dim": stock_dim,
        "tech_indicator_list": indicators,
        "action_space": stock_dim,
    }

    env = StockTradingEnv(df=df, **env_kwargs)
    return env


def compute_metrics(asset_memory):
    values = np.asarray(asset_memory, dtype=np.float64)

    if len(values) == 0:
        return {
            "cumulative_return": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "final_portfolio_value": 0.0,
            "num_days": 0,
        }

    cumulative_return = values[-1] / values[0] - 1.0

    if len(values) > 1:
        returns = values[1:] / values[:-1] - 1.0
        sharpe = np.sqrt(252) * returns.mean() / (returns.std() + 1e-12)
    else:
        sharpe = 0.0

    running_max = np.maximum.accumulate(values)
    drawdown = values / (running_max + 1e-12) - 1.0

    return {
        "cumulative_return": float(cumulative_return),
        "sharpe": float(sharpe),
        "max_drawdown": float(drawdown.min()),
        "final_portfolio_value": float(values[-1]),
        "num_days": int(len(values)),
    }


def evaluate_agent(env, agent):
    obs, info = env.reset()
    done = False

    while not done:
        action = agent.act(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        done = bool(terminated or truncated)

    return compute_metrics(env.asset_memory)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--submission_dir", type=str, default="student_submission")
    parser.add_argument("--start_date", type=str, required=True)
    parser.add_argument("--end_date", type=str, required=True)

    parser.add_argument(
        "--finrl_repo_path",
        type=str,
        default=None,
        help="Path to official FinRL_Contest_2025 repo. If omitted, uses official_repo_here/FinRL_Contest_2025.",
    )

    parser.add_argument(
        "--data_file",
        type=str,
        default="train_data_2013_2018.csv",
        help="HuggingFace file inside benstaf/nasdaq_2013_2023.",
    )

    parser.add_argument(
        "--split",
        type=str,
        default="train",
        help="HuggingFace split name.",
    )

    parser.add_argument(
        "--local_csv",
        type=str,
        default=None,
        help="Optional local FinRL-compatible CSV. If set, HuggingFace loading is skipped.",
    )

    args = parser.parse_args()

    sys.path.insert(0, str(Path(".").resolve()))

    submission = importlib.import_module(f"{args.submission_dir}.submission")

    if not hasattr(submission, "load_agent"):
        raise AttributeError(
            f"{args.submission_dir}/submission.py must define load_agent(model_dir)."
        )

    agent = submission.load_agent(model_dir=args.submission_dir)

    df = load_market_dataframe(
        split=args.split,
        data_file=args.data_file,
        local_csv=args.local_csv,
        start_date=args.start_date,
        end_date=args.end_date,
    )

    env = make_official_finrl_env(
        df=df,
        finrl_repo_path=args.finrl_repo_path,
    )

    metrics = evaluate_agent(env, agent)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
