# Competition Objective

The goal of this competition is to provide hands-on experience with deep reinforcement learning for quantitative trading using a realistic financial market environment.

Students are expected to:

- understand the structure of RL-based trading systems,
- design and train their own trading agents,
- experiment with different neural network architectures and RL algorithms,
- evaluate generalization performance on unseen market periods,
- and analyze the strengths and weaknesses of their approaches.

---

# File Structure

```text
finrl_actual_env_competition/
  setup_finrl_repo.py       # clones the official FinRL Contest 2025 GitHub repo
  test.py                   # fixed evaluator using the official FinRL environment
  requirements.txt
  README.md

  student_submission/
    __init__.py
    submission.py           # must define load_agent(model_dir)
    train_ppo.py            # simple PPO training script using the official FinRL environment
    metadata.json
    saved_agent.zip         # created after training
```

---

# Required Student Interface

Students must provide the following function in:

```text
student_submission/submission.py
```

```python
def load_agent(model_dir):
    return agent
```

The returned `agent` object must implement:

```python
agent.act(obs)
```

The evaluator will call:

```python
agent = load_agent(model_dir="student_submission")
action = agent.act(obs)
```

There is no `device` argument in the submission interface.

Evaluation is CPU-only.

If students train on GPU, their final submitted agent must still run on CPU.

---

# 1. Create Python Environment

## Windows CMD

```cmd
cd C:\Users\YOUR_NAME\Downloads\finrl_actual_env_competition

python -m venv .venv
.venv\Scripts\activate.bat

pip install -r requirements.txt
```

## Mac/Linux

```bash
cd ~/Downloads/finrl_actual_env_competition

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

---

# 2. Clone the Official FinRL GitHub Repository

Run:

```cmd
python setup_finrl_repo.py
```

This creates:

```text
official_repo_here/FinRL_Contest_2025/
```

The actual environment used for training and testing is:

```text
official_repo_here/FinRL_Contest_2025/
  Task_1_FinRL_DeepSeek_Stock/
    env_stocktrading.py
```

---

# 3. Train the Default PPO Agent

A simple PPO training script is provided in:

```text
student_submission/train_ppo.py
```

Run:

```cmd
python -m student_submission.train_ppo --start_date 2013-01-01 --end_date 2018-12-31 --total_timesteps 2000
```

After training, the model is saved as:

```text
student_submission/saved_agent.zip
```

Students may freely modify `train_ppo.py`, use another RL algorithm, or define a different neural network architecture.

---

# 4. Market Data Used by Training and Testing

By default, both `student_submission/train_ppo.py` and `test.py` load the same HuggingFace dataset:

```text
benstaf/nasdaq_2013_2023
```

The default file is:

```text
train_data_2013_2018.csv
```

This is a preprocessed NASDAQ stock trading dataset prepared for the FinRL environment. It includes OHLCV market data and common technical indicators such as `macd`, `rsi_30`, `cci_30`, `dx_30`, `vix`, and `turbulence`.

In the default `train_data_2013_2018.csv` file, there are:

```text
84 unique stock tickers
126,756 total rows
```

Example tickers include:

```text
AAPL, ADBE, AMD, AMZN, COST, CSCO, META, MSFT, NFLX, NVDA, QCOM, SBUX, TSLA
```

The evaluator first loads the full CSV file, then filters it using the dates passed through:

```cmd
--start_date
--end_date
```

For example, this command tests only the matching rows from 2017-01-01 through 2017-03-31:

```cmd
python test.py --submission_dir student_submission --start_date 2017-01-01 --end_date 2017-03-31
```

If you want to use your own prepared FinRL-compatible CSV instead of HuggingFace, pass:

```cmd
--local_csv path\to\your_data.csv
```

---

# 5. Test the Submission

Short test:

```cmd
python test.py --submission_dir student_submission --start_date 2017-01-01 --end_date 2017-03-31
```

Longer test:

```cmd
python test.py --submission_dir student_submission --start_date 2017-01-01 --end_date 2018-12-31
```

The instructor can change the test period by changing:

```cmd
--start_date
--end_date
```

The hidden evaluation period does not need to be disclosed to students.

---

# 6. If the Official FinRL Repository Is Somewhere Else

If `FinRL_Contest_2025` is not inside `official_repo_here/`, pass the repository path manually.

Training:

```cmd
python -m student_submission.train_ppo --finrl_repo_path C:\path\to\FinRL_Contest_2025 --start_date 2013-01-01 --end_date 2018-12-31 --total_timesteps 2000
```

Testing:

```cmd
python test.py --finrl_repo_path C:\path\to\FinRL_Contest_2025 --submission_dir student_submission --start_date 2017-01-01 --end_date 2017-03-31
```

---

# 7. Student Submission Rule

Students submit only:

```text
student_submission/
  submission.py
  saved_agent.zip
  metadata.json
```

They may include additional files inside `student_submission/` if their agent needs them, for example:

```text
student_submission/
  submission.py
  saved_agent.zip
  custom_network.py
  config.json
  metadata.json
```

However, the following must always work:

```cmd
python test.py --submission_dir student_submission --start_date 2017-01-01 --end_date 2017-03-31
```

---

# 8. What Students May Modify

Students may freely modify files inside:

```text
student_submission/
```

For example, they may change:

```text
student_submission/submission.py
student_submission/train_ppo.py
student_submission/custom_network.py
```

Students may implement:

```text
PPO
DQN
A2C
SAC
TD3
LSTM policy
Transformer policy
Attention-based policy
Custom PyTorch policy
```

as long as `load_agent(model_dir)` returns an object with `act(obs)`.

---

# 9. What Students Must Not Modify

Students should not modify:

```text
test.py
setup_finrl_repo.py
official_repo_here/FinRL_Contest_2025/
```

The instructor will use their own copy of `test.py` and hidden test dates for final evaluation.
