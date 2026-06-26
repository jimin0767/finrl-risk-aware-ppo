"""
Track 5: wide verification matrix via the REAL test.py.

Copies a candidate submission dir into the starter folder as a temp submission,
then runs the official, unmodified test.py across many windows on BOTH data files
(2013-2018 train file and 2019-2023 trade file). Requires exit 0 + valid JSON on
every window -- this is the "never score 0" guarantee under the hidden grader.

Usage: python verify_matrix.py <submission_dir_under_score_boost>
  e.g. python verify_matrix.py final_ensemble_submission
"""
import sys, os, json, shutil, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
STARTER = HERE.parent / "finrl_competition_starter"
PY = STARTER / ".venv" / "Scripts" / "python.exe"

# (data_file, start, end). Default file = train_data_2013_2018; trade file = 2019-2023.
WINDOWS = [
    ("train_data_2013_2018.csv", "2017-01-01", "2017-03-31"),
    ("train_data_2013_2018.csv", "2018-01-01", "2018-12-31"),
    ("train_data_2013_2018.csv", "2018-10-01", "2018-12-31"),  # bear quarter
    ("train_data_2013_2018.csv", "2014-06-01", "2014-06-30"),  # micro window
    ("train_data_2013_2018.csv", "2013-01-01", "2013-03-31"),
    ("trade_data_2019_2023.csv", "2020-01-01", "2020-12-31"),  # COVID crash year
    ("trade_data_2019_2023.csv", "2022-01-01", "2022-12-31"),  # bear year
    ("trade_data_2019_2023.csv", "2022-04-01", "2022-06-30"),  # bear quarter
    ("trade_data_2019_2023.csv", "2023-01-01", "2023-12-31"),
]


def main():
    sub = sys.argv[1]
    src = HERE / sub
    if not src.exists():
        print(f"ERROR: {src} not found"); sys.exit(1)
    tmp = STARTER / "_verify_matrix_tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(src, tmp)
    local_data = HERE / "data"
    n_ok = n_fail = 0
    try:
        print(f"=== verify_matrix: {sub} ===")
        print(f"{'data_file':32s} {'window':25s} {'exit':>4} result")
        for data_file, s, e in WINDOWS:
            # Use the local copy of the data file to avoid HF network calls.
            local_csv = local_data / data_file
            cmd = [str(PY), "test.py", "--submission_dir", "_verify_matrix_tmp",
                   "--start_date", s, "--end_date", e]
            if local_csv.exists():
                cmd += ["--local_csv", str(local_csv)]
            r = subprocess.run(cmd, cwd=str(STARTER), capture_output=True, text=True)
            out = r.stdout
            i, j = out.find("{"), out.rfind("}")
            ok = (r.returncode == 0 and i >= 0 and j > i)
            if ok:
                try:
                    m = json.loads(out[i:j+1])
                    res = f"ret={m['cumulative_return']:+.3f} sharpe={m['sharpe']:+.2f} dd={m['max_drawdown']:+.3f} days={m['num_days']}"
                    n_ok += 1
                except Exception as ex:
                    ok = False; res = f"JSON parse fail: {ex}"
            if not ok:
                n_fail += 1
                tail = (out + r.stderr).strip().splitlines()[-1:] if (out or r.stderr) else ["(no output)"]
                res = "FAIL: " + (tail[0][:80] if tail else "?")
            print(f"{data_file:32s} {s+'..'+e:25s} {r.returncode:>4} {res}")
        print(f"\n=== {n_ok} OK, {n_fail} FAIL ===")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
