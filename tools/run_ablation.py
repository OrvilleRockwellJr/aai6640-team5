"""Daily model-complexity ablation (reports/ablation_plan_draft.md), arms A0-A7, scored on VA and TE only.

    python tools/run_ablation.py

Retrains the tuned weekly GARCH-LSTM-t in memory (to get the w_drift input, same as handoff.part3, but nothing in
results/part*.pkl is overwritten), then runs experiments.ablation_daily and writes
results/ablation_daily.csv, ablation_daily_seeds.csv, ablation_daily_summary.csv and ablation_daily_meta.json.
"""
import json, os, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import pandas as pd
from gaslab import pipeline as P, experiments as X, handoff as H

t0 = time.time()
wcfg = json.load(open("results/weekly_cfg.json")) if Path("results/weekly_cfg.json").exists() else H.DEFAULT_WEEKLY_CFG
print(f"weekly model (tuned cfg {wcfg}), 3 seeds", flush=True)
w, _ = P.weekly_dataset()
weekly_mu = P.ensemble([P.run_weekly(w, head="t", seed=s, **wcfg) for s in X.SEEDS]).mu

print("daily ablation arms", flush=True)
ab = X.ablation_daily(weekly_mu, out="results")

commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "data", "gaslab"], capture_output=True, text=True).stdout.strip())
meta = dict(run_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"), git_commit=commit, uncommitted_changes=dirty,
            data_fingerprint=H.fingerprint(), weekly_cfg=wcfg, lookback=7, seeds=list(X.SEEDS), windows={"val": X.VA, "test": X.TE},
            minutes=round((time.time() - t0) / 60, 1))
json.dump(meta, open("results/ablation_daily_meta.json", "w"), indent=1)

pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)
cols = ["model", "split", "NLL", "CRPS", "MAE", "cov80", "brier", "logloss", "accuracy", "n", "contracts"]
for split in ("val", "test"):
    print(f"\n=== {split}: x3 ensembles and baselines ===")
    print(ab["table"].query("split == @split")[[c for c in cols if c in ab["table"]]].round(4).to_string(index=False))
    print(f"\n=== {split}: per-seed mean / sd ===")
    s = ab["summary"].query("split == @split")
    print(s[["model", "NLL_mean", "NLL_std", "brier_mean", "brier_std", "logloss_mean", "logloss_std"]].round(4).to_string(index=False))
print("\n", meta)
