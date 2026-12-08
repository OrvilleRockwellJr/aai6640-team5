"""Daily model-complexity ablation (reports/ablation_plan_draft.md), arms A0-A7, scored on VA and TE only.

    python tools/run_ablation.py                   # train all arms (about 17 min), then bootstrap
    python tools/run_ablation.py --bootstrap-only  # bootstrap from results/ablation_daily_dists.csv, no training

Retrains the tuned weekly GARCH-LSTM-t in memory (to get the w_drift input, same as handoff.part3, but nothing in
results/part*.pkl is overwritten), then runs experiments.ablation_daily and writes
results/ablation_daily.csv, ablation_daily_seeds.csv, ablation_daily_summary.csv, ablation_daily_dists.csv,
ablation_daily_meta.json, ablation_daily_cost.csv (parameters, training time) and the paired day-block bootstrap in ablation_daily_bootstrap.csv
(with ablation_daily_bootstrap_meta.json: git commit, data fingerprint, sha256 of the dists file it read),
and the model-vs-Kalshi-market bootstrap on the same contracts in ablation_daily_market.csv (same meta).
"""
import argparse, hashlib, json, os, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import pandas as pd
from gaslab import pipeline as P, experiments as X, handoff as H

ap = argparse.ArgumentParser(); ap.add_argument("--bootstrap-only", action="store_true"); args = ap.parse_args()
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)


DISTS = Path("results/ablation_daily_dists.csv")


def git_state():
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "data", "gaslab", "tools"], capture_output=True, text=True).stdout.strip())
    return commit, dirty


def bootstrap(dists):
    n, seed = 5000, 0
    bt = X.ablation_bootstrap(dists, P.daily_contracts_with_prev().query("y == y"), n=n, seed=seed)
    bt.to_csv("results/ablation_daily_bootstrap.csv", index=False)
    commit, dirty = git_state()
    train_meta = json.load(open("results/ablation_daily_meta.json")) if Path("results/ablation_daily_meta.json").exists() else {}
    bmeta = dict(run_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"), git_commit=commit, uncommitted_changes=dirty,
                 data_fingerprint=H.fingerprint(), dists_file=DISTS.as_posix(), dists_sha256=hashlib.sha256(DISTS.read_bytes()).hexdigest(),
                 dists_rows=int(len(dists)), dists_models=int(dists.model.nunique()),
                 dists_dates=[str(dists.date.min().date()), str(dists.date.max().date())], test_end=P.TEST_END,
                 windows={"val": X.VA, "test": X.TE}, resamples=n, seed=seed, metrics=sorted(bt.metric.unique()),
                 dists_trained_at={k: train_meta.get(k) for k in ("run_utc", "git_commit", "uncommitted_changes", "data_fingerprint")})
    json.dump(bmeta, open("results/ablation_daily_bootstrap_meta.json", "w"), indent=1)
    print("\n=== paired day-block bootstrap, A - B (negative = A better), 5000 resamples ===")
    for split in ("val", "test"):
        print(f"\n--- {split} ---")
        print(bt.query("split == @split").drop(columns="split").round(4).to_string(index=False))
    mk = X.ablation_market(dists, P.daily_contracts_with_prev().query("y == y"), n=n, seed=seed)
    mk.to_csv("results/ablation_daily_market.csv", index=False)
    print("\n=== model vs Kalshi market on the same contracts (A = model, B = market), 5000 resamples ===")
    print(mk.round(4).to_string(index=False))


if args.bootstrap_only:
    bootstrap(pd.read_csv(DISTS, parse_dates=["date"])); sys.exit()

t0 = time.time()
META = Path("results/ablation_daily_meta.json")
prev = json.load(open(META)) if META.exists() else {}   # the run this one replaces
wcfg = json.load(open("results/weekly_cfg.json")) if Path("results/weekly_cfg.json").exists() else H.DEFAULT_WEEKLY_CFG
print(f"weekly model (tuned cfg {wcfg}), 3 seeds", flush=True)
w, _ = P.weekly_dataset()
weekly_mu = P.ensemble([P.run_weekly(w, head="t", seed=s, **wcfg) for s in X.SEEDS]).mu

print("daily ablation arms", flush=True)
ab = X.ablation_daily(weekly_mu, out="results")

commit, dirty = git_state()
meta = dict(run_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"), git_commit=commit, uncommitted_changes=dirty,
            data_fingerprint=H.fingerprint(), weekly_cfg=wcfg, lookback=7, seeds=list(X.SEEDS), windows={"val": X.VA, "test": X.TE},
            minutes=round((time.time() - t0) / 60, 1),
            previous_run={k: prev.get(k) for k in ("run_utc", "git_commit", "uncommitted_changes", "data_fingerprint")})
json.dump(meta, open(META, "w"), indent=1)

# cost of each LSTM arm: parameter count (same for every seed) and run_daily wall time per seed (machine-dependent)
cost = (ab["seeds"].query("split == 'val'").groupby("model", sort=False)
        .agg(params=("params", "first"), train_seconds_mean=("train_seconds", "mean"), train_seconds_sd=("train_seconds", "std"),
             epochs_mean=("epochs", "mean"), seeds=("seed", "size")).round(2).reset_index())
cost.to_csv("results/ablation_daily_cost.csv", index=False)
print("\n=== cost per arm ===\n" + cost.to_string(index=False))

cols = ["model", "split", "NLL", "CRPS", "MAE", "cov80", "cov95", "brier", "logloss", "accuracy", "n", "contracts"]
for split in ("val", "test"):
    print(f"\n=== {split}: x3 ensembles and baselines ===")
    print(ab["table"].query("split == @split")[[c for c in cols if c in ab["table"]]].round(4).to_string(index=False))
    print(f"\n=== {split}: per-seed mean / sd ===")
    s = ab["summary"].query("split == @split")
    print(s[["model", "NLL_mean", "NLL_std", "brier_mean", "brier_std", "logloss_mean", "logloss_std"]].round(4).to_string(index=False))
print("\n", meta)
bootstrap(ab["dists"])
