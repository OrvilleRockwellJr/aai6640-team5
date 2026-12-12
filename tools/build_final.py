"""Builds docs/final.json (post-midterm results shown in the Juroom 'Final project' view) from files in results/.
    python tools/build_final.py
Numbers are read from results/ablation_daily.csv and results/diagnostics_near_money.csv; nothing is typed by hand.
Window = TE (Aug 20 - Oct 19 2026), development data. The protected holdout (Oct 20 - Nov 20) is not read here."""
import json
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"

abl = pd.read_csv(R / "ablation_daily.csv")
abl = abl[abl.split == "test"]
keep = ["A0 Persistence", "A0 Momentum", "A0 Daily ECM", "A1 GARCH(1,1)-t alone", "A2 Gaussian LSTM (x3)",
        "A3 Student-t LSTM, no GARCH (x3)", "A4 Student-t LSTM + GARCH feature, no anchor (x3)",
        "A5 GARCH-LSTM-t (main) (x3)", "A6 GARCH-LSTM-t, no w_drift (x3)"]
rows = []
for m in keep:
    r = abl[abl.model == m].iloc[0]
    f = lambda c, d=4: None if pd.isna(r[c]) else round(float(r[c]), d)
    rows.append(dict(model=m.replace(" (x3)", ""), crps=f("CRPS"), nll=f("NLL"), brier=f("brier"), cov80=f("cov80", 3),
                     mae_cents=None if pd.isna(r["MAE"]) else round(float(r["MAE"]) * 100, 1)))

nm = pd.read_csv(R / "diagnostics_near_money.csv")
nm = nm[nm.split == "TE"]
bins = []
for b in nm[nm.signal == "Model (A5)"].bin:
    g = lambda s: nm[(nm.signal == s) & (nm.bin == b)].iloc[0]
    bins.append(dict(bin=b, contracts=int(g("Model (A5)").contracts), model=round(float(g("Model (A5)").accuracy), 3),
                     persistence=round(float(g("Persistence").accuracy), 3), market=round(float(g("Kalshi market").accuracy), 3)))
def overall(sig):
    g = nm[nm.signal == sig]; return float((g.accuracy * g.contracts).sum() / g.contracts.sum())
out = dict(
    window="Aug 20 - Oct 19, 2026 (61 settlement days; development data, not the final test)",
    ablation=rows, near_money=bins,
    overall=dict(model=round(overall("Model (A5)"), 3), persistence=round(overall("Persistence"), 3), market=round(overall("Kalshi market"), 3)),
    holdout=dict(window="Oct 20 - Nov 20, 2026 (minus Nov 4-7)", frozen=(R / "FROZEN.json").exists()),
    video=dict(url="media/team5-ethics-societal-impact.mp4", page="video.html", minutes=14.04))
(ROOT / "docs" / "final.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out["overall"]), len(rows), "ablation rows,", len(bins), "bins; holdout frozen:", out["holdout"]["frozen"])
