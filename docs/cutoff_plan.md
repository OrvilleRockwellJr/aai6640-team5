# 計畫：載入資料時就截在 2026-10-19（尚未實作）

撰寫日期 2026-12-04。**狀態：只有計畫，沒有動程式碼。** 這個改動會影響 Part 2–4、`service`、daily-update bot 和 demo，
要等 Orville 同意後另開 branch 和 PR 實作，不在 `yiting/ablation` 上做。

## 目標

研究用的程式碼（`pipeline`、`experiments`、`handoff`、notebooks、ablation）在**載入資料時**就只看得到 ≤ 2026-10-19
（`TEST_END`，TE 最後一天）的資料。之後的資料只有兩個入口：

1. `experiments.holdout_index()`：維持現有的 `FROZEN.json` 檢查和 `results/holdout_access.log` 紀錄。
2. `data.live_access(reason)`：給 bot、service 和 demo 用，每次呼叫也寫進 `holdout_access.log`，標成 `live`。

## 已決定

| 問題 | 決定 | 理由 |
|---|---|---|
| bot 怎麼讀最新資料 | **用 `live_access`** | bot 每天要用今天為止的資料預測明天；`holdout_index()` 在沒有 `FROZEN.json` 時會拒絕，只靠它 bot 會壞掉。 |
| `tools/build_history.py` 的 `heldout()` | **走 live**（維持現狀） | 截斷的話 demo 頁的歷史會少一段。注意：它仍會把 HO 日期的預測與實際值寫進 `docs/history.json`，這些不能當成 holdout 評分。 |

## 要改的檔案

| 檔案 | 改動 |
|---|---|
| `gaslab/data.py` | 新增 `CUTOFF = "2026-10-19"`。`load_fred`、`load_aaa_daily`、`daily_contracts` 預設只回傳 ≤ CUTOFF 的列（FRED、AAA 依日期；合約依結算日；open book 和 holdout book 依 ticker 併入，跟著截掉）。要讀之後的資料必須傳 access token；token 只能由 `holdout_index()` 或 `live_access()` 產生。 |
| `gaslab/pipeline.py` | `TEST_END = D.CUTOFF`，只保留一個來源。`weekly_dataset`、`daily_dataset`、`daily_contracts_with_prev` 加 `access=` 參數往下傳。 |
| `gaslab/experiments.py` | `holdout_index()` 通過檢查後發 token，或新增 `holdout_data(purpose)`，在內部呼叫 `holdout_index()`。 |
| `gaslab/handoff.py` | `fingerprint()` **不改**（這樣才能跟舊指紋比）；`results/part*.pkl` 的快取 key 另外加上 CUTOFF，否則截斷前做好的 pkl 指紋相同，會被直接沿用。Part 1 資料報告分開列出原始資料和截斷後的最後日期。 |
| `gaslab/service.py`（`train`、`forecast`） | 改用 `live_access`。 |
| `tools/update_daily.py`、`tools/build_history.py`、`export_demo.py` | 改用 `live_access`。 |

## 對 Part 2–4 的影響（推論，實作時要驗證）

- **Daily 的數字應該不變。** 特徵都只往回看，split 本來就截在 `TEST_END`。週模型在 10-12 及以前的預測不受影響，
  而週預測會往後移 2 天才用在 daily，所以 TE 期間的 `w_drift` 也不變。實作後要跑一次，確認完全相等。
- **Weekly 的數字會變，這是在修一個既有的漏洞：**
  - `weekly_stage1` 的 test 用 `WTE`（到 2027-12-31），`plot_pit`、`error_by_regime` 也一樣，目前會計入 10-19 之後的 5 週。
  - t = 2026-10-19 那一週的 target 用的是 10-26 的零售價，落在 HO 裡。
  - 截斷後這 6 列沒有 target，weekly test 的 n 會變小。
  - `weekly_on_kalshi` 會少 21 筆 10-19 之後的 KXAAAGASW 合約。
- Part 1 報告的 `aaa_last` 會變成 2026-10-19（如果改走截斷後的 loader）。

## 對 bot 和 demo 的影響

用 `live_access` 之後行為完全不變（`daily-update.yml`、`weekly-retrain.yml`、`service.forecast/train`、demo 頁），
只是 `holdout_access.log` 會多出 `live` 紀錄。若 log 太吵，可以改成只在 token 第一次產生時寫一筆。

## 限制

這是防止不小心讀到，不是真正的鎖。直接用 `pd.read_csv("data/...")` 還是能繞過，例如 `handoff.part1`
（直接讀 `fred.csv`、`kalshi_markets.csv`）和 `add-data.yml`。

## 實作順序

1. 新 branch（從 main，或等 `yiting/ablation` 合併後再開）。
2. 實作上面的改動。
3. 驗證：daily 的 Part 2–4 數字和 ablation 結果完全相等；weekly 的變化逐列列出。
4. bot 用 `--offline` 跑一次 `tools/update_daily.py`，確認預測不變。
5. 開 PR，請 Orville review。
