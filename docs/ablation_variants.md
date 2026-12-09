# Stage 3 Ablation（A0–A7）：盤點摘要

檢查日期 2026-12-03，2026-12-04 逐條對照程式碼複核。只做唯讀檢查，沒有訓練模型。`yiting/ablation` 與 `origin/main` 同步（`2f76e5c`，0 ahead / 0 behind）。
程式碼來源：`origin/ablation-daily`（`ada1f4f`）。**`main`（`2f76e5c`）裡沒有 A0–A7、`holdout_index()` 或 `TEST_END`**，見文末「待決定」。

## 1. 變體定義（`gaslab/experiments.py` 的 `ABLATION_ARMS`、`ABLATION_PAIRS`）

| 變體 | 跟誰比、改了哪個元件 | 要回答的問題 |
|---|---|---|
| A0 Persistence / Momentum / Daily ECM | 非 LSTM 基準（`P.daily_baselines`），不訓練神經網路 | 主模型有沒有贏過簡單基準？（A5 對 A0 Daily ECM） |
| A1 GARCH(1,1)-t alone | 只用 GARCH 波動度，平均數設為 0，沒有 LSTM | LSTM 在 GARCH 之上有沒有加分？（A5 對 A1） |
| A2 Gaussian LSTM | head=`gauss`，不放 `garch_sd` | 最簡單的 LSTM，作為比較起點 |
| A3 Student-t LSTM, no GARCH | 對 A2：Gaussian 換成 Student-t（`t_nog`） | 厚尾分佈有沒有幫助？（A3 對 A2） |
| A4 + GARCH feature, no anchor | 對 A3：`garch_sd` 當成一般的標準化特徵加入（`t_feat`） | GARCH 當特徵有沒有幫助？（A4 對 A3） |
| A5 GARCH-LSTM-t（主模型） | 對 A4：scale 錨定在原始 `garch_sd`（head=`t`） | 錨定 scale 有沒有幫助？（A5 對 A4）；所有 GARCH 元件合起來呢？（A5 對 A3） |
| A6 no w_drift | 對 A5：拿掉每週模型的漂移輸入 `w_drift` | 每週模型輸入有沒有幫助？（A5 對 A6） |
| A7 single seed | 對 A5：x3 seed ensemble 換成只用 seed 0（沒有另外定義，直接取 A5 的 seed 0 結果） | 三個 seed 平均有沒有幫助？ |

## 2. 時間窗（`experiments.py`、`pipeline.py`）

| 切分 | 日期 | 用途 |
|---|---|---|
| Train | 至 2026-06-30（`D_SPLIT.train_end`） | 訓練 LSTM、GARCH 參數、ECM、Scaler |
| VA | 2026-07-01 – 2026-08-19 | early stopping、選模型（50 天，913 筆合約） |
| TE | 2026-08-20 – 2026-10-19 | 開發用（61 天，1107 筆合約） |
| **受保護 HO** | 2026-10-20 – 2026-11-20，排除 11-04–11-07 | 不讀取、不訓練、不評估 |

結論：TE 的最後一天 10-19 早於 HO 的第一天 10-20，**兩者不重疊**。每週模型的切分是 train 到 2022-12-31，val 到 2024-12-31，也在 HO 之前。

## 3. 可能碰到受保護 window 的地方

| 嚴重度 | 位置 | 問題 |
|---|---|---|
| 高 | `main` 的 `pipeline.split_masks`：`te = idx > val_end` | 沒有上限，在 main 上 test 會包含 HO。只有 ablation-daily 有 `TEST_END` 上限。 |
| 高 | `model/`（`meta.json` 寫 trained_through 2026-11-03）、`service.train()`、`weekly-retrain.yml` | 訓練資料包含 HO，而且每週重訓還會繼續往後延。ablation 不能使用這些。 |
| 高 | `tools/build_history.py:54` | 迴圈範圍是 `d.index > val_end`，沒有上限，會在 `docs/history.json` 寫出 HO 日期的預測和實際值。 |
| 中 | `tools/update_daily.py`、`daily-update.yml` | 從 11-09 起每天寫入預測和實際值，涵蓋 HO 的後段。 |
| 中 | `experiments.WTE = 2025-01-01..2027-12-31`（`weekly_stage1`、`plot_pit`、`error_by_regime`） | 每週模型的 test 評估範圍涵蓋 HO 的週次。這不在 ablation 的流程裡，但仍是漏洞。 |
| 中 | `tools/backtest_nov2026/`、`tools/fetch_kalshi_history.py` | 前者已經對 11-04–07 評分，所以這幾天被排除；後者的預設範圍就是 HO。 |
| 低 | `data.daily_frame`、`data.daily_contracts`（會併入 `kalshi_holdout_book.csv`） | 會把整個資料檔讀進記憶體，包含 HO，但 ablation 只在 VA/TE 切片評分。若規則嚴格到「連讀取都不行」，載入時就要先截在 10-19。 |
| 注意 | `results/holdout_access.log`（未追蹤） | 有一筆 2026-11-29T04:21Z `REFUSED` 紀錄，purpose 欄是空的，表示有人呼叫過 `holdout_index()`，但被鎖擋下。CHANGES 檔說這個 log 會被追蹤（committed），實際上從未 commit。（12-04 更新：已於 233bb8d commit 為稽核紀錄） |

ablation 本身（`ablation_daily`、`ablation_bootstrap`）：訓練截至 06-30；GARCH、ECM、Scaler 只用 train 資料；評分只用 VA/TE 切片；`dists` 輸出到 10-19 為止。**沒有發現 ablation 讀取 HO 來訓練或評分。**

## 4. 一致性檢查

| 項目 | 結果 |
|---|---|
| Windows | 一致：所有變體都用 VA/TE，每個變體都是 n=50/61 天、913/1107 筆合約。 |
| Seed | A2–A6 都用 `SEEDS=range(3)` 再取 x3 ensemble。A0/A1 沒有 seed（決定性模型）。A7 = A5 的 seed 0。 |
| 前處理 | 共用 `daily_dataset`，lookback 都是 7。**刻意的差異**：A2/A3 沒有 `garch_sd`；A4 的 `garch_sd` 有標準化；A5 保留原始值。A0 ECM 使用 `ECM_D` 的 dropna 樣本，不是 LSTM 序列，但評分天數相同。 |
| 指標（點估計） | 每個變體都有 Brier、NLL、CRPS、cov80（80% coverage）。CRPS 用蒙地卡羅計算（n=2000，seed 0）。**只有 80% coverage，沒有 95%。** A7 不在 `ablation_daily.csv`，要從 `ablation_daily_seeds.csv` 的 A5 seed 0 列取。 |
| 指標（bootstrap） | **不一致：只有 NLL、Brier、logloss，沒有 CRPS 和 coverage。** |
| 重現性 | `ablation_daily_meta.json`：`git_commit 2ff2486`、`uncommitted_changes: true`，資料指紋 `19756a31056d`。之後 main 有 11-29 到 12-03 的每日更新，所以重跑前要先固定資料版本。 |
| 市場基準 | VA 只有 122 筆合約（7 天）有 bid/ask，不能和模型的 913 筆直接比較；TE 是 1105 筆，比模型少 2 筆。 |

## 5. Paired day-block bootstrap

**有實作**：`experiments.ablation_bootstrap`（ablation-daily），整天一起重抽樣，兩個模型用同一組抽樣天，5000 次，可以只跑 bootstrap（`tools/run_ablation.py --bootstrap-only`），結果在 `results/ablation_daily_bootstrap.csv`（8 組比較 × 3 個指標 × 2 個 split）。main 上另有較舊的 `evaluate.event_bootstrap`，只算 accuracy/Brier。兩者都沒有納入 seed 間的訓練變異。

## 限制

1. **TE 不是無偏的樣本外估計。** TE（2026-08-20 – 2026-10-19）在 Part 2–4 已經被看過很多次，`experiments.py` 也把它當成開發資料。ablation 在 TE 上的數字只能當開發期的比較，不能當成樣本外表現。
2. **bootstrap 沒有納入 seed 之間的訓練變異。** paired day-block bootstrap 只重抽評分天，模型固定為 x3 seed ensemble（A7 固定為 seed 0）。信賴區間只反映評分樣本的變異，沒有反映重新訓練（換 seed）造成的變異，所以實際的不確定性會比區間顯示的大。

## 待決定

1. `yiting/ablation` 是從 main 開的，但 A0–A7 和 HO 鎖都只在 `ablation-daily`。要把 `ablation-daily` 合併或 rebase 進來，還是開 PR 先合進 main？
2. bootstrap 要不要補上 CRPS 和 coverage？
3. 「不能讀取」要不要嚴格到資料載入時就截在 2026-10-19？
4. TE 已經在 Part 2–4 被看過很多次（`experiments.py` 註解自己也說要當成開發資料），ablation 的結論要不要寫明「TE 不是無偏的樣本外估計」？
