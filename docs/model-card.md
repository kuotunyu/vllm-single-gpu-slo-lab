# Model card（量測卡，2026-09-12；W2、W3、W4 三軸的結果都已填入）

## 這份 card 描述什麼

這份卡片記錄 Qwen3-8B（BF16／FP8／AWQ／GPTQ-Int4）與 Qwen3-4B（none／n-gram／EAGLE-3）在**一張與 Windows 桌面共用的 RTX 4090** 上、SLO 約束下的容量、能耗、品質與流量控制量測。`make reproduce` 會從已提交的紀錄重建分析表、圖與執行清單。W2 的重新解析另有比較紀錄，重跑該步驟所需的 `per_request_lifecycle_metrics.json` 未隨專案提供。樣本數和數據來源見[歷史對照表](../analysis/claims_audit.md)。

## 模型、權重與授權

| cell | 權重 | 授權 | 備註 |
|---|---|---|---|
| BF16 | `Qwen/Qwen3-8B` | Apache-2.0 | 15.3 GiB；0.82 預算下 KV 只剩 11k–30k tokens，`--max-num-seqs` 40 |
| FP8 | `Qwen/Qwen3-8B-FP8` | Apache-2.0 | 8.8 GiB；Ada（compute 8.9）原生 W8A8；vLLM 預設 block FP8 kernel config（4090 沒有 tuned config，未調校） |
| AWQ | `Qwen/Qwen3-8B-AWQ` | Apache-2.0 | 5.7 GiB |
| GPTQ-Int4 | `JunHowie/Qwen3-8B-GPTQ-Int4` | Apache-2.0（第三方量化，gptqmodel 4.0.0） | 品質數字只屬於這個 checkpoint |
| 4B | `Qwen/Qwen3-4B` | Apache-2.0 | 只作 speculative decoding 軸的基準 |
| 4B + EAGLE-3 | `AngelSlim/Qwen3-4B_eagle3`（revision `fd331e59`） | repo 內 `License_AngelSlim_model_and_dataset.txt`：Apache-2.0（Tencent） | 0.4 GiB draft head；`num_speculative_tokens` 3 |

各次啟動的 vLLM 版本、旗標全文、環境變數與原始檔 sha256 都在每段的 `manifest.json`。授權盤點在 `docs/licences.md`。

## 量測環境

- RTX 4090 24 GB，Windows 11 宿主，量測在 WSL2 Ubuntu（kernel 6.6）；vLLM 0.28.0、torch 2.13.0+cu130；inference-perf 0.6.1 裸機模式（4 workers）。
- 引擎旗標（所有 cell 相同，只有 `--speculative-config` 在 W4 不同）：`--max-model-len 4096 --gpu-memory-utilization 0.82 --max-num-batched-tokens 2048`，`--max-num-seqs` 256（BF16 40）；`VLLM_WSL2_ENABLE_PIN_MEMORY=1`、`VLLM_USE_FLASHINFER_SAMPLER=0`（torch 原生 sampler）、`HF_HUB_OFFLINE=1`。
- 0.82 而非 0.90：桌面程式與 vLLM 合計超過實體 VRAM 時 WDDM 會分頁，吞吐減半（ADR 0007）；每段 manifest 記 Windows 端 committed VRAM，超過實體即作廢重跑。
- 功耗：NVML 1 s 取樣，只含 GPU 板卡。

## Workload

- Prompt 108 tokens、輸出 132 tokens（`ignore_eos`），Qwen3 thinking 關閉，completion API，串流。
- W2、W4：inference-perf `synthetic`（Shakespeare 語料切片，每筆隨機起點，prefix cache 命中率 0）；W3：seeded trace replay 的隨機 token prompt。
- 負載：closed-loop concurrency 網格（r_sat、C）；open-loop Poisson 掃描（每點 5 min、丟棄前 60 s、3 seeds）；W3 為 25 分鐘單峰突發（0.5 → 1.5 → 0.5 × r_sat）。
- warm-up：每個伺服器 session 先 100 筆 sequential，段間 20 筆；同時量單流 TPOT 作租戶探針。

## SLO 與指標

- **達標率** 依[逐筆判定程式](../src/slo_lab/slo.py#L97-L108)計算。量測窗內所有送出的請求都進入分母，只有成功且同時滿足 TTFT ≤ 1 s 與 TPOT ≤ 50 ms 的請求進入分子。429、5xx、逾時和輸出不足兩個 token 都算未達。標示成功卻缺少 TTFT、總延遲或輸出長度的紀錄會在[資料驗證](../src/slo_lab/slo.py#L60-L76)時被拒絕。預登記列出的兩個 p95 各自描述延遲分布。
- **容量 r_SLO** 依[事前規則](../analysis/preregistration.md)從最低 offered rate 連續向上採計，三個種子的達標率都 ≥ 95% 才通過。第一個未達或缺種子的速率即結束採計。FP8 在 28.39 req/s 首次未達，故取上一檔 26.2 req/s，後續 30.57 req/s 的回升不改變判定。
- **TPOT** = (e2e − TTFT) ÷ (output tokens − 1)。W2 保留 inference-perf 重新分詞的輸出長度。W3、W4 的[解析器](../src/slo_lab/harness/ipf_adapter.py#L48-L55)優先採用伺服器回報的 `completion_tokens`，缺值時才使用 inference-perf 的 `output_tokens`。
- 能耗：r_SLO 點的 GPU 板卡平均功耗換算成 Wh／百萬 output token；4090 為自有硬體，不算 $／百萬 token（ADR 0010）。

**W2 重新解析的差值（2026-12-13 勘誤）**　[ADR 0017](decisions/0017-w2-reparse-server-token-counts.md) 和[歷史對照表](../analysis/claims_audit.md)將差值概述為「0.2 ms 內」。[原始比較紀錄](../evidence/raw/w2/reparse-compare-2026-09-12.json)共 243 段，當中 242 段有兩組 TPOT p95。以伺服器計數的結果減去原值，差值約為 −0.212 至 +0.009 ms。另 1 段 FP8 探索性量測兩組均為空值，未計入差值。五組 r_SLO 均不變。

### W3 恢復時間

突發結束後[觀察 900 秒](../evidence/raw/w3/fp8/trace/seed-2/trace-passthrough/manifest.json#L265-L273)，每 5 秒檢查一次。[兩項指標](../src/slo_lab/admission_analysis.py#L152-L204)都記錄第一個符合條件的窗口起點，單位為距突發結束的秒數。

- `time_to_recover_s` 要求截至起點的最近一次取樣中，佇列等待數為零。在接下來 60 秒內送出的請求中，成功請求的 TTFT p95 須不超過 1 秒。
- `time_to_recover_attainment_s` 要求這 60 秒內送出的全部請求中，至少 95% 達到 SLO。

最後一個完整窗口為 `[840, 900)` 秒。[FP8 原生排隊的種子 2](../evidence/raw/w3/fp8/trace/seed-2/trace-passthrough/manifest.json#L368-L369) 在所有窗口都未達到兩項指標各自的恢復條件。固定觀察期使恢復時間在第 840 秒受到行政右設限，無法判定第 840 秒後是否恢復。

以 [FP8 的配對結果](../analysis/tables/w3-fp8-admission/tables.md)為例，用 hard cap 的 `time_to_recover_s` 減去原生排隊的值，種子 1、3 的差值分別為 −820、−745 秒。**平均 −782.5 秒只涵蓋 2/3 組**。種子 2 的 hard cap 從第 0 秒起算的窗口就符合條件，原生排隊的確切恢復時間未知。報表保留這組，差值和全體同號判定均列為 `n/a`。

## 結果摘要（細節與 CI 在各 ADR 與 `analysis/tables/`）

| 軸 | 結果 | 出處 |
|---|---|---|
| 精度（W2） | r_SLO：BF16 10.26、FP8 26.2、AWQ 22.61、GPTQ-Int4 22.70 req/s；能耗 @ r_SLO：74.6／31.2／36.2／36.3 Wh／百萬 token；TMMLU+ 全集 0.5911／0.5909／0.5797／0.5703，FP8 對 BF16 配對差 −0.02 pts（p = 0.945） | ADR 0009 |
| Admission（W3） | 1.5 倍、5 分鐘突發下整段達標率依原生排隊、hard cap、有界佇列排列，FP8 為 0.19、0.57、0.59，BF16 為 0.47、0.87、0.86。限流後 10 秒內恢復。原生排隊的 BF16 在 210 至 250 秒恢復（3/3），FP8 在 820、745 秒恢復（2/3），種子 2 受到[觀察期限制](#w3-恢復時間)。事後補測 FP8 hard cap C = 192，突發段 TPOT p95 為 45 ms，突發段達標率為 0.49（C = 256 為 0.01），整段為 0.78。 | ADR 0013、0018 |
| Speculative decoding（W4） | 依 8B n-gram、4B EAGLE-3、4B n-gram 排列，接受率為 0.52／0.27／0.53。相對關閉推測解碼的單流吞吐比為 1.72×／1.46×／1.12×，c = 128 時為 0.85×／0.66×／0.73×。粗網格 r_SLO 均未增加，8B 為 20.09 req/s，4B 為 23.81 req/s。兩種 n-gram 的高負載分頁點均排除。 | ADR 0015、0016 |

**W4 配對結果補充**　[8B](../analysis/tables/w4-fp8-specdec/specdec.json) 與 [4B](../analysis/tables/w4-q4b-specdec/specdec.json) 的單流倍率採 `closed_paired` 中 c = 1 的 `rps_ratio`。4B EAGLE-3 的原值為 1.456194，四捨五入至小數兩位為 1.46。歷史對照表第 19 項概述的達標率相近只適用於未過載的三檔。以 [4B 的 35.71 req/s](../analysis/tables/w4-q4b-specdec/open_loop.json) 為例，關閉推測解碼時平均達標率為 90.83%，EAGLE-3 三個種子皆為 0%，兩者都未達容量門檻。

## What this does not show（規格 §2.2，發佈時逐條保留）

1. 不宣稱多 replica、擴縮、生產可靠度。
2. 不宣稱跨 GPU class 推論：只講實際量過的 RTX 4090（A1 雲端對照已取消，ADR 0014）。
3. 不宣稱任何 $／百萬 token，也不做「比 API 便宜」的比較（ADR 0010）。
4. 不宣稱 EAGLE-3 在 Qwen3-8B 上的效果：EAGLE-3 數字只屬於 Qwen3-4B；8B 只有 n-gram。
5. 不宣稱 TMMLU+ 分數可與他人 leaderboard 比較：只報自跑數字與精度間配對差。
6. 不宣稱能耗為整機功耗：只量 GPU 板卡，Wh 數字是下限。
7. 不宣稱 WSL2 數字等於裸機 Linux：pinned memory 開關與 torch 原生 sampler 下量測，WSL2 開銷未分離。
8. 不宣稱 thinking 模式下的延遲。
9. 不外推到其他 prompt 長度分布或語料：n-gram 的接受率取決於文本重複程度，本 lab 的 Shakespeare 續寫是低重複自然文字（ADR 0015）。
