# vllm-single-gpu-slo-lab

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE) [![CI](https://github.com/kuotunyu/vllm-single-gpu-slo-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/kuotunyu/vllm-single-gpu-slo-lab/actions/workflows/ci.yml)

一張 RTX 4090 跑 Qwen3-8B，每秒送入多少請求還能符合延遲要求？在 WSL2 下，每筆輸入 108、輸出 132 個 token，測得的容量為 **FP8 每秒 26.2 筆，BF16 每秒 10.26 筆**。

每筆請求須成功、在 1 秒內收到第一個 token（TTFT），且後續平均每個 token 不超過 50 ms（TPOT）才算達標。每個速率用三個隨機種子各測一次，每次都要有至少 95% 的送入請求達標才算通過。從最低實測速率往上看，連續通過的最高測點就是容量。

> **TL;DR** — On [one RTX 4090 under WSL2](docs/model-card.md#量測環境), vLLM served Qwen3-8B with 108 input and 132 output tokens per request. Measured capacity in offered requests per second was [**26.2 req/s** for FP8](analysis/tables/w2-fp8-open-loop/open_loop.json#L1260-L1293) versus [**10.26 req/s** for BF16](analysis/tables/w2-bf16-open-loop/open_loop.json#L1602-L1641) (2.55×). With each format running at its own SLO capacity, FP8 used 42% as much GPU energy per output token as BF16. In a separate paired TMMLU+ evaluation, FP8 scored 0.02 percentage points below BF16 (p = 0.945).
>
> A rate passes if, for each of three seeds, at least 95% of all offered requests succeed with TTFT ≤ 1 s and TPOT ≤ 50 ms. Capacity is the highest passing rate for which every lower tested rate also passes.

![四種精度的 SLO 容量示意動畫](docs/media/w2-knee.gif)

*示意動畫（42 秒）：四種精度的 SLO 容量。本頁三支動畫都只重述表內數字，不是證據（腳本在 `scripts/manim/`；完整版 `docs/media/w2-knee.mp4`）。*

本實驗比較四種精度、三種流量控制策略與 speculative decoding。用 CPU 即可從已提交的紀錄[重建分析表](#重現性)。各項結果的來源見[數據對照表](analysis/claims_audit.md)，TPOT 計數方式與重新解析的差值見[模型卡](docs/model-card.md#slo-與指標)。

容量與能耗量測使用 vLLM 0.28、WSL2、一張與桌面共用的 RTX 4090、`--gpu-memory-utilization 0.82`、108 → 132 tokens、open-loop Poisson、每點 3 seeds。數字只對這組條件成立，見[適用範圍與限制](#適用範圍與限制)。

## 結果

### 四種精度：容量、能耗與品質（ADR 0009）

| 精度 | r_SLO（連續達標的最高 req/s） | r_sat（飽和吞吐，req/s） | 各自 r_SLO 下的能耗（Wh／百萬 output token） | TMMLU+ 全集 | 對 BF16 配對差 |
|---|---|---|---|---|---|
| BF16 | 10.26 | 11.40（`--max-num-seqs` 40 封頂） | 74.6 | 0.5911 | — |
| **FP8** | **26.2** | 41.35（下界） | **31.2** | **0.5909** | −0.02 pts（p = 0.945） |
| AWQ | 22.61 | 30.15 | 36.2 | 0.5797 | −1.13 pts（p = 7.0 × 10⁻⁶） |
| GPTQ-Int4 | 22.70 | 30.26 | 36.3 | 0.5703 | −2.08 pts（p = 1.4 × 10⁻¹⁶） |

**為什麼 FP8 的容量是 26.2 req/s？** 在[各速率的三個種子中](analysis/tables/w2-fp8-open-loop/open_loop.json)，最低達標率從 26.2 req/s 的 100% 降到 28.39 req/s 的 91.02%。30.57 req/s 雖回升到 95.02%，已越過第一個失敗點，依[事前訂定的規則](analysis/preregistration.md)不計入連續達標區間。[實驗紀錄](docs/decisions/0008-open-loop-grid-refinement.md)列出每個種子的結果。

FP8 的容量為 BF16 的 2.55 倍。兩者各自在達標容量下運行時，FP8 每個輸出 token 的 GPU 能耗是 BF16 的 42%。獨立的 [TMMLU+ 配對比較](analysis/tables/w2-quality-paired/paired.md)涵蓋 19,680 題，準確率差的 95% 信賴區間為 −0.29 至 +0.27 個百分點，未檢出顯著差異。兩種 4-bit 模型的飽和吞吐比 FP8 低約 27%，準確率也顯著低於 BF16。

### 突發流量下的三種 admission（ADR 0013、0018）

1.5 倍、5 分鐘的單峰突發，三種策略重播同一條 trace（3 seeds），整段 SLO attainment：

| | 原生排隊 | hard cap + 429 | 有界佇列 + 1 s 逾時 |
|---|---|---|---|
| FP8（C = 256） | 0.19 | 0.57 | 0.59 |
| BF16（C = 40） | 0.47 | 0.87 | 0.86 |

兩種限流策略都讓達標率提高約 0.4，代價是拒絕 12% 到 21% 的請求。突發結束後，兩種策略的[恢復時間](docs/model-card.md#w3-恢復時間)都在 10 秒以內。原生排隊下，[BF16](analysis/tables/w3-bf16-admission/tables.md) 三次都在 210 至 250 秒恢復。[FP8](analysis/tables/w3-fp8-admission/tables.md) 只有兩次觀察到恢復（2/3），分別為 820 和 745 秒。種子 2 到最後可判定的第 840 秒仍未達條件。

設定上限 C 時還要檢查突發時的 TPOT。FP8 的 hard cap 從 256 降到 192 後，突發段達標率從 0.01 提高到 0.49，整段從 0.57 提高到 0.78，拒絕率多約 1 個百分點。這是[事後補做的量測](docs/decisions/0018-w3-fp8-c192-followup.md)，未列入事前實驗計畫。

<details><summary>示意動畫（61 秒）</summary>

![突發流量下三種 admission 策略的示意動畫](docs/media/w3-admission-burst.gif)

完整版 `docs/media/w3-admission-burst.mp4`。
</details>

### Speculative decoding（ADR 0016）

每種方法都和同一模型關閉推測解碼時比較。吞吐比取固定並行數 c、seed 1 的結果。TPOT p95 差值取相同請求速率下三個種子的配對平均。

| cell | 接受率 | 單流吞吐比（c = 1） | 吞吐比 c = 8 / 32 / 128 / 256 | 容量內同速率的 TPOT p95 差 | r_sat（對 none） |
|---|---|---|---|---|---|
| 8B FP8 + n-gram | 0.52 | 1.72× | 1.28 / 1.17 / 0.85 / 分頁 | +1.7 到 +3.8 ms | 26.7（40.2） |
| 4B + EAGLE-3 | 0.27 | 1.46× | 1.45 / 1.20 / 0.66 / 0.60 | −2.2 至 −1.9 ms（≤ 11.9 rps）、+10.2 ms（23.81 rps） | 28.8（47.6） |
| 4B + n-gram | 0.53 | 1.12× | 1.09 / 1.04 / 0.73 / 0.67 | +1.6 到 +4.1 ms | 32.1（47.6） |

單流與小批次變快，c = 128 起吞吐反轉。這組實驗（W4）的速率間距比前面的精度實驗大。開啟或關閉推測解碼，連續達標的最高速率都相同，[8B FP8 為 20.09 req/s](analysis/tables/w4-fp8-specdec/specdec.json)，[4B 為 23.81 req/s](analysis/tables/w4-q4b-specdec/specdec.json)。兩種 n-gram 的高負載點因顯存分頁排除，8B 的 c = 256 也受影響。

**相同容量下，超載時的達標率仍會不同。** 4B 在 23.81 req/s 時，EAGLE-3 的 TPOT 中位數比關閉推測解碼時高 1.9 ms。升到 35.71 req/s 後，關閉推測解碼的三個種子平均達標率為 90.83%，EAGLE-3 則全為 0%（[逐速率紀錄](analysis/tables/w4-q4b-specdec/open_loop.json)）。

<details><summary>示意動畫（40 秒）</summary>

![Speculative decoding 在不同並行度下的示意動畫](docs/media/w4-specdec.gif)

完整版 `docs/media/w4-specdec.mp4`。
</details>

## 適用範圍與限制

- 只量了一張與 Windows 桌面共用的 RTX 4090（WSL2、vLLM 0.28、108 → 132 tokens）：不外推到其他 GPU、裸機 Linux、其他 prompt 長度或語料，也不宣稱多 replica、擴縮或生產可靠度。
- 能耗只含 GPU 板卡功耗，是下限；不換算 $／百萬 token，也不做「比 API 便宜」的比較。
- TMMLU+ 是自跑數字，只用來做精度之間的配對比較，不能與他人的 leaderboard 相比；GPTQ-Int4 的品質數字只屬於所用的第三方 checkpoint。
- EAGLE-3 只在 Qwen3-4B 上量，8B 只有 n-gram；n-gram 的接受率取決於文本重複程度，這裡的語料是低重複的自然文字。
- FP8 的 r_sat 是下界、BF16 的 r_sat 受 `--max-num-seqs` 40 封頂；FP8 hard cap 改 C = 192 是事後補做的量測。

完整清單在 `docs/model-card.md` 的「What this does not show」。

## 實驗方法

| 軸 | 水準 | 問題 |
|---|---|---|
| 精度 | BF16、FP8、AWQ、GPTQ-Int4 | 每精度的 r_SLO、Wh／百萬 token、TMMLU+ |
| Admission | vLLM 原生排隊、硬上限 C + 429、有界佇列 Q + 逾時 T | 突發下 attainment、goodput、拒絕率的取捨 |
| Speculative decoding | none、n-gram（8B 與 4B）、EAGLE-3（4B） | 低／高 rate 下 TPOT 與容量的變化 |

- **達標率（SLO attainment）** 的分母是量測窗內送出的全部請求，分子是成功且 TTFT ≤ 1 s、TPOT ≤ 50 ms 的請求。429、5xx、逾時或輸出不足兩個 token 都算未達。標示成功卻缺少必要欄位的紀錄會在[資料驗證](src/slo_lab/slo.py#L60-L76)時被拒絕。各項 p95 用來描述延遲分布，容量判定採[逐筆聯合計算](src/slo_lab/slo.py#L97-L108)。
- **容量（r_SLO）** 從最低的 offered rate 逐檔往上判定，每檔三個種子的達標率都須 ≥ 95%。遇到第一個未通過或種子不齊的速率就停止採計。另用同一份紀錄測量 TTFT {0.5, 1, 2} s × TPOT {30, 50, 100} ms 的敏感度。
- SLO 門檻、掃描範圍等定值在量測前就寫定於 `analysis/preregistration.md`；之後的每個偏離都有一份決策紀錄（ADR）。

```mermaid
flowchart LR
    subgraph win["Windows 11 宿主（桌面與 GPU 共用）"]
        vram["scripts/win/vram-sampler.ps1<br/>Windows 端 committed 顯存，每 30 s"]
    end
    subgraph wsl["WSL2 Ubuntu-bench"]
        harness["slo-lab run-stage（harness）<br/>warm-up 與單流 probe → 背景取樣 → 負載 → 收集"]
        ipf["inference-perf 0.6.1<br/>Poisson open-loop、closed-loop、seeded trace replay"]
        shim["slo-lab shim :8021<br/>passthrough／hard cap + 429／有界佇列 + 逾時"]
        vllm["vLLM 0.28 :8013<br/>--gpu-memory-utilization 0.82"]
        samp["背景取樣<br/>NVML 功耗每 1 s · /metrics 每 5 s · shim 計數"]
        harness -. 啟動 .-> ipf
        ipf -- "HTTP，串流" --> shim
        shim -- "每請求一條連線" --> vllm
        harness -. 取樣 .-> samp
        samp -. 讀 .-> vllm
        samp -. 讀 .-> shim
    end
    harness --> stage["每段一個 run dir<br/>records.jsonl · manifest.json · metrics.csv · shim.csv · power.csv"]
    vram --> stage
    stage -- "promote：去敏、gzip、sha256" --> ev[("evidence/raw/**（提交）")]
    classDef box fill:#eef3f8,stroke:#4a5568,stroke-width:1.5px,color:#1a202c
    classDef store fill:#fff7e6,stroke:#b7791f,stroke-width:1.5px,color:#1a202c
    class harness,ipf,shim,vllm,samp,vram box
    class stage,ev store
```

<details><summary>Admission 三策略的請求流程（時序圖）</summary>

```mermaid
sequenceDiagram
    autonumber
    participant C as inference-perf（trace replay）
    participant S as slo-lab shim :8021
    participant V as vLLM :8013
    C->>S: POST /v1/completions（串流）
    alt 原生排隊（passthrough）
        S->>V: 直接轉發，每請求一條連線
        Note over V: vLLM 自己的佇列無上限：突發時排到百秒，TTFT 全部超標
        V-->>S: 串流回應
        S-->>C: 200
    else hard cap + 429（C = 256，補點 C = 192）
        alt 在途請求 < C
            S->>V: 轉發
            V-->>S: 串流回應
            S-->>C: 200
        else 已達 C
            S-->>C: 429 + Retry-After（立即，不排隊；計為未達）
        end
    else 有界佇列 + 逾時（Q = 256，T = 1 s）
        alt 在途請求 < C
            S->>V: 轉發
            V-->>S: 串流回應
            S-->>C: 200
        else 佇列未滿
            Note over S: 最多等 T = 1 s，有空位就轉發（TTFT 含排隊時間）
            S->>V: 轉發
            V-->>S: 串流回應
            S-->>C: 200
        else 逾時或佇列已滿
            S-->>C: 429（計為未達）
        end
    end
```
</details>

## 重現性

在乾淨的 Git 工作樹根目錄使用 Python 3.12、uv 與 Make。首次安裝依賴可能需要連線。測試與分析只需 CPU，無須啟動 vLLM 或下載模型。部分測試會在本機啟動暫時的 HTTP 測試服務。

```bash
uv sync --all-extras --frozen
make test                     # 192 個測試
make audit-secrets            # 掃 IP／金鑰／token
make reproduce                # 從 evidence/ 重建所有表、圖與 run ledger，diff 必須為空（CI 每次 push 執行）
```

這一版的[執行清單](analysis/ledger/runs.csv)有 364 段。重建時應看到 `run ledger rebuilt: 364 stages in analysis/ledger/runs.csv`，且 `evidence/` 與 `analysis/` 沒有差異。

## 延伸閱讀

- 證據檔的格式與資料流：`evidence/README.md`；數據對照表（每個數字的出處、n、CI）：`analysis/claims_audit.md`
- 決策紀錄：`docs/decisions/0001`–`0018`；model card：`docs/model-card.md`；授權：`docs/licences.md`
- 量測主機的操作：`docs/runbook-wsl2.md`；模組與證據清單：`docs/inventory.md`

相關專案：[`local-inference-bench-gateway`](https://github.com/kuotunyu/local-inference-bench-gateway) 比較桌面級 engine 與 gateway 的 429 語意；本專案只用 vLLM，回答 SLO 下的容量、能耗與流量控制。

[短時間窗口分析](docs/windows/README.md) 核對整輪達標時，慢請求是否集中在少數幾秒內。
