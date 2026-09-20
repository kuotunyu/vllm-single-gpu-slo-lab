# vllm-single-gpu-slo-lab

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE) [![CI](https://github.com/kuotunyu/vllm-single-gpu-slo-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/kuotunyu/vllm-single-gpu-slo-lab/actions/workflows/ci.yml)

一張消費級 GPU 在「不讓使用者等太久」的前提下，每秒最多能服務幾個 LLM 請求？這個專案量的就是這種「守住延遲承諾時的容量」：至少 95 % 的請求要在 1 秒內吐出第一個 token（TTFT）、之後平均每個 token 不超過 50 ms（TPOT），在這個前提下還撐得住的最高每秒請求數。

> **TL;DR** — One RTX 4090 serving Qwen3-8B on vLLM: under an SLO of TTFT p95 ≤ 1 s and TPOT p95 ≤ 50 ms, FP8 sustains 26.2 req/s versus 10.26 for BF16 (2.55×) at 42 % of the energy per token, with indistinguishable TMMLU+ quality. Admission control recovers from a burst within 10 s, and speculative decoding speeds up single streams but adds no capacity under a p95 SLO.

![四種精度的 SLO 容量示意動畫](docs/media/w2-knee.gif)

*示意動畫（42 秒）：四種精度的 SLO 容量。本頁三支動畫都只重述表內數字，不是證據（腳本在 `scripts/manim/`；完整版 `docs/media/w2-knee.mp4`）。*

在 SLO 約束下（TTFT p95 ≤ 1 s 且 TPOT p95 ≤ 50 ms），量 Qwen3-8B 在單張 GPU 上的容量、能耗、品質與流量控制：四種精度、三種 admission 策略、speculative decoding。每個數字都由提交的證據以 `make reproduce` 重建（只需 CPU，見[重現性](#重現性)），出處列在數據對照表 `analysis/claims_audit.md`。

量測條件：vLLM 0.28、WSL2、一張與桌面共用的 RTX 4090、`--gpu-memory-utilization 0.82`、108 → 132 tokens、open-loop Poisson、每點 3 seeds。數字只對這組條件成立，見[適用範圍與限制](#適用範圍與限制)。

## 結果

### 四種精度：容量、能耗與品質（ADR 0009）

| 精度 | r_SLO（守住 SLO 的最高 req/s） | r_sat（飽和吞吐，req/s） | 能耗（Wh／百萬 output token） | TMMLU+ 全集 | 對 BF16 配對差 |
|---|---|---|---|---|---|
| BF16 | 10.26 | 11.40（`--max-num-seqs` 40 封頂） | 74.6 | 0.5911 | — |
| **FP8** | **26.2** | 41.35（下界） | **31.2** | **0.5909** | −0.02 pts（p = 0.945） |
| AWQ | 22.61 | 30.15 | 36.2 | 0.5797 | −1.13 pts（p = 7.0 × 10⁻⁶） |
| GPTQ-Int4 | 22.70 | 30.26 | 36.3 | 0.5703 | −2.08 pts（p = 1.4 × 10⁻¹⁶） |

FP8：SLO 容量是 BF16 的 2.55 倍、每 token 能耗 42 %、品質無法區分。4-bit 單流快約 2.5 倍，但飽和吞吐比 FP8 低 27 %，品質顯著下降。r_SLO 是所有 seed attainment ≥ 95 % 的最高 offered rate，膝點由 TPOT 決定、對 TTFT 門檻不敏感（ADR 0007–0008）。

### 突發流量下的三種 admission（ADR 0013、0018）

1.5 倍、5 分鐘的單峰突發，三種策略重播同一條 trace（3 seeds），整段 SLO attainment：

| | 原生排隊 | hard cap + 429 | 有界佇列 + 1 s 逾時 |
|---|---|---|---|
| FP8（C = 256） | 0.19 | 0.57 | 0.59 |
| BF16（C = 40） | 0.47 | 0.87 | 0.86 |

限流讓 attainment 提高約 0.4、突發後 10 s 內恢復（原生排隊要 3.5 到 14 分鐘），代價是拒絕 12 到 21 % 的請求。上限 C 必須在突發下仍 TPOT 安全：FP8 的 C 由 256 改 192，突發段 attainment 0.01 → 0.49、整段 0.57 → 0.78、拒絕率只多 1 個百分點（ADR 0018；這一點是事後補做的量測，不在事前寫定的實驗計畫內）。

<details><summary>示意動畫（61 秒）</summary>

![突發流量下三種 admission 策略的示意動畫](docs/media/w3-admission-burst.gif)

完整版 `docs/media/w3-admission-burst.mp4`。
</details>

### Speculative decoding（ADR 0016）

| cell | 接受率 | 單流 TPOT | 吞吐比 c = 8 / 32 / 128 / 256 | 同 rate 的 TPOT p95 差 | r_sat（對 none） |
|---|---|---|---|---|---|
| 8B FP8 + n-gram | 0.52 | 1.72× | 1.28 / 1.17 / 0.85 / 分頁 | +1.7 到 +3.8 ms | 26.7（40.2） |
| 4B + EAGLE-3 | 0.27 | 1.45× | 1.45 / 1.20 / 0.66 / 0.60 | −2 ms（≤ 12 rps）、+10 ms（24 rps） | 28.8（47.6） |
| 4B + n-gram | 0.53 | 1.12× | 1.09 / 1.04 / 0.73 / 0.67 | +1.6 到 +4.1 ms | 32.1（47.6） |

單流與小批次變快，c = 128 起吞吐反轉；同 rate 的 attainment 與 r_SLO 和 none 相同、TPOT 中位數降而 p95 升：典型請求變快、尾端變慢，以 p95 定義的 SLO 下容量沒有增加。8B n-gram 在 256 並行時超出記憶體預算而分頁，高負載點量不到。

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

- **SLO attainment**：量測窗內同時達 TTFT 與 TPOT 門檻的請求比例；5xx、timeout、429 都算未達，分母是 offered。
- **r_SLO**：open-loop 掃描中所有 seed attainment ≥ 95 % 的最高 offered rate；同一份紀錄另算 TTFT {0.5, 1, 2} s × TPOT {30, 50, 100} ms 的敏感度網格。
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

```bash
uv sync --all-extras          # vLLM 與 torch 不在依賴裡：本套件只做 CPU 端的分析、shim 與量測工具
make test                     # 190 個測試
make audit-secrets            # 掃 IP／金鑰／token
make reproduce                # 從 evidence/ 重建所有表、圖與 run ledger，diff 必須為空（CI 每次 push 執行）
```

## 延伸閱讀

- 證據檔的格式與資料流：`evidence/README.md`；數據對照表（每個數字的出處、n、CI）：`analysis/claims_audit.md`
- 決策紀錄：`docs/decisions/0001`–`0018`；model card：`docs/model-card.md`；授權：`docs/licences.md`
- 量測主機的操作：`docs/runbook-wsl2.md`；模組與證據清單：`docs/inventory.md`

相關專案：[`local-inference-bench-gateway`](https://github.com/kuotunyu/local-inference-bench-gateway) 比較桌面級 engine 與 gateway 的 429 語意；本專案只用 vLLM，回答 SLO 下的容量、能耗與流量控制。
