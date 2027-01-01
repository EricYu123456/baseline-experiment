# AiF−− 的 MoE 計時模型

在 8 GiB Host、DDR5 86.4 GB/s、1,024 個輸入和 1,024 個輸出的設定下，**將 QKV 和輸出投影從 Flash 移到 Host，估計讓 Qwen3 每步 decode 時間減少 18.9%，DeepSeek 減少 16.0%**。A0 已在 1、2、4 組 head 中選出平均耗時最短的配置。加速比為 A0 平均時間除以 A1 平均時間。

| 模型 | A0 分組 | A0（ms/token） | A1（ms/token） | Decode 加速 | A0 整答（秒） | A1 整答（秒） | 整答加速 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-30B-A3B | 4 | 141.57 | 114.74 | **1.234×** | 157.39 | 129.93 | 1.211× |
| DeepSeek-V2-Lite | 2 | 63.67 | 53.49 | **1.190×** | 74.68 | 64.26 | 1.162× |

每個模型各跑三筆獨立的單一請求，等權平均。兩組重播相同的 Q8_0 路由。Host attention 採用 CPU 在各個 KV 長度下的逐層實測值，分組時另依核心實測比例調整。**A0、A1 的總時間是排程估算值**。整答另含 CPU prefill 實測時間與模擬的權重搬運。這六筆請求適合檢查排程和容量，無法涵蓋所有使用情境。

## 每個 token 的時間花在哪裡？

[![AiF−− 各部分的每步耗時，Qwen3 從 141.57 降至 114.74 ms，DeepSeek 從 63.67 降至 53.49 ms](results/aif_minus.png)](results/aif_minus.png)

Host 和 Flash 共用時間軸，**讀其中一排的總長就能得到每步耗時**。圖中按工作類型彙總所有層，保留重播算出的並行時間。相鄰區塊的位置不代表每層的完整執行順序。

- 橘色是 QKV，綠色是 Host attention。A0 以 Flash 算完全部 QKV 的時間為界，將綠色分成與 QKV 重疊、接著獨立執行的兩段。例如 Qwen3 的 4 組合計 11.37 ms，其中 8.52 ms 與 QKV 重疊，剩下 2.85 ms。綠色區段的數量與 head 組數無關。
- 紫色斜線是 Host 交接等待，計入 Host 閒置。這時 Flash 可以繼續算下一組 QKV。Qwen3 每步交接共 9.60 ms，其中 7.20 ms 與 QKV 重疊。淺灰色是其餘閒置時間。右側分別列出兩端的總閒置時間與比例。
- 藍色在 Host 包括常駐 expert、共享 FFN 和冷 expert 的啟動函數，在 Flash 包括冷 expert 的 Gate、Up 和 Down 命令。DeepSeek 的 A1 兩端分別花 12.55 和 37.78 ms，其中 12.16 ms 同時進行，所以 FFN 共花 38.17 ms。
- 深灰色合併 Router、加權合併、Dense FFN、詞表等 Host 工作。所有 Flash 命令時間都含傳輸。

[向量圖 SVG](results/aif_minus.svg) · [PDF](results/aif_minus.pdf) · [分項數據 CSV](results/decode_breakdown.csv)

<details>
<summary>查看完整 AiF 的對照圖（兩個模型的 A0 都選 1 組）</summary>

[![完整 AiF 的 Host 和 Flash 每步耗時](results/aif_full.png)](results/aif_full.png)

[向量圖 SVG](results/aif_full.svg) · [PDF](results/aif_full.pdf)

</details>

## 比較的兩種配置

| Decode 工作 | A0 | A1 |
|---|---|---|
| QKV、輸出投影 W_O | Flash | Host |
| Attention、KV cache 維護 | Host | Host |
| Router、選 top-k、結果加權合併 | Host | Host |
| Dense FFN、Shared Expert、常駐的完整 expert | Host | Host |
| 未常駐 expert 的 Gate、Up、Down 矩陣 | Flash | Flash |
| 所有 expert 的 SwiGLU 啟動函數 | Host | Host |

基準採 [Lee 等人，AiF，ISCA 2025](https://doi.org/10.1145/3695053.3731073) §6.1 的 **AiF−−**，保留晶片內運算，關閉 cr-read 和 be-enc。A0 沿用圖 15 的 QKV 分工。原文沒有單列 W_O 的位置，也沒有完整描述 MoE 的放置策略。此處的 W_O 歸屬、整顆 expert 的固定編號規則和排程是本實驗的設定。DeepSeek 採壓縮 MLA，Q 和共享的 KV_A 屬於待比較的投影，K_B、V_B 兩個矩陣用於 Host 上的 attention，兩組都計入。

### 為什麼 A1 常駐的 expert 比較少，仍然比較快？

| 模型 | A0 → A1 每層常駐顆數 | A0 → A1 實際呼叫命中率 | 投影與 attention 省下 | MoE 增加 | 每步淨省 |
|---|---:|---:|---:|---:|---:|
| Qwen3 | 29 → 25 | 22.31% → 19.12% | 30.32 ms | 3.50 ms | 26.82 ms |
| DeepSeek | 28 → 27 | 43.54% → 41.95% | 11.16 ms | 0.97 ms | 10.18 ms |

A1 的投影權重占去部分 DRAM，讓更多 expert 呼叫落到 Flash。這批路由中，新增的 MoE 時間小於移動投影省下的時間。投影項包含 QKV 和 attention 的重疊，以及 W_O。差額用未四捨五入的數字計算。

## 從真實推論到重播

1. 用 [Qwen3-30B-A3B-Instruct-2507-FP8](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507-FP8) 和 [DeepSeek-V2-Lite-Chat](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat) 轉出的 Q8_0 GGUF 各跑庫存計算、程式分析、繁體中文自然觀察三題。每次重置 KV。用 greedy decoding，為固定輸出長度而排除結束符。DeepSeek 庫存題有 13 步原本首選結束符，其餘五筆為 0 步。
2. 用 llama.cpp 的推論回呼記下每個位置、每個 MoE 層的 top-k expert ID。Qwen3 有 48 層，每層從 128 顆選 8 顆。DeepSeek 第 0 層是 Dense FFN，第 1–26 層各從 64 顆選 6 顆，另有共享 FFN。
3. 最後一個輸入位置已產生第一個輸出，所以每筆包含 1,024 個 prefill 位置和 1,023 次 decode。共記錄 3,316,140 個 expert ID，其中 1,657,260 個用於 decode。兩組逐步重播同一份路由。另跑 CPU 計時與分組實驗時，逐筆核對完整路由的 SHA-256。
4. 在每層直接數出選中 ID 小於常駐顆數的次數，除以實際 routed expert 呼叫次數。共享與一般 FFN 不列入命中率。

[逐層命中與補讀清單](results/layers.csv) · [每筆請求與 p95](results/requests.csv) · [原始路由與雜湊](data/routes) · [重新收集的方法](tools/README.md)

## 容量與 prefill 留存

先用這次請求的最大輸入加最大輸出預留 FP16 KV，再配置常駐 expert。每層都放完整的 ID 0 到 N−1，沒有切分中間通道、跨層挪用名額或依未來路由挑選。整次請求固定 N，尾數保留給 KV。這裡的 hot 只表示固定常駐。

```text
單顆 expert 大小 = 3 × hidden × expert_width × 34 / 32 bytes
可用容量 = 8 GiB − 共用權重與檔頭 − 工作區 − 預留 KV − Host 投影
N = min(每層 expert 總數, floor(可用容量 / (MoE 層數 × 單顆 expert 大小)))
```

| 模型 | 共用權重與檔頭 | 工作區 | 預留 KV | A1 額外投影 | 每顆 expert | A0 / A1 額外保留給 KV |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3 | 685.09 | 640 | 192 | 918.00 | 4.78125 | 19.41 / 19.41 |
| DeepSeek | 1,023.62 | 512 | 60.75 | 319.15 | 8.765625 | 214.26 / 123.02 |

單位皆為 MiB。Q8_0 每 32 個 INT8 權重帶一個 2-byte scale。Router 和正規化權重依實際 GGUF 保留 F32。共用項也包含 embedding、詞表輸出矩陣、共享與一般 FFN，以及 MLA 的 K_B、V_B。[程式](routing.py) 會核對所有張量加檔頭是否等於 GGUF 檔案大小。工作區依 1,024-token CPU prefill 的運算緩衝區（609.50 / 480.54 MiB）向上預留，涵蓋暫存一層投影和一顆 expert 的空間。這是配置假設，未計整個作業系統的記憶體。[完整容量帳](results/memory.csv)

**主機做 attention 本身不需要讀 expert 權重。** CPU 在 prefill 執行 FFN 時，才依各層實際路由讀取該層用到的 expert。模型假設逐層處理，讀到目標 ID 就保留，每個不同的「層、ID」只讀一次。A1 同時保留已讀過的投影。首個輸出就緒後，只補讀預定常駐但 prefill 未使用的 expert，每顆一次。

| 模型 | 三題 A0 補讀顆數 | 三題 A1 補讀顆數 | 平均 A0 / A1 補讀時間 |
|---|---|---|---:|
| Qwen3 | 279、283、290 | 244、246、253 | 182.24 / 158.92 ms |
| DeepSeek | 3、1、1 | 3、1、1 | 1.94 / 1.94 ms |

例如 Qwen3 庫存題的 A0 預定放 48 × 29 = 1,392 顆。Prefill 已留下 1,113 顆，只補 279 顆。這是依路由推算的留存量，沒有在 8 GiB 裝置上量測實體分頁或鎖頁。

## 計時與硬體假設

### Host attention 如何隨 KV 長度變化？

用 AMD EPYC 9354 的 12 個實體核心、Q8_0 權重和 FP16 KV 跑 llama.cpp。每個模型共量 3,069 步。下表是每步所有層的 Host attention 平均時間，單位為 ms。A1 一次處理所有 heads，使用完整推論實測值。A0 欄已依選定的組數調整，尚未扣掉與 QKV 重疊的部分。

| 有效 KV 長度 | 核心收到的 KV 長度 | Qwen3 A1 | Qwen3 A0，4 組 | DeepSeek A1 | DeepSeek A0，2 組 |
|---|---:|---:|---:|---:|---:|
| 1,025–1,280 | 1,280 | 8.56 | 8.90 | 6.58 | 6.64 |
| 1,281–1,536 | 1,536 | 9.87 | 10.60 | 7.43 | 7.50 |
| 1,537–1,792 | 1,792 | 11.27 | 12.27 | 8.25 | 8.32 |
| 1,793–2,047 | 2,048 | 12.62 | 13.72 | 9.06 | 9.12 |
| **全程平均** | | **10.58** | **11.37** | **7.83** | **7.90** |

重播直接讀取每題、每步、每層的時間。表中的四個區間對應 llama.cpp 將 KV 長度向上對齊到 256 的倍數。只在估算分組對核心耗時的影響時，才按同題、同對齊長度彙整。資料涵蓋 1,025–2,047 個有效位置，超過範圍要重新量測。

- 計入 CPU 的 attention 核心、RoPE、Q/K 或 latent 正規化、KV 寫入、遮罩與資料重排，DeepSeek 另含 MLA 的 K_B、V_B。排除 QKV 投影、W_O、層輸入正規化、FFN 和裝置交接。已量到的正規化不會在其他 Host 工作重複計時，權重仍占用 DRAM。
- 分組測試用真實 Q 和 KV 重播相同核心，取各位置六次的中位數，再對相同請求和對齊長度取平均。該層的預估時間為 `完整推論的核心時間 × 分組核心時間比值 + 該層其餘 attention 實測時間`。1 組比值固定為 1。共 1,728 次分組量測，重組後的輸出最大絕對誤差為 0。
- 實測機沒有將頻寬限制在 86.4 GB/s。DDR5 **86.4 GB/s** 仍用於 Host 投影、FFN、路由等其餘讀寫量估算。調整模擬頻寬時，CPU 實測值保持固定。這些結果適用於本次 CPU、核心數和推論實作。

[依 KV 長度彙整的數據](results/host_attention.csv) · [逐層 CPU 時間與分組樣本](data/attention) · [量測方式與重現步驟](tools/README.md#重新量測-host-attention)

### A0 如何選擇 head 分組？

A0 固定用 1、2、4 組各重播一次，對每個模型和硬體情境選平均耗時最低的組數。三題共用該設定，生成途中不換組，也不按 expert 命中率選組。下表列出 AiF−− 主設定的完整每步時間。

| 模型 | 1 組 | 2 組 | 4 組 | 選定配置 |
|---|---:|---:|---:|---|
| Qwen3 | 143.90 ms | 141.84 ms | **141.57 ms** | 32 個 query heads 分 4 組，每組 8 個 |
| DeepSeek | 65.43 ms | **63.67 ms** | 64.26 ms | 16 個 query heads 分 2 組，每組 8 個 |

分組能讓 Host 提早開始 attention，代價是額外的命令、交接與 CPU 核心開銷。Qwen3 的 4 組比 2 組僅快 0.27 ms，約 0.19%。完整 AiF 的 Flash 較快，兩個模型都以 1 組最低。所有配置都計算完整的 heads。

Flash 連續送出各組的 QKV，DeepSeek 只在第一組送出共享 KV_A。每層令 `Fᵢ` 為 Flash 完成第 i 組 QKV 的累計時間，`Hᵢ` 為 Host 完成該組 attention 的累計時間。假設該層的 Host attention 時間平均分給 G 組，`H₀ = 0`。

```text
Hᵢ = max(Hᵢ₋₁, Fᵢ) + 50 µs + 該層分組後的 Host attention 時間 / G
```

50 µs 是每組的交接假設。最後一組完成才執行 W_O。以 Qwen3 為例，重播得到的 QKV 到 attention 總時間為 `27.843 + 9.600 + 11.370 − 7.200 − 8.517 = 33.096 ms`。CSV 的 `qkv_attention_ms` 已扣掉 QKV 與交接、運算各自的重疊時間（`qkv_handoff_overlap_ms` 和 `qkv_attention_overlap_ms`）。A1 沒有 Flash QKV 交接，在請求表中以 `groups=0` 表示。

### FFN 排程

- Router 完成後，同一層的 Host 跑常駐 expert 和共享 FFN，Flash 逐顆跑未常駐 expert。每顆先在 Flash 合算 Gate 和 Up，回傳兩個中間向量。Host 優先執行 SwiGLU 並送回結果，Flash 才執行 Down。這段 Host 啟動函數會暫停其他 Host FFN 工作。
- 每層獨立計算 `MoE 時間 = 冷 expert 的 Host 啟動時間 + max(常駐與共享 FFN 時間, 冷 expert 的 Flash 命令時間)`。兩端都完成才加權合併並進入下一層。Router、合併、Dense FFN、其餘正規化權重、殘差和詞表等另計。CSV 的 `overlap_ms` 是已扣掉的重疊時間，不能再加回總時間。

### Flash 與整答

- 8 通道，每通道 2 晶片，每晶片 4 planes，16 KiB 頁。每通道 2 GB/s，PCIe 8 GB/s。AiF−− 用普通 TLC 平均每波 40 µs（37、46、37），每晶片 1.6 GB/s。假設晶片內糾錯可與供應資料重疊，不另收 ECC 時間。另列每波加 15.5 µs 的情境。
- Flash 命令依最忙晶片的感測及運算時間、通道排隊、FP32 輸入輸出向量和 PCIe 計時，沿用原專案每命令 15 µs 的開銷假設。Qwen3 每顆完整 expert 的 Gate+Up、Down 分別讀 204、102 頁，DeepSeek 為 374、187 頁。
- 首 token 時間（TTFT）採冷啟動估計。以 EPYC 9354 的 12 個實體核心另跑無回呼的暖機 CPU prefill，取三次中位數，再加一次共用權重、每層投影及各層不同 expert 的讀取。每筆權重傳輸取 NAND、通道、PCIe、DDR 最慢時間加命令開銷。假設搬入和 CPU 計算不重疊。實測機有足夠 DRAM，這項 CPU 參考時間不隨模擬 DDR 頻寬縮放。
- 整答時間 = TTFT ＋ 一次性補讀 ＋ 1,023 步 decode 總和。每步時間（TPOT）只平均這 1,023 步。TTFT 平均為 Qwen3 12.39 秒、DeepSeek 9.54 秒。實際部署若能邊讀邊算、已有暖權重或讓輸出自然停止，整答時間會改變。

### 敏感度

| 情境 | Qwen3 的 A1 decode 加速 | DeepSeek 的 A1 decode 加速 |
|---|---:|---:|
| AiF−− 主設定 | 1.234× | 1.190× |
| DDR 有效頻寬 75.6 GB/s | 1.216× | 1.176× |
| 取消額外 50 µs 交接 | 1.213× | 1.146× |
| 同時改為 75.6 GB/s、0 µs 交接 | 1.195× | 1.133× |
| 每波另計 15.5 µs ECC | 1.288× | 1.225× |
| 同層 Host 與 Flash FFN 完全串行 | 1.231× | 1.158× |
| 每顆冷 expert 的 Host 啟動額外加 5 µs | 1.230× | 1.189× |
| 完整 AiF，僅作延伸對照 | 1.052× | 1.094× |

完整 AiF 假設權重可連續讀，第一波 28 µs、後續 9.7 µs，每晶片 6.4 GB/s。各情境只更動表中指定的參數，路由和常駐集合保持相同。[所有分項與分組結果](results/a0_a1.csv)

## 重算結果

專案已包含壓縮路由、CPU prefill 和逐層 attention 時間。重算只需 Python 3.9 以上的標準函式庫。

```bash
python3 a0_a1.py
python3 plot_timing.py
python3 paper_check.py
python3 test_results.py
```

[plot_timing.py](plot_timing.py) 會重播相同路由，產生兩張 SVG 和分項 CSV。若也要輸出高解析度 PNG 與 PDF，可在有 PyGObject、PyCairo、librsvg 和思源黑體（Noto Sans CJK TC）的環境執行 `python3 plot_timing.py --export`。兩張圖各自依最長的一排設定刻度，同一張圖內的四組時間條可直接比較。

[a0_a1.py](a0_a1.py) 負責時程與報表，[host_attention.py](host_attention.py) 配對 CPU 實測資料並換算各組時間，[routing.py](routing.py) 負責容量、驗證與路由重播，[aif_timing.py](aif_timing.py) 負責 Flash 命令。若要從原始模型重新收集路由與 CPU 時間，請參考 [tools/README.md](tools/README.md)。

## 附錄　原論文的八模型對照

原有的 [paper_check.py](paper_check.py) 獨立計算論文圖 16 的八個模型，保留逐頁 TLC 相位與 FFN 比例切分。表中的校準參數沒有用於上面的整顆 expert 重播。

**校準主機端設定後，8 個模型的 AiF−− 和 AiF 速度都和論文相差 5% 以內。**

| 模型 | AiF−− 論文 | AiF−− 我們 | 誤差 | AiF 論文 | AiF 我們 | 誤差 |
|---|---|---|---|---|---|---|
| LLaMA2-7B | 9.8 | 9.39 | −4.2% | 13.1 | 13.69 | +4.5% |
| LLaMA3-8B | 9.3 | 8.88 | −4.5% | 12.9 | 13.46 | +4.3% |
| Falcon-11B | 4.3 | 4.33 | +0.6% | 9.4 | 9.86 | +4.9% |
| LLaMA2-13B | 2.9 | 2.85 | −1.6% | 7.7 | 8.00 | +3.9% |
| Mixtral-8x7B | 1.9 | 1.97 | +3.5% | 6.2 | 6.23 | +0.4% |
| GPT-NeoX-20B | 1.7 | 1.74 | +2.1% | 5.7 | 5.81 | +1.9% |
| Falcon-40B | 0.74 | 0.70 | −4.8% | 2.7 | 2.65 | −1.9% |
| LLaMA3-70B（例外） | 0.46 | 0.44 | −4.7% | 1.6 | 1.66 | +3.6% |

單位是 tokens/s。論文的數據來自 SSD 模擬器（NVMeVirt）。

### 怎麼解讀這個 5%

**校準使用了論文已公布的結果。** 調整前，AiF−− 平均差 15%、AiF 平均差 12%。只看放不進 8 GB DRAM 的 6 個模型，是 11% 和 10%。要判斷模型準不準，請看調整前的誤差。

快閃的讀取時間、晶片速度和命令開銷維持固定。下表列出各模型的主機端調整。

| 模型 | 調整內容 |
|---|---|
| LLaMA2-7B | 主機讀取 86.4 GB/s，每個 token 加 14.7 ms 固定工作，32 層中 23 層的投影放主機 |
| LLaMA3-8B | 主機讀取 86.4 GB/s，加 13.3 ms 固定工作，32 層中 18 層的投影放主機 |
| Falcon-11B | 可用 DRAM 只用 75% 放權重 |
| LLaMA2-13B | 可用 DRAM 只用 80% 放權重，40 層中 24 層的投影放主機 |
| Mixtral-8x7B | 主機讀取 82.8 GB/s，加 24.4 ms 固定工作 |
| GPT-NeoX-20B | 無 |
| Falcon-40B | head 不分組 |
| LLaMA3-70B | head 不分組，**DRAM 從 8 改成 17 GiB，和論文的 8 GB 不符** |

- 校準時，每個模型的主機速度都由論文該模型的 In-Memory 結果反推，所以 In-Memory 對得上不算驗證。
- LLaMA3-70B 只調主機端無法進到 5%。論文的 AiF−− 速度高於 25.6 GB/s 快閃加 8 GiB DRAM 的理論上限，原因不明。
- 每個模型只有兩個數字要對，其他設定組合也可能符合，所以不能說這就是論文實際用的設定。
- 論文沒有測 A1，也沒有公布 QKV、attention、W_O 的分項時間，所以**A0／A1 的加速倍數沒有被論文數據直接驗證**。

完整數字（含調整前）在 [results/paper_check.csv](results/paper_check.csv)。
