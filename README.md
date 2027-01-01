# AiF−− 的 MoE 計時模型

在本次 8 GiB 配置、Q8_0 權重、1,024 個輸入與 1,024 個輸出的實驗中，**把 QKV 和輸出投影 W_O 移到 Host 後，Qwen3 每步解碼少 29.60 ms（20.4%），DeepSeek 少 9.82 ms（14.9%）**。A0 已在 1、2、4 組之間重新選出最快的分組。加速比為 A0 時間除以 A1 時間。

| AiF−− | A0 分組 | A0（ms/token） | A1（ms/token） | 解碼加速 | A0 整答（秒） | A1 整答（秒） | 整答加速 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-30B | 2 | 144.91 | 115.31 | 1.257× | 160.81 | 130.50 | 1.232× |
| DeepSeek-V2-Lite | 4 | 66.10 | 56.28 | 1.174× | 77.16 | 67.12 | 1.150× |

**這些數字是分段實測後的逐層重播估計。** CPU 跑真實模型。QEMU/KVM 內的 NVMeVirt-AiF 接收實際的 NVMe 指令，模擬晶片內運算、媒體與傳輸延遲，回傳占位資料。模擬器沒有執行數值正確的 Flash GEMV。整答另含公式估算的權重搬運，沒有在實體 AiF SSD 上直接計時。每個模型各用三筆單一請求，等權平均。

[總表](results/a0_a1.csv) · [各題明細](results/requests.csv) · [三次獨立開機的結果](results/vm_boots.csv) · [實驗重現方式](tools/vm/README.md)

## 每步時間花在哪裡？

[![AiF−− 的 Host 和 Flash 分項時間，Qwen3 每步從 144.91 降至 115.31 ms，DeepSeek 從 66.10 降至 56.28 ms](results/aif_minus.png)](results/aif_minus.png)

同一組的 Host 和 Flash 共用時間軸，**兩排不能相加**。圖把各層相同的工作排在一起，保留量到的重疊時間，實際執行仍逐層交錯。

- 橘色包含 QKV 生產端從派工到最後一組回傳的時間。綠色是 Host attention，依是否與 QKV 重疊分段。紫色斜線是結果就緒後的交接等待，算入 Host 閒置。例如 Qwen3 的 1.38 ms 交接中，約 0.70 ms 與 QKV 重疊。
- 藍色是 FFN。兩排相疊處表示 Host 執行常駐或共享 FFN 時，另一條執行緒正在等待 Flash 指令完成。右側閒置表示該排沒有排入工作的時間，無法直接換算成核心或 NAND 的硬體利用率。

[SVG](results/aif_minus.svg) · [PDF](results/aif_minus.pdf) · [分項 CSV](results/decode_breakdown.csv)

<details>
<summary>完整 AiF 對照。兩個模型的 A0 都選 2 組</summary>

[![完整 AiF 的 Host 和 Flash 每步耗時](results/aif_full.png)](results/aif_full.png)

完整 AiF 採較快的連續讀取和晶片內吞吐量。Qwen3 的 A0 / A1 為 76.71 / 72.81 ms（1.054×），DeepSeek 為 37.88 / 34.39 ms（1.101×）。Flash 越快，將投影移去 Host 所省下的時間越少。

[SVG](results/aif_full.svg) · [PDF](results/aif_full.pdf)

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
| Qwen3 | 29 → 25 | 22.31% → 19.12% | 33.07 ms | 3.46 ms | 29.60 ms |
| DeepSeek | 28 → 27 | 43.54% → 41.95% | 10.86 ms | 1.04 ms | 9.82 ms |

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

## 五項量測如何進入計時模型？

### 1. Host 算子按原始推論逐步計時

用 AMD EPYC 9354 的 12 個實體核心、Q8_0 和 FP16 KV 執行 llama.cpp。沿用前次完整 CPU 推論的算子紀錄，核對每題路由、每步 QKV 及 W_O 時間，共 6,138 步。下表是全層平均，單位為 ms/token。

| 模型 | QKV | W_O | Router 與選擇 | 合併 | Shared FFN | Dense FFN | 其他 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 | 5.403 | 4.171 | 1.473 | 1.002 | 0 | 0 | 3.485 |
| DeepSeek | 2.145 | 1.158 | 0.534 | 0.464 | 4.604 | 0.664 | 2.335 |

A1 使用各步的 QKV、attention 與 W_O。兩組都採用相同的 Router、加權合併、Dense FFN 和其餘算子時間。其他工作包含 embedding、正規化、殘差、最後一層輸出選取和詞表投影。Shared FFN 的單獨時間僅供核對，正式耗時已包含在第 5 項的並行測試中。[各題 CPU 明細](results/host_cpu.csv)

### 2. 逐一校準 Flash 指令

對每個模型、每種 Flash 設定，各測 10 個指令位置，包含各組 QKV、W_O、Gate+Up 與 Down。每個位置三次開機各測 60 次。下表是 AiF−− 單次 `ioctl` 從送出到回傳的中位數，單位為 µs。

| 模型 | QKV（1 組） | W_O | Gate+Up | Down |
|---|---:|---:|---:|---:|
| Qwen3 | 471.13 | 397.83 | 184.39 | 95.10 |
| DeepSeek | 347.68 | 222.76 | 274.97 | 148.34 |

例如 Qwen3 的 Gate+Up 在裝置模型內耗時 167.18 µs，呼叫端量到 184.39 µs。差額含驅動、複製、排程與模擬器開銷。解碼直接使用下面的整段計時，**不再另外加每命令 15 µs，也不把這張表加到整段時間上**。[各形狀、頁數、p10／中位數／p90、裝置內部時間](results/vm_gemv.csv)

### 3. A0 的 QKV、交接、attention 與 W_O

Qwen3 有 32 個 query heads 和 4 個 KV heads。2 組代表每組 16 個 query heads 共用其中 2 個 KV heads。DeepSeek 有 16 個 query heads，4 組各算 4 個，第一組取得共用的壓縮 KV，其餘只取 Q。所有組數都算完全部 heads。A1 在 CPU 上一次處理所有 heads，CSV 以 `groups=0` 表示沒有跨裝置分組。

A0 的一條執行緒逐組送出同步指令，佇列深度為 1。每組返回後就通知 Host，其餘 11 條執行緒處理該組的正規化、RoPE、更新 KV、attention，以及 DeepSeek 的 K_B、V_B。Flash 可以同時計算下一組。所有組的輸出串接後，只送一次 W_O。

對第 i 組，**交接時間 = Host 開始時間 − max(本組 QKV 回傳時間，上一組 Host 完成時間)**。若結果提前回來，Host 還在算上一組的那段時間會排除。從派工到第一條指令送出、各次送出間的空檔歸在 QKV 生產端，`vm_attention.csv` 的 `ioctl_ms` 另列純 QKV 呼叫時間。每層流水線從起點計到 W_O 回傳，已扣除交接和 attention 各自與 QKV 重疊的部分。

| 模型與 Flash 設定 | 1 組 | 2 組 | 4 組 | 最快組數 | 平均交接（µs/層/組） |
|---|---:|---:|---:|---:|---:|
| Qwen3，AiF−− | 146.87 | **144.91** | 145.37 | 2 | 14.41 |
| DeepSeek，AiF−− | 68.92 | 66.59 | **66.10** | 4 | 7.57 |
| Qwen3，完整 AiF | 78.14 | **76.71** | 77.84 | 2 | 5.50 |
| DeepSeek，完整 AiF | 38.08 | **37.88** | 38.41 | 2 | 5.29 |

表中時間是 A0 整步 ms/token。每個模型及 Flash 設定只選一次，在所有請求固定使用。三次開機各自重算時，四種情境的最佳分組都一致。Qwen3 在 AiF−− 下，2 組相對 4 組平均只少 0.46 ms，單次差距最小約 0.06 ms，不能推論其他機器也有相同排名。

| 有效 KV 長度 | 對齊長度 | Qwen3 A0，2 組 | Qwen3 A1 | DeepSeek A0，4 組 | DeepSeek A1 |
|---|---:|---:|---:|---:|---:|
| 1,025–1,280 | 1,280 | 10.42 | 8.56 | 8.68 | 6.58 |
| 1,281–1,536 | 1,536 | 11.87 | 9.87 | 9.55 | 7.43 |
| 1,537–1,792 | 1,792 | 13.29 | 11.27 | 10.43 | 8.25 |
| 1,793–2,047 | 2,048 | 14.89 | 12.62 | 11.45 | 9.06 |

這張表只列 AiF−− 的 Host attention，單位為 ms/token，保留與 QKV 重疊的時間。A1 使用每一步、每一層的原生 CPU 紀錄。A0 對每個對齊長度各取一個代表位置，涵蓋所有層，依層號輪流分給三題，沒有量測每一題的所有層與位置組合。兩組還有虛擬化、執行緒配置和運算圖切分差異。不能把整段差異都解讀成搬移權重的效果。

[每組與每個 KV 長度的虛擬機時間](results/vm_attention.csv) · [原生 CPU 時間及舊版分組推估](results/host_attention.csv)

### 4. Cold Expert 跑完整指令鏈

一顆未常駐 expert 依序執行 Flash Gate+Up、Host SwiGLU、Flash Down，再開始下一顆。Gate+Up 合成一次矩陣向量乘法（GEMV）。Host 讀取回傳資料、將占位位元映射成有限的 FP32 值，實際計算 SwiGLU，傳給 Down。兩次指令、啟動函數、派工與等待都在計時範圍內。這能量到相依性與資料大小造成的成本，無法驗證這條模擬路徑的模型輸出。

### 5. 常駐與未常駐 FFN 三組對照

每個 MoE 層都測從 0 到 top-k 顆命中的所有情形。對同一層及同一命中數，輪流測 Host 單獨跑、Cold 指令鏈單獨跑、兩者並行。並行時由 11 條執行緒算常駐與共享 FFN，另 1 條負責 Flash 指令和 Cold SwiGLU。重播依該步該層的實際命中顆數查表，直接使用兩邊都完成的耗時。

以命中 2 顆的 AiF−− 為例，下表單位為 µs/層，各層等權平均。

| 模型 | 未命中顆數 | Host 單獨 | Cold 鏈單獨 | 兩邊並行 | 相對兩次單跑之和省下 | 實際指令重疊 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3 | 6 | 116.63 | 1,736.70 | 1,724.57 | 128.76 | 105.07 |
| DeepSeek | 4 | 394.82 | 1,787.64 | 1,801.02 | 381.44 | 353.17 |

「省下」比較三次獨立量測，會受排程、快取和競爭影響。「重疊」只計同一次並行執行中，Host 常駐／共享運算與 Flash 指令區間的交集。圖上的 Host FFN 包含未被掩蓋的 SwiGLU、派工和同步，按 `並行總時間 − Flash 指令時間 + 實際指令重疊` 計算。Cold SwiGLU 可以與常駐工作同時進行，不能再整段加一次。[所有命中數的三組對照](results/vm_ffn.csv)

## 量測範圍與限制

- **硬體模型**採 8 通道、每通道 2 晶片、每晶片 4 planes、16 KiB 頁，每通道 2 GB/s、PCIe 8 GB/s。AiF−− 依實際配置的 TLC 頁分別計 37／46／37 µs，1.6 GB/s/晶片，未另加 ECC。完整 AiF 對照採 LSB 配置、首頁 28 µs、後續每頁 9.7 µs、6.4 GB/s/晶片。兩者皆屬模擬設定。
- **量測統計**包含 12 次獨立開機，合計 488,736 次 GEMV，含暖機與校準。所有指令命中已登錄配置，計時期間沒有 major page fault。每個流水線或 FFN 條件有 3 × 6 次計時，按整段耗時排序，取中間兩筆連同其各分項一起平均，保留重疊關係。各題 p95 是 1,023 步重播總時間的第 95 百分位，未涵蓋每次指令的尾端抖動。[各次開機檢查](results/vm_runs.csv) · [原始計時](data/vm)
- **模型資料**用真實 Q、K、V 與 KV 快照重播 attention。12 條執行緒驗證時，所有分組與原生 attention 核心輸出最大絕對誤差均為 0。11 條計時時，Qwen3 最大差約 0.00504，DeepSeek 約 0.01477。模擬結果不回灌推論。FFN 用該層前 h 顆實際權重代表 h 次命中，搭配代表性向量，沒有重現每次命中的 ID、快取歷史或完整權重配置。
- **容量與搬運**沿用 8 GiB 的放置預算。量測機有足夠實體記憶體，CPU 未限速至 86.4 GB/s。該 DDR5 數值只用於主結果的冷啟動搬運及補讀。首 token 時間（TTFT）為三次暖機、無回呼 CPU prefill 的中位數，加上共用權重、各層投影和每顆實際使用 expert 各一次的讀取。每筆讀取取 NAND、通道、PCIe、DDR 的最慢時間再加 15 µs，假設讀取與 CPU 不重疊。平均 TTFT 分別為 12.39 和 9.54 秒。整答為 TTFT、補讀和 1,023 步解碼之和。

舊版的固定交接、DDR、額外 ECC 和串行 FFN 等假設另外保留在 [analytical.csv](results/analytical.csv)，方便與[前一版](https://github.com/EricYu123456/baseline-experiment/tree/5d846a6104c9b364250f2a161db891eea895e538)對照。兩張主圖都採用本次量測。

## 重算結果

已有完整公開計時紀錄，只需 Python 3.10 以上的標準函式庫。重播不需要模型檔、KVM 或 GPU。

```bash
python3 a0_a1.py
python3 plot_timing.py
python3 paper_check.py
python3 -m unittest -v
```

[plot_timing.py](plot_timing.py) 產生兩張 SVG 和分項 CSV。若要一併輸出高解析度 PNG 與 PDF，請在有 PyGObject、PyCairo、librsvg 和 Noto Sans CJK TC 的環境執行 `python3 plot_timing.py --export`。每張圖依最長的一排設定刻度。

[a0_a1.py](a0_a1.py) 負責重播和報表，[vm_trace.py](vm_trace.py) 核對裝置紀錄與時間區間，[host_attention.py](host_attention.py) 配對 CPU 紀錄，[routing.py](routing.py) 負責容量和命中數。重新量測請依序參考 [CPU 與路由收集](tools/README.md) 和 [QEMU/KVM 與 NVMeVirt-AiF](tools/vm/README.md)。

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
