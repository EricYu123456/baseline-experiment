# 重現 QEMU/KVM 與 NVMeVirt-AiF 量測

[主結果](../../README.md)和[計時檔](../../data/vm)已放在專案中。只想重算表格，使用 `python3 a0_a1.py` 即可。下列流程供重新收集資料使用。

## 執行環境

- 本次使用雙插槽 AMD EPYC 9354、Ubuntu、Linux `6.8.0-101-generic`、QEMU `6.2.0`、BusyBox `1.30.1`。KVM 硬體加速必須可用。使用者須能存取 `/dev/kvm`，不需要將 NVMeVirt 載入實體主機。
- 需要相符的核心 headers、可讀的 vmlinuz、`nvme-auth`、`nvme-core`、`nvme` 模組和內建 virtio-blk。這次使用的核心 SHA-256 為 `af18dc12bb15165c2e60e3810afa7d19138eab9fef885c956b0b909e569a0b76`。若 `/boot` 無讀取權限，可用 `apt download "linux-image-$(uname -r)"` 下載相同版本的套件，再用 `dpkg-deb -x` 解到工作目錄。無須變更開機設定。
- 工具包含 Git、GCC/G++、Make、OpenMP、cpio、gzip、zstd、kmod、靜態連結的 `/bin/busybox`、QEMU x86、Python 3.10 以上，以及能載入同版 gguf-py 和 NumPy 的 Python。需要能載入完整模型的 CPU 主機和可供單一 VM 使用的 36 GiB，兩階段依序執行。GGUF 合計約 46 GiB，另預留工作空間給快照、映像檔、編譯和 CPU 記錄。
- `launch.py` 先暫停開機，透過 QMP 將 16 個 vCPU 分別固定在實體 CPU 40–55，QEMU 控制執行緒固定在 56。若本機編號不同，先用 `lscpu -e=CPU,CORE,SOCKET,NODE` 確認拓撲，再調整 [launch.py](launch.py) 和 [run.sh](run.sh)。客體內 0–10 負責 ggml，11 處理指令與 Cold activation，13、14 留給模擬裝置。原生 CPU 推論使用 12 個實體核心。VM 本身與裝置模擬器的額外核心沒有算入這 12 個應用程式核心。

## 從原始資料開始

先照 [CPU 收集說明](../README.md) 建好 `$WORK/src`、`$WORK/build`、`$WORK/models`，執行 `tools/attention/run.sh` 產生 `$WORK/run/prof` 和 `$WORK/attention`。選用專案外、僅自己可讀的工作目錄。以下指令從專案根目錄執行。`KERNEL` 是符合目前主機模組的可讀核心映像，`QWEN_PYTHON` 是前一步用於轉檔的 Python。

```bash
bash tools/vm/run.sh "$WORK" "$KERNEL" "$QWEN_PYTHON"
```

[run.sh](run.sh) 預期 `minus`、`full`、`boot1` 到 `boot3` 尚不存在，以保留舊量測。重新量測時使用新的工作目錄。流程如下。

1. [cpu.py](cpu.py) 先比對各題路由，從前一次原生推論的逐算子紀錄取出投影、Router、結果合併、Dense、Shared 和其餘時間。原生的 routed FFN 不計入重播。
2. 編譯啟用 [snapshot.hpp](snapshot.hpp) 的推論收集器。每題擷取第 128、384、640、896 步，依層號除以 3 的餘數分配到 inventory、systems、nature。逐位元核對完整路由後，[pack.py](pack.py) 將投影、RoPE 參數、遮罩、實際 KV、核心輸出和代表性 Q8_0 權重打包。每模型每個 KV 長度涵蓋全部層，每層只取其中一題。客體先讀完映像檔才計時。
3. 取 [NVMeVirt-AiF 固定版本](https://github.com/Chanyeong-Yoon/nvmevirt-aif/tree/c01dbef3893eefcbace4dbad03ceee32a37b6048)，分別套用 [ordinary.patch](ordinary.patch) 和 [full.patch](full.patch) 後建置模組。前者用實際 TLC 頁類型，後者對每個 plane 的第一頁收 28 µs，後續每頁 9.7 µs。兩套模組的 POST 都只登錄矩陣形狀與配置。
4. [build_guest.sh](build_guest.sh) 建置執行檔並打包 initramfs。[launch.py](launch.py) 不啟用網路，僅連接唯讀的輸入映像及新建的暫存結果映像。**[init](init) 僅可由這台虛擬機執行**，會載入模組且寫入客體的 `/dev/vdb`。36 GiB 中有 24 GiB 留給模擬裝置，客體剩餘空間供測試程式和資料使用。實驗的 8 GiB 模型放置預算在 [routing.py](../../routing.py) 另行計算。
5. [bench.cpp](bench.cpp) 在客體內執行，使用 [device.hpp](device.hpp) 的同步 NVMe ioctl 和 [kernels.hpp](kernels.hpp) 的 ggml 運算圖。`CLOCK_MONOTONIC_RAW` 提供奈秒時間戳。計時結果先留在客體的暫存檔系統，整輪結束後才匯出。每個模型、每種 Flash 設定各自重新開機三次。
6. [export.py](export.py) 封裝 `$WORK/vm`。在一份專案副本中，以 `$WORK/attention` 和 `$WORK/vm` 分別取代 `data/attention`、`data/vm`，並保留收集時同一份 `data/routes`。再依 [主說明](../../README.md) 重算。硬體、核心排程與 CPU 時脈會改變實測值。回歸測試中對原始資料的固定數值檢查只適用這批發布資料。

**只公開計時與檢核資訊。** 工作目錄裡的 GGUF、`samples/*.raw`、`*.img`、作業系統映像和建置產物均不需提交。輸入映像含有模型權重、輸入向量與 KV，請自行妥善保存。

## 取樣與驗證

GEMV 使用 4 KiB 對齊緩衝區、FP32 輸入輸出、Q8_0 的實際列寬。預先登錄所有形狀，先暖機三次，並以輸入 checksum 和回傳位元檢查模擬器，再隨機排序做單指令校準。裝置只產生占位輸出。A0 在每個 QKV 指令回傳後使用配對的真實投影值，保留實際指令傳輸，最後把分組結果串接成一份 W_O 輸入。遮罩事先準備好，運算圖建構與數值核對均在計時範圍外。

FFN 使用第 128 步該層的正規化隱藏向量作為代表性輸入。以該層前 h 顆權重量到 h 次命中的成本，DeepSeek 的共享 FFN 也在同一張圖。Cold 路徑將 Gate+Up 回傳的每個 32 位元字解讀為有號整數，乘以 2⁻²⁹ 後進行 FP32 SwiGLU，結果送到 Down。此處測資料相依、傳輸和 CPU 工作。實際推論的路由仍以原生模型為準。

每個條件先暖機，三種分組和三種 FFN 模式各按六種順序輪替，每輪打散層或樣本順序。每次開機使用相同亂數種子以重現順序。每一層依整段耗時排列 18 次紀錄，取第 9 和第 10 筆的平均，所有分項沿用同一對紀錄。每次開機的獨立重算則取六次中的第 3、4 筆。[vm_trace.py](../../vm_trace.py) 檢查輸入雜湊、量測是否完整、GEMV 頁數與時間相依性，[test_results.py](../../test_results.py) 檢查總量和圖上的同步關係。

## 檔案格式

`cpu.csv.gz` 的欄名直接標在第一列，每列對應原生 CPU 的一次 decode，時間單位為 ns。其餘四個壓縮檔每行開頭是 `boot,kind`，後續依 `kind` 區分。時間皆為 ns，步驟計時從派工前的 0 開始。`repeat` 從 0 起算。

| kind | 後續欄位 |
|---|---|
| `verify` | 快照數、12 條執行緒與參考 attention 核心輸出最大絕對差 |
| `gemv` | repeat、指令位置、輸入維度、輸出維度、ioctl 時間、裝置內部時間、最慢晶片計算時間、頁數 |
| `attn` | repeat、對齊 KV 長度、層、組數、含 W_O 的總時間、11 條執行緒最大絕對差，其後每組依序是指令送出、回傳、CPU 開始、結束時間戳 |
| `ffn` | repeat、層、命中顆數、模式（0 屬 Host、1 屬 Cold、2 為並行）、總時間、常駐與共享時間、指令時間、Cold SwiGLU 時間、實際指令重疊、開始到最後一次 Down 回傳的時間 |
| `stats` | 連續讀取延遲、GEMV 總數、配置命中、未命中、計時期間的 major page fault 數 |

各檔 SHA-256、配對的路由與 CPU 清單、模擬器版本和修補檔雜湊收錄於 [manifest.json](../../data/vm/manifest.json)。
