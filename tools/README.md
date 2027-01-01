# 從模型重新收集逐層路由

只想重算公開結果時，在專案根目錄執行 `python3 a0_a1.py` 即可。以下步驟用於重新推論，需要 x86-64 Linux、C++17、CMake、Python，以及能載入完整 GGUF 的主機。8 GiB 是重播時使用的預算。

## 模型與推論環境

本次使用 [llama.cpp 927dada6](https://github.com/ggml-org/llama.cpp/tree/927dada6c9143ba4c940b72004d2698fa5e4e930) 的 CPU 後端，沒有修改引擎。來源模型見 [規格檔](../data/qwen3_deepseek.json)。本次原始 Qwen3 權重為 FP8，兩個模型都經同一版 `convert_hf_to_gguf.py --outtype q8_0` 轉換。Router 和 norm 仍是 F32。GGUF 大小、檔頭大小與張量形狀來自實際轉檔結果。

先設定 `WORK` 為專案外的工作目錄，`QWEN_HF`、`DEEPSEEK_HF` 為本機模型目錄。在專案根目錄執行下列命令。轉檔需要安裝該版 llama.cpp 的轉檔相依套件。這次使用 Python 3.10、PyTorch 2.4.1、NumPy 2.2.6、tokenizers 0.22.2。Qwen3 使用 transformers 5.14.1，DeepSeek 使用 4.57.6 搭配 huggingface-hub 0.36.0，以便辨識 tokenizer。範例用兩個獨立環境的 Python 執行檔。

```bash
mkdir -p "$WORK/models"
git clone https://github.com/ggml-org/llama.cpp.git "$WORK/src"
git -C "$WORK/src" checkout --detach 927dada6c9143ba4c940b72004d2698fa5e4e930
cmake -S "$WORK/src" -B "$WORK/build" -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_COMMON=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=OFF -DGGML_CCACHE=OFF
cmake --build "$WORK/build" --target llama -j 12

"$QWEN_PYTHON" "$WORK/src/convert_hf_to_gguf.py" "$QWEN_HF" \
  --outtype q8_0 --outfile "$WORK/models/qwen3.gguf"
"$DEEPSEEK_PYTHON" "$WORK/src/convert_hf_to_gguf.py" "$DEEPSEEK_HF" \
  --outtype q8_0 --outfile "$WORK/models/deepseek.gguf"

bash tools/run.sh "$WORK" "$WORK/src" "$WORK/build"
```

[run.sh](run.sh) 會編譯收集器、產生題目、重新推論和計時，最後將新資料存到 `$WORK/routes`，保留原來的公開結果。使用同樣的模型檔重跑時，先比對 manifest 中的 GGUF SHA-256。若想重算自己的資料，可在另一份專案副本中以新目錄取代 `data/routes`，執行 `python3 a0_a1.py`。若模型大小或張量形式改變，須一併核對規格檔。CPU 型號、編譯選項、執行緒安排和浮點差異可能讓後續 greedy 序列不同。

## 收集與計時

- [prompts.py](prompts.py) 產生三組固定的合成題目。收集器分開 tokenize 內容前段與尾端問題，保留完整問題和 assistant 標記，截取前段使輸入剛好 1,024 tokens。
- [collect_routes.cpp](collect_routes.cpp) 以 12 個 CPU 執行緒、F16 KV、2,048 個位置執行。這次用 EPYC 9354，Qwen3 綁定實體核心 0–11，DeepSeek 綁定 32–43。重跑腳本預設由作業系統安排核心。llama.cpp 的 CPU Flash Attention 是推論 kernel，與計時模型中的 NAND Flash 分工無關。
- 收集時每批 256 個輸入，要求所有 prefill logits，避免最後一層只保留最後一個位置。回呼依 `ffn_moe_topk-<layer>` 的實際 tensor stride 取出原始排名，每批核對各層筆數。先由最後的 prefill logits 選第一個輸出，再逐步做 1,023 次 forward。只記 ID，沒有保存生成文字或 gate 分數。
- 另外做 CPU prefill 量測，關閉回呼，只要求最後一個位置的 logits，整批處理 1,024 個輸入。每次清空 KV，暖機一次後計時三次。從呼叫 `llama_decode` 計到 `llama_synchronize` 完成，排除模型載入與 tokenize。路由收集和 CPU 參考計時的 batch 大小不同。容量模型假設逐層串流，暖機環境則已可存取全部權重。
- [package.py](package.py) 只封裝壓縮路由和 [manifest](../data/routes/manifest.json)，包含模型與路由的 SHA-256、三次 CPU prefill 微秒數和排除結束符的次數。路由 SHA-256 針對解壓縮後的資料。

## 讀取單一位置

每個 `.bin.gz` 解壓縮後是連續的 uint8，依序排列為 `[位置][MoE 層][top-k 名次]`。位置 0–1023 是 prefill，1024–2046 是 decode。Qwen3 的形狀是 `[2047,48,8]`，DeepSeek 是 `[2047,26,6]`，後者的第一個 MoE 層對應實際模型的第 1 層。所有 ID 和層號從 0 起算。

```python
from routing import models, requests

for model in models():
    for request in requests(model):
        print(model.name, request.name, model.dense_layers, list(request.decode[0][0]))
```
