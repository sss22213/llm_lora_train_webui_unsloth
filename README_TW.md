# LoRA Forge — Unsloth LoRA/QLoRA 訓練環境

[English](README.md) | **繁體中文**

LoRA Forge 是一套自架的語言模型微調環境，支援 LoRA 與 QLoRA。它以
[Unsloth](https://github.com/unslothai/unsloth) 官方 Docker 映像檔為基礎，加上瀏覽器
介面，可以建立、監看、取消與續跑訓練任務，替缺少推理內容的對話資料集補上推理，
也能在不重建映像檔的情況下更新 Unsloth。

開發與測試環境是單張 RTX 5090（32 GB、Blackwell、sm_120）。目標模型為 Gemma 4
12B、Qwen3.5 / 3.6 / 3.8 系列，以及 Qwen4 35B-A3B（MoE）。

## 目錄

- [功能一覽](#功能一覽)
- [快速開始](#快速開始)
- [服務與安全性](#服務與安全性)
- [WebUI 使用說明](#webui-使用說明)
- [訓練參數](#訓練參數)
- [訓練 Qwen4 35B-A3B（MoE）](#訓練-qwen4-35b-a3bmoe)
- [推理補完](#推理補完)
- [Unsloth A/B slot：不重建映像檔就能更新](#unsloth-ab-slot不重建映像檔就能更新)
- [命令列腳本](#命令列腳本)
- [HTTP API](#http-api)
- [環境細節](#環境細節)
- [開發](#開發)
- [授權](#授權)

## 功能一覽

| 功能 | 說明 |
|---|---|
| [訓練任務](#建立訓練) | 用表單建立 LoRA / QLoRA 任務，內建四組 preset、支援六種資料格式 |
| [任務紀錄](#任務紀錄) | 即時日誌、取消、從最後的 checkpoint 重試、沿用過去的設定 |
| [Adapter 清單](#adapters) | 列出完成的 PEFT adapter，含底模、rank、大小與路徑 |
| [推理補完](#推理補完) | 讓底模替沒有推理內容的對話資料集寫出 `<think>` 推理 |
| [Unsloth A/B slot](#unsloth-ab-slot不重建映像檔就能更新) | 更新 unsloth 與 unsloth_zoo，測試通過才啟用，一鍵退回 |
| [狀態監看](#總覽) | GPU 使用率、VRAM、溫度、磁碟空間與目前任務 |
| [五種介面語言](#介面語言) | 繁體中文、英文、日文、韓文、簡體中文 |
| [命令列腳本](#命令列腳本) | 環境檢查、冒煙測試、工具呼叫訓練、終端機對話、資料集製作 |

## 快速開始

### 事前準備

- NVIDIA 驅動程式，以及 1.19 以上的
  [nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/index.html)，
  並已產生 CDI 規格檔 `/etc/cdi/nvidia.yaml`。這個檔案通常由
  `nvidia-cdi-refresh.service` 自動更新；沒有的話請執行
  `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`。
- Docker 28 以上（GPU 透過 Docker 原生 CDI 掛載）。
- 把自己加進 `docker` 群組（只需做一次）：

```bash
sudo usermod -aG docker $USER
newgrp docker   # 或登出再登入
```

### 安裝與啟動

```bash
cp .env.example .env       # 填入 JUPYTER_PASSWORD 與 HF_TOKEN
docker compose build       # 第一次會下載官方映像檔，檔案很大，需要一段時間
docker compose up -d
docker compose exec unsloth python /workspace/work/check_env.py   # 檢查 GPU、CUDA 與 Unsloth
```

Gemma 這類需要授權的模型必須有 `HF_TOKEN`，也可以之後在訓練表單裡填。

### 跑第一個訓練

1. 開啟 <http://localhost:6003>。
2. 在**總覽**選 **Qwen 3.5 + FineTome** preset。它用 3,000 筆樣本跑 100 steps，足以
   確認整條流程正常。
3. 按**開始訓練**，到**任務紀錄**看日誌。
4. 完成的 adapter 會出現在 **Adapters** 頁，檔案在
   `work/outputs/<名稱>-<ID>/adapter/`。

## 服務與安全性

| 服務 | 位置 |
|---|---|
| LoRA Forge WebUI | http://localhost:6003 |
| WebUI 的 API 文件 | http://localhost:6003/api/docs |
| JupyterLab | http://localhost:6001（密碼是 `.env` 的 `JUPYTER_PASSWORD`） |
| Unsloth Studio（選用） | http://localhost:6002 |
| SSH | 連接埠 6022 |

> **WebUI 沒有登入驗證，而且 compose 開的連接埠會監聽所有網路介面。** 如果機器不在
> 可信任的網路裡，請把 `docker-compose.yml` 的 `"6003:8080"` 改成
> `"127.0.0.1:6003:8080"`，再用 SSH port forward 連線。沒有加上驗證與 TLS 之前，不要
> 直接開放到網際網路。

機密資料的保存方式：

- **Hugging Face token** 只寫進 `webui-data/hf_token`（權限 0600），不會出現在任務設定
  或日誌。沒有存過 token 時，會使用 `.env` 的 `HF_TOKEN`。
- **推理伺服器的 API key** 只留在記憶體、只交給該次任務使用，不會寫進任務紀錄、日誌或
  命令列，所以續跑時要重新填一次。

## WebUI 使用說明

### 介面語言

在頂端列的選單切換：繁體中文、English、日本語、한국어、简体中文。第一次開啟時依
瀏覽器的語言決定，都不符合就用英文。選過之後會記在該瀏覽器裡。切換語言不會重新載入
頁面，填到一半的表單會保留。

伺服器回傳的訊息也會翻譯。任務日誌不會翻譯，因為那是訓練程序的原始輸出，其中
LoRA Forge 自己的訊息是繁體中文。

### 總覽

- 服務狀態、GPU 使用率、VRAM、溫度與剩餘磁碟空間，每 8 秒更新一次。
- 目前執行中的任務，可直接開啟即時日誌。
- 四組 preset，可以從這裡開始。

### 建立訓練

表單分成四部分：模型與輸出、資料集、LoRA 配置、最佳化與排程。旁邊的摘要會列出有效
batch、訓練長度與精度，方便送出前確認。各選項的說明見[訓練參數](#訓練參數)。

**Preset** 會填好整張表單，之後仍可修改：

| Preset | 模型 | 資料 | 長度 | 說明 |
|---|---|---|---|---|
| Qwen Chat | `unsloth/Qwen3.5-9B` | FineTome-100k，3,000 筆 | 100 steps | 一般對話的冒煙測試；context 4k |
| Qwen FABLE | `unsloth/Qwen3.5-9B` | Complete-FABLE trace，3,000 筆 | 100 steps | 工具呼叫與 coding trace，只訓練最後的回答；context 8k |
| Gemma 4 | `unsloth/gemma-4-12b-it` | FineTome-100k，3,000 筆 | 100 steps | 只訓練語言層，不動 vision tower；context 2k |
| Qwen4 MoE | 本機的 Qwen4 35B-A3B | 保留你已選的資料集，使用全部樣本 | 1 epoch | 這是正式訓練，不是冒煙測試；見[訓練 Qwen4](#訓練-qwen4-35b-a3bmoe) |

**載入過去設定**可以把先前任何一個任務的參數填回表單，Hugging Face token 除外。

### 任務紀錄

- 任務執行時日誌會即時更新。關掉頁面不會中止任務。
- **取消**會停止訓練程序，已存好的 checkpoint 會保留。
- **重試**適用於失敗或取消的任務，沿用同樣的設定與輸出目錄；有 checkpoint 就從最後
  一個接著跑。
- **載入設定**把該任務的設定帶進新的表單。
- 每個任務都會記下當時使用的 Unsloth slot 與 commit。

同一時間只能跑一個訓練任務。訓練和「在本機伺服器上產生推理」也不能同時進行，因為兩者
都要用 GPU。

> **重新啟動或重建 `lora-webui` 容器，會中斷正在執行的訓練。** 該任務會被標成失敗，
> 按重試可從最後的 checkpoint 繼續。

每個任務的輸出在 `work/outputs/<輸出名稱>-<任務 ID 前 6 碼>/`：

| 路徑 | 內容 |
|---|---|
| `adapter/` | 完成的 LoRA adapter 與 tokenizer |
| `checkpoints/` | 最近兩個 checkpoint |
| `run_config.json` | 任務實際使用的設定 |
| `metrics.json` | 訓練指標、樣本數與 VRAM 峰值 |

### Adapters

掃描 `work/outputs/` 裡已完成的 PEFT adapter，顯示底模、rank、大小與完成時間。路徑可
一鍵複製，複製到的是容器內的路徑。

### 資料集管理

開啟[資料集管理](http://localhost:6003/#datasets)。下載、轉換與訓練分開執行，轉換時可整理輸出標籤，原始檔案保持不變。

1. **選擇來源**。將處理好的 UTF-8 JSONL、JSONL.GZ、CSV 或 Parquet 檔放進
   `work/datasets/` 後按「重新整理」。可以搜尋路徑並勾選多個分片。要下載原始檔時，
   在 Hugging Face 分頁輸入資料集 ID 和版本（預設 `main`），列出並勾選分片。
   下載會固定清單對應的 commit，保留子目錄，沿用 WebUI 的 HF Token 或 `HF_TOKEN`。
2. **檢查欄位映射**。頁面根據前五筆資料建議欄位，可自行改成問答、指令加輸入、
   多語言展開、OpenAI messages 與 tools、ShareGPT、prompt/completion 或純文字。
   範本只存在目前瀏覽器，保存映射、提示詞及切分設定。請選結構一致的分片。
3. **比對預覽**。問答及多語言展開模式可勾選多個輸出欄位，依勾選順序用指定分隔符合併。
   取消後重新勾選會把欄位移到最後。以 Muse 為例，每個有內容的 `summary_ja`、`summary_en`
   各產生一筆對話，共用 `character → copyright → summary_tags` 合併後的回答。
   角色及作品標籤直接來自原始欄位，系統不核對描述。不需要時可取消勾選。
   - **A1111 標籤格式**適用於字串陣列，將底線改為空格並跳脫括號。
   - **移除空標籤**會去掉首尾空白、空字串及空值。輸出全空時略過整筆，並在任務中顯示略過的筆數。
   - **標籤去重**在上述處理後比對同一筆資料的全部輸出標籤，保留首次出現的位置，區分大小寫。
     各項設定可獨立切換。舊的單欄範本保留原設定。
4. **匯出**。填入新目錄名稱，結果寫入 `work/datasets/<名稱>/train.jsonl`。
   驗證集比例預設為 0。開啟時須選分組欄位（如 `id`），按穩定雜湊分組後再展開語言。
   實際比例為近似值，有分到驗證樣本時會產生 `validation.jsonl`。
5. **用它建立訓練**。成功後可把目錄、格式與 `train` split 帶到訓練表單，最多樣本設為 0。
   請另外確認底模、訓練參數並手動啟動。驗證集只供另行評估。

下載與轉換一次執行一個背景任務。進度、樣本統計、失敗原因和取消按鈕在頁面下方。
讀取或映射失敗時，請按檔名與資料序號檢查來源檔，修正後重新匯出。
失敗或取消不會發布部分結果，已存在的輸出目錄也不會被覆寫。

### 推理補完頁

替資料集產生缺少的推理，並組成訓練檔。見[推理補完](#推理補完)。

### Unsloth 版本頁

更新、切換與退回 Unsloth。見
[Unsloth A/B slot](#unsloth-ab-slot不重建映像檔就能更新)。

## 訓練參數

### 模型與輸出

| 設定 | 說明 |
|---|---|
| 來源模型 | Hugging Face model ID，或容器內的路徑，例如 `/workspace/work/models/<名稱>`。必須是 safetensors，GGUF 不能訓練 |
| 模型載入器 | **自動偵測**會依架構辨識 Muse Glimmer，完整模型採多模態載入。其他名稱含 `gemma-4` 或 `-vl` 的也採多模態載入，其餘採文字載入 |
| 輸出名稱 | 可用英文字母、數字、`.`、`_`、`-`，後面會加上任務短 ID |
| HF Hub Token | 選填，會保存給之後的任務使用 |
| 4-bit QLoRA 載入 | 大幅減少載入模型所需的 VRAM。關閉後就是 16-bit LoRA |

### 資料集

資料集可以填 Hugging Face ID 或容器內的路徑，例如 `/workspace/work/datasets/<名稱>`。

| 資料格式 | 需要的欄位 | 訓練內容 |
|---|---|---|
| ShareGPT conversations | `conversations`（沒有時改用 `messages`） | 先統一角色名稱，再套用模型的 chat template |
| OpenAI messages / tools | `messages`，可另有 `tools` | 套用模型的 chat template；template 支援的話，工具定義與 `reasoning_content` 也會包含在內 |
| r0b0tlab trace | `messages` / `tools`，或 `messages_json` / `tools_json` | agent trace，也支援以 JSON 字串儲存的版本 |
| Prompt + completion | `prompt`、`completion`，可另有 `tools` | 只訓練 completion |
| 純文字欄位 | 自行指定的欄位（預設 `text`） | 訓練整段文字 |
| Complete FABLE row_json | `row_json` | 只訓練每筆 trace 最後一則 assistant 訊息；無法轉換的會略過 |

| 設定 | 說明 |
|---|---|
| Config | 資料集有多個子集時，指定要載入哪一個。沒有這個名稱的子集時，會改找同名的資料目錄 |
| Split | 例如 `train`，也可以取一段，例如 `train[:1000]` |
| 最多樣本數 | 0 代表全部。會先過濾來源，再套用這個上限 |
| 原始來源過濾 | 只用於 FABLE：留下 `first_source_dataset` 相符的資料 |
| 移除過長 trace | **只對 FABLE 有效**：移除超過 context 的 trace。其他格式的過長樣本會從尾端截斷 |

### LoRA 配置

| 設定 | 說明 |
|---|---|
| Rank (r)、Alpha、Dropout | LoRA 的大小、縮放係數與 dropout |
| Context | 每筆樣本的 token 上限，2,048 到 32,768。越長越吃 VRAM |
| Target modules | 以逗號分隔的層名稱。預設涵蓋 attention 與 MLP projection。多模態模型不看這一欄，會訓練語言部分的所有 attention 與 MLP 層 |
| 只訓練 assistant | 對話類格式只對 assistant 的回覆計算 loss。Prompt + completion 與 FABLE 一律只訓練 completion；純文字一律訓練全部 |
| 短樣本 packing | 把短樣本接在一起填滿 context。不建議用在很長的 agent trace |
| 空 think 區塊 | 回覆沒有推理時，chat template 補上的空 `<think>` 要怎麼處理，見下方 |

**空 think 區塊**只影響對話類格式，真正的推理不受影響：

- **照常訓練**：空區塊也計入 loss。資料集沒有推理時，這會教模型跳過思考。
- **遮罩不計 loss**（建議）：區塊留在上下文裡，但不是訓練目標。只適用文字模型。
- **移除**：刪掉區塊，回覆直接接在 assistant 標頭後面。

### 最佳化與排程

| 設定 | 說明 |
|---|---|
| Batch size、Gradient accumulation | 兩者相乘就是有效 batch |
| Learning rate、Warmup steps、Weight decay | 一般的最佳化參數 |
| Max steps、Epochs | Max steps 為 0 時才使用 Epochs |
| Log every、Save every | 每隔幾個 step 記錄一次、存一次 checkpoint |
| Optimizer | AdamW 8-bit（較省 VRAM）或 AdamW Torch |
| Scheduler | Linear、Cosine 或 Constant |
| Seed | 固定亂數狀態 |

## 訓練 Qwen4 35B-A3B（MoE）

1. 把 safetensors 權重放到 `work/models/<名稱>/`，並空出 GPU，例如先卸載 Ollama 的模型。
2. 選擇資料集。用推理補完做出來的資料集，直接按**用它建立訓練**。
3. 套用 **Qwen4 MoE** preset。它會保留資料集路徑與格式，把最多樣本數設為 0（全部），並
   遮罩空 think 區塊。模型路徑不同時請自行修改；預設值寫在 `webui/static/app.js`。

這組 preset 只訓練 attention：一般 attention 層是 `q_proj,k_proj,v_proj,o_proj`，線性
attention 層（40 層中的 30 層）是 `in_proj_qkv,in_proj_z,out_proj`。不要加上
`gate_proj,up_proj,down_proj`：Unsloth 會替每層的 256 個專家各加一份 LoRA，rank 16 時
參數量從 1,430 萬變成約 9.3 億，和模型一起放不進 32 GB。

以 4-bit 載入時，Unsloth 只量化專家層，attention 維持 16-bit。在 RTX 5090 上，約 2k
tokens 的樣本每個 step 約 3.7 秒（batch 1 × 8），使用約 29 GB VRAM。第一個 step 需要
編譯，約兩分鐘。

注意事項：

- **Context 要放得下最長的樣本。** 過長的樣本會從尾端截斷，而補完的回答正好在尾端。
  「移除過長 trace」在這裡沒有作用，因為它只對 FABLE 有效。
- **思考強度不會傳給 chat template。** Qwen4 的訓練文字一律標成 `high`，即使推理是用
  `low` 或 `xhigh` 產生的。
- 模型附有 `tokenizer-compat/` 目錄時，會使用其中的 tokenizer 與 chat template。

## 推理補完

只有 `role` 和 `content` 的對話資料集，會教會思考模型跳過 `<think>`。推理補完就是用來
避免這件事：讓底模讀同樣的 system prompt 與對話歷史，自己思考並回覆，再把它的推理存成
`reasoning_content`。Qwen 這類 chat template 會把它輸出成真正的 `<think>` 區塊，LoRA
就能學會在該資料集的領域裡思考。

來源資料集必須有 `messages` 欄位（`role` / `content`）。

### 操作流程

1. 開啟**推理補完**，填入來源資料集與推理伺服器，按**測試連線**列出可用模型。請選之後
   要訓練的同一個底模。
2. 按**開始產生**。可以中途取消再續跑：用同一個輸出名稱再送一次，完成的樣本會略過。
3. 在資料集卡片按**組出 train.jsonl**。這一步會套用字數門檻，產生還在進行時也能執行。
4. 按**用它建立訓練**，訓練表單會自動填好 messages 格式，並遮罩空 think 區塊。

結果寫在 `work/datasets/<輸出名稱>/`：

| 檔案 | 內容 |
|---|---|
| `generated.jsonl` | 所有產生過的樣本，包含未採用的 |
| `train.jsonl` | 訓練集 |
| `meta.json` | 來源資料集、模型、模式與思考強度 |
| `build_stats.json` | 最近一次組建的筆數與門檻 |

### 設定

| 設定 | 說明 |
|---|---|
| 模式 | **free**（建議）：底模自己思考、自己回覆，該回合的原回覆會**換成**底模的回覆。**rationalize**（實驗）：先給底模看資料集的回覆，請它寫出導向這句話的推理 |
| 補哪一回合 | 最後一個 assistant 回合，或隨機一個。free 模式會截掉該回合之後的對話 |
| 思考強度 | **預設**只開啟思考，強度由 template 決定（Qwen4 是 `high`）。`low`、`high`、`xhigh` 是 Qwen4 的分級；Qwen3.x 請用預設 |
| 推理伺服器 | Ollama（`/api/chat`），或 llama-server / vLLM（OpenAI 相容的 `/v1`） |
| API key | 伺服器要求時才需要，例如 vLLM 設了 `--api-key` |
| 樣本數、Seed | 抽幾筆、抽哪些。續跑時 seed 要相同 |
| 並行請求 | 配合伺服器能同時處理的數量；Ollama 的限制見下方 |
| num_ctx、num_predict | context 大小，以及推理加回覆的 token 上限 |
| 截斷時重抽次數 | 樣本碰到上限或陷入思考迴圈時，最多重抽幾次 |
| 推理最少／最多字數、回覆最少字數 | 超出範圍的產生結果不會採用 |
| 只輸出含推理的樣本 | 關閉：輸出全部樣本，其中一部分含推理。開啟：沒有推理的不輸出 |

- **更換思考強度時，請一併更換輸出名稱。** 完成的樣本只會略過、不會重做，否則不同強度
  會混在一起。
- 使用 Ollama 時，`xhigh` 只適用於 Modelfile 宣告了 `RENDERER qwen4` 與
  `PARSER qwen4` 的模型，否則任務會停下並說明怎麼處理。
- 伺服器在本機或區域網路時，產生推理不能和訓練同時進行；遠端伺服器則可以。
- 容器透過 `host.docker.internal` 連到主機的 Ollama。預設網址可用 `docker-compose.yml`
  的 `APP_OLLAMA_URL` 修改，也可以直接改表單裡的網址。

### 用 llama-server 並行產生

Ollama 對 `qwen35` / `qwen35moe` 架構（Qwen3.5、3.6、3.8）一次只處理一個請求：
`server/sched.go` 把它們列入排除清單，並忽略 `OLLAMA_NUM_PARALLEL`（見
ollama/ollama#14510，修正在 #17144 等待合併）。想要並行，請用 llama.cpp 的
`llama-server` 載入同一個 GGUF，並在推理伺服器選 **llama-server / vLLM**（命令列是
`--api openai`）。llama-server 需要加上 `--jinja`；推理由預設的
`--reasoning-format auto` 分離。

Ollama 把模型以一般的 GGUF 存在 `$OLLAMA_MODELS/blobs/`，不需要重新下載。在已有模型的
機器上執行：

```bash
GGUF=/workspace/ollama/blobs/$(ls -S /workspace/ollama/blobs | head -1)   # 最大的 blob 就是 Q6_K 模型
llama-server -m "$GGUF" --host 0.0.0.0 --port 11434 -a qwen3.8-27b-heretic \
  -ngl 99 -np 12 -c 196608 -fa on -ctk q8_0 -ctv q8_0 --jinja --reasoning-format auto
```

`-np` 是 slot 數，**並行請求**請填同樣的值。`-c` 是所有 slot 共用的 context 總量（這裡是
12 × 16,384，可在日誌的 `n_ctx_seq` 確認）。官方 CUDA 映像檔
`ghcr.io/ggml-org/llama.cpp:server-cuda` 可執行同樣的指令，entrypoint 是
`/app/llama-server`。Q6_K 權重（約 22 GB）加上 12 × 16k tokens 的 q8_0 KV cache，48 GB
的顯示卡放得下；96 GB 的可以用 `-np 20`。

### 用命令列執行

`work/rationalize_think.py` 不透過 WebUI 也能做同樣的事：

```bash
python work/rationalize_think.py --out work/datasets/my-set generate --samples 4000 --parallel 4
python work/rationalize_think.py --out work/datasets/my-set build --only-with-think
```

推理伺服器用 `--ollama <URL>` 指定（預設 `http://localhost:11434`）。另外有幾個表單沒有的
選項：`--timeout`、`--outage-wait`、`--max-outages` 控制伺服器太慢或失聯時要等多久，
`--report-every` 設定進度回報的間隔。API key 可以用環境變數 `THINK_API_KEY` 傳入。

## Unsloth A/B slot：不重建映像檔就能更新

**Unsloth 版本**頁可以在 Docker 映像檔之上安裝較新的 unsloth 與 unsloth_zoo。可用的版本
有三個：映像檔內建、**Slot A** 與 **Slot B**。

| 操作 | 說明 |
|---|---|
| **檢查更新** | 比對使用中的版本與上游最新的 `main` |
| **更新至最新版** | 把最新的一組建置到沒在使用的 slot，測試通過後啟用 |
| **啟用** | 切換到映像檔內建、Slot A 或 Slot B |
| **退回上一個版本** | 回到先前使用的版本 |

- 更新時會抓取 [unslothai/unsloth](https://github.com/unslothai/unsloth) 與
  [unslothai/unsloth-zoo](https://github.com/unslothai/unsloth-zoo) 的 `main`，兩者一定
  成對更新。流程是取出原始碼、套用受管 patch、編譯，再用全新的程序執行
  `import unsloth`。任何一步失敗，使用中的版本都不會改變。
- 切換後從下一個訓練任務開始生效。有訓練任務在排隊或執行時，不能更新或切換。
- 只會更換 unsloth 與 unsloth_zoo，torch、transformers、trl 等仍來自映像檔。新版
  Unsloth 需要更新的相依套件時，import 測試會擋下更新，這時才需要更換
  [基底映像檔](#基底映像檔)。
- 第一次更新要複製兩個 repository（git 歷史約 750 MB），因此需要連得到 GitHub，並花上
  幾分鐘。之後只抓新增的部分。
- JupyterLab 與 Unsloth Studio 一律使用映像檔內建的版本。

每個 slot 有自己的編譯快取，在 `work/unsloth_compiled_cache/slot-<A|B>/`。slot、git 快取
與狀態檔都在 `webui-data/`（`unsloth_slots/`、`unsloth_sources/`、
`unsloth_version.json`）。

**受管 patch**：放在 `patches/unsloth/` 與 `patches/unsloth_zoo/` 的 `.patch` 檔，每次更新
都會套用，自己的修正不會因此遺失。上游已經合併的會略過並標示出來。詳見
[patches/README.md](patches/README.md)（英文）。

## 命令列腳本

請在 `unsloth` 容器內執行，例如
`docker compose exec unsloth python /workspace/work/check_env.py`。訓練腳本與
`test_chat.py` 需要空閒的 GPU，模型與路徑寫在檔案開頭。

| 腳本 | 用途 |
|---|---|
| `check_env.py` | 檢查 GPU、CUDA、Unsloth、bitsandbytes 與 triton |
| `train_qwen_lora.py` | 用 Qwen3.5-9B 跑 100 steps 的 QLoRA 冒煙測試 |
| `train_gemma_lora.py` | 用 Gemma 4 12B 跑 100 steps 的 QLoRA 冒煙測試 |
| `train_qwen_toolcall_lora.py` | 工具呼叫訓練範例，使用 `NousResearch/hermes-function-calling-v1` |
| `test_chat.py` | 在終端機和訓練好的 adapter 對話，請先設定 `ADAPTER` |
| `rationalize_think.py` | [推理補完](#用命令列執行) |
| `prepare_danbooru_tags.py` | 製作標籤補全資料集 |
| `prepare_blind_captions.py` | 製作「場面描述 → 標籤」資料集（**未完成**） |
| `webui_runner.py` | WebUI 使用的訓練程式，參數是任務的 `config.json`；加上 `--validate-only` 只檢查設定、不訓練 |

### Danbooru 標籤補全

`prepare_danbooru_tags.py` 把 `nyanko-devs/danbooru2026` 的 metadata 轉成
prompt/completion 資料：給定 rating、作品、角色與部分一般標籤，由模型補完其餘標籤。不會
下載圖片，但 metadata 檔有 4.1 GB。

```bash
docker compose exec unsloth python /workspace/work/prepare_danbooru_tags.py \
  --max-samples 500000 --min-score 5 --ratings g,s
```

結果在 `work/datasets/danbooru-tags/`，訓練時資料格式選 **Prompt + completion**。其他選項：
`--parquet`（使用本機檔案）、`--output`、`--min-general`、`--max-general`、`--seed`。

### 場面描述 → A1111 標籤（blind captions）

使用 Muse Glimmer 1.5 搭配已清洗的多語資料時，請看[多語場景描述轉換說明](docs/muse-a1111.md)。原生模板會標記 assistant 回合，無須補齊推理或設定空 think 遮罩。

`prepare_blind_captions.py` 把
[dartags/danbooru-2408-blind-captions](https://huggingface.co/datasets/dartags/danbooru-2408-blind-captions)
（一句日文場面描述配上 Danbooru 標籤，MIT 授權）轉成 messages 格式的 `train.jsonl`，用來
教模型寫 A1111 提示詞標籤，而且只採用文字有依據的標籤。`--mix` 可以混入另一份 messages
資料集，讓同一個 LoRA 兩種都學。這些樣本沒有推理，訓練時請遮罩空 think 區塊。

> **未完成**：剔除未成年標籤與用詞的過濾器還沒有實作；`--ratings`、`--min-chars`、
> `--min-tags`、`--max-tags`、`--block-tags` 可以輸入但不會生效。
> `tests/test_prepare_blind_captions.py` 有兩項測試因此失敗。過濾器完成之前，不要用它
> 製作含 q/e 分級的資料集。

```bash
python work/prepare_blind_captions.py --shards 3 --max-samples 40000 --r18-ratio 0 \
  --mix /workspace/work/datasets/<名稱>/train.jsonl
```

## HTTP API

WebUI 的所有功能都能透過 HTTP 使用，互動式文件在 <http://localhost:6003/api/docs>。API 的
錯誤訊息是繁體中文，其他語言由 WebUI 在瀏覽器端翻譯。

| 方法與路徑 | 用途 |
|---|---|
| `GET /api/health`、`GET /api/system` | 服務狀態；GPU、磁碟與套件版本 |
| `GET /api/jobs`、`POST /api/jobs` | 列出任務；建立訓練任務 |
| `GET /api/jobs/{id}`、`GET /api/jobs/{id}/log?offset=` | 單一任務；從指定的位元組位置讀取日誌 |
| `POST /api/jobs/{id}/cancel`、`POST /api/jobs/{id}/retry` | 取消；從最後的 checkpoint 重試 |
| `GET /api/adapters` | 列出完成的 adapter |
| `GET /api/datasets/files`、`POST /api/datasets/hub` | 列出本機或 Hugging Face 資料檔 |
| `POST /api/datasets/preview` | 預覽原始資料與轉換結果 |
| `POST /api/datasets/download`、`POST /api/datasets/convert` | 下載指定分片或匯出訓練集 |
| `GET /api/datasets/jobs`、`POST /api/datasets/jobs/{id}/cancel` | 查詢進度或取消資料集任務 |
| `POST /api/think/generate`、`POST /api/think/build` | 產生推理；組出 `train.jsonl` |
| `GET /api/think/jobs`、`GET /api/think/jobs/{id}`、`GET /api/think/jobs/{id}/log` | 推理補完的任務與日誌 |
| `POST /api/think/jobs/{id}/cancel` | 取消推理補完任務 |
| `GET /api/think/datasets`、`GET /api/think/ollama` | 已產生的資料集；推理伺服器上的模型 |
| `GET /api/unsloth/version?check_remote=` | Unsloth 版本，可選擇是否查詢上游 |
| `POST /api/unsloth/version/update`、`/activate`、`/rollback` | 管理 slot；內容需要 `"confirmation"`，值分別為 `UPDATE`、`ACTIVATE`、`ROLLBACK`，`activate` 還要有 `"slot"`（`image`、`A` 或 `B`） |

```bash
curl -X POST http://localhost:6003/api/jobs -H 'Content-Type: application/json' \
  -d '{"model": "unsloth/Qwen3.5-9B", "dataset": "mlabonne/FineTome-100k", "dataset_format": "sharegpt", "output_name": "api-test", "max_steps": 100}'
```

## 環境細節

### 目錄結構

```
llm_lora_train/
├── Dockerfile             # 官方 unsloth/unsloth 映像檔（以 digest 固定）＋ WebUI 相依套件
├── docker-compose.yml     # GPU（Docker 原生 CDI）、連接埠、掛載
├── .env.example           # 環境變數範本（複製成 .env）
├── DESIGN.md              # WebUI 設計規範
├── patches/               # Unsloth A/B slot 的受管 patch
├── webui/                 # FastAPI 後端
│   └── static/            # 原生 JS 前端；語言檔在 i18n/
├── tests/                 # pytest 測試
├── webui-data/            # 任務、日誌、HF token、Unsloth slot（執行時產生）
└── work/                  # 掛載到 /workspace/work
    ├── *.py               # 訓練程式與命令列腳本
    ├── patches/           # 編譯快取修補（見下方）
    ├── models/            # 本機模型（不納入版本控制）
    ├── datasets/          # 產生的資料集（不納入版本控制）
    └── outputs/           # checkpoint 與 adapter（不納入版本控制）
```

從 Hugging Face 下載的模型存在 Docker volume `hf-cache`，重建容器不需要重新下載。

### WebUI 環境變數

設定在 `docker-compose.yml`，通常不需要更動。

| 變數 | 用途 |
|---|---|
| `HF_TOKEN` | WebUI 沒有存過 token 時使用的 Hugging Face token |
| `APP_OLLAMA_URL` | 推理補完預設的推理伺服器 |
| `APP_DATA_DIR`、`APP_OUTPUT_DIR`、`APP_WORK_DIR` | WebUI 資料、訓練輸出與工作目錄的位置 |
| `APP_TRAIN_RUNNER`、`APP_THINK_SCRIPT` | 訓練程式與推理補完腳本 |
| `APP_UNSLOTH_PATCH_DIR` | 受管 patch 的位置 |

### 基底映像檔

訓練環境（unsloth、unsloth_zoo、transformers、trl、torch）來自官方 `unsloth/unsloth`
映像檔，在 `Dockerfile` 以 **digest** 固定（`ARG UNSLOTH_IMAGE`），所以重建時不會悄悄換
版本。要換新版，先查出 digest（`docker buildx imagetools inspect unsloth/unsloth:<tag>`），
更新 ARG、重建，再跑一次 100 steps 的冒煙測試。建置過程會印出實際版本。

另外升級了兩個套件：`transformers==5.27.1`（映像檔內建 5.18.0，但 Qwen4 的 `qwen4_moe`
需要 5.26 以上）與 `datasets==5.2.0`（配合 `huggingface-hub` 2.x）。基底映像檔內建
transformers 5.26 以上之後，兩個固定版本都可以移除。

2026-09 之後的 nightly 映像檔把虛擬環境放在 `/opt/unsloth-venv`，Dockerfile 會建立連結，
所以 `/opt/venv/bin/python` 一定可用。

### 以 CDI 存取 GPU

compose 使用 Docker 原生 CDI（`driver: cdi`、`nvidia.com/gpu=all`），而不是
`gpus: all`。舊的 NVIDIA runtime hook 會繞過 systemd 修改裝置權限，主機一執行
`systemctl daemon-reload`，執行中的容器就可能失去 GPU，訓練會出現
`Can't initialize NVML` 而失敗。CDI 把權限寫進容器的 OCI 規格，可以避免這個問題。這項
設定只影響本專案。

`ipc: host` 是必要的：沒有它，多 worker 的 DataLoader 會因為共享記憶體不足而失敗。

### 編譯快取修補（`work/patches`）

unsloth_zoo 會從 transformers 模組的原始碼產生 `work/unsloth_compiled_cache/`。
transformers 5.14 的 `@force_accelerate_hooks` 裝飾器少了 `functools.wraps`，替
Qwen3.5/3.6（GatedDeltaNet 層）產生的程式碼因此會出現
`NameError: name 'args' is not defined`。

訓練程式每次啟動都會自動處理：修好快取裡已經壞掉的檔案，修不好的就刪除、讓它重新產生；
同時還原被裝飾的函式，確保新產生的檔案正確。升級後不需要手動處理。如果升級後日誌不再出現
「Unsloth 快取修補」，代表上游已經修正，可以移除這個修補。詳見
[work/patches/README.md](work/patches/README.md)。

## 開發

```bash
docker compose run --rm --no-deps --entrypoint /opt/venv/bin/pytest webui -q /workspace/tests
node --check webui/static/app.js && node --check webui/static/i18n.js
```

`test_prepare_blind_captions.py` 有兩項測試會失敗，要等該腳本完成才會通過。

`webui/static/` 裡的檔案直接提供給瀏覽器，修改後重新整理頁面就會生效。修改 Python 後端則
必須重新啟動 `webui` 服務，**這會中斷正在執行的訓練**。

### 翻譯

程式裡的繁體中文原文就是索引鍵，`webui/static/i18n/` 的每個檔案對應一種語言：`ui` 是介面
文字，`server` 是後端訊息。沒有翻譯的項目會顯示繁體中文。

- **修改或新增介面文字後**，每個語言檔都要更新。缺少翻譯、留下不再使用的項目，或遺漏
  `{name}` 這類佔位符時，`tests/test_i18n.py` 會失敗。
- **新增語言**時，在 `webui/static/i18n.js` 的 `LANGUAGES` 與 `tests/test_i18n.py` 加入該
  語言，再建立內容相同的 `webui/static/i18n/<代碼>.json`。

## 授權

本專案採用 [GNU Affero General Public License v3.0](LICENSE) 或更新版本授權。Unsloth 與
unsloth_zoo 是各自獨立的上游專案，有自己的授權條款；本 repository 不包含它們的原始碼。
