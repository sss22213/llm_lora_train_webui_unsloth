# Muse Glimmer 1.5 多語場景描述轉 A1111 標籤

這份說明適用於已清洗的 [dartags/danbooru-2408-blind-captions](https://huggingface.co/datasets/dartags/danbooru-2408-blind-captions) 文字資料。每個語言的場景描述各產生一筆對話，共用同一行英文標籤。範例只轉格式，不會下載資料、翻譯、依分級抽樣或判斷內容。

## 先準備欄位

把已清洗的訓練資料放在 `work/datasets/muse-clean/`，可以放多個 Parquet 或 JSONL 檔。若要保留驗證集，先按原始 `id` 分組切分，把驗證集放在另一個目錄，以免同一場景的不同語言分別出現在訓練集和驗證集。

| 來源欄位 | 轉換方式 |
|---|---|
| `summary_ja`、`summary_en` | 每個有內容的欄位各當一次 user 輸入 |
| `summary_zh_tw`、`summary_zh_cn`、`summary_ko` 等 | 可自行加入譯文。下方程式會讀取所有 `summary_` 開頭的文字欄位 |
| `summary_tags` | 必填的字串陣列。依原順序去重、底線換空白、跳脫字面括號，再以英文逗號分隔 |

如果你只想讓模型回答描述裡提到的內容，請在清洗時確認 `summary_tags` 與各語言敘述相符。範例不會附加 `general`、`character`、`copyright` 或分級。需要的角色名、作品名請先放進目標標籤陣列。輸入請保留原始標籤寫法，避免重複跳脫括號。

例如一行 JSONL 可以寫成

```json
{"id":1,"summary_zh_tw":"一隻黑貓坐在窗邊。","summary_ja":"黒猫が窓辺に座っている。","summary_en":"A black cat sits by the window.","summary_tags":["black_cat","sitting","window"]}
```

## 轉成 train.jsonl

在專案根目錄執行以下命令。範例使用容器裡的 Python 和 PyArrow，逐批讀取訓練集。輸出檔已存在時會停止，以免覆寫。輸入有誤時，已寫入的部分會留在 `train.jsonl.partial`，修正後可移走該檔再重跑。

```bash
docker compose exec -T -w /workspace/work unsloth python - <<'PY'
import json
from pathlib import Path
import pyarrow.parquet as pq
from prepare_blind_captions import a1111_tag

def read_rows(path):
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
    else:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2048):
            yield from batch.to_pylist()

source = Path("datasets/muse-clean")
files = sorted(p for p in source.iterdir() if p.suffix in {".parquet", ".jsonl"})
if not files:
    raise SystemExit("找不到已清洗的 Parquet 或 JSONL")
out = Path("datasets/muse-a1111/train.jsonl")
out.parent.mkdir(parents=True, exist_ok=True)
if out.exists():
    raise SystemExit(f"{out} 已存在")
temp = out.with_suffix(".jsonl.partial")
system = "Convert the scene into one line of comma-separated English Danbooru tags for A1111. Output only tags supported by the description."
count = 0
with temp.open("x", encoding="utf-8") as f:
    for path in files:
        for i, row in enumerate(read_rows(path), 1):
            tags = row.get("summary_tags")
            if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
                raise ValueError(f"{path} 第 {i} 筆的 summary_tags 必須是字串陣列")
            formatted = dict.fromkeys(a1111_tag(t) for t in tags if t.strip())
            target = ", ".join(formatted)
            scenes = [v.strip() for k, v in row.items()
                      if k.startswith("summary_") and k != "summary_tags"
                      and isinstance(v, str) and v.strip()]
            if not target or not scenes:
                raise ValueError(f"{path} 第 {i} 筆缺少描述或標籤")
            for scene in scenes:
                messages = [
                    {"role": "system", "content": system},
                    {"role": "user", "content": scene},
                    {"role": "assistant", "content": target},
                ]
                f.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
                count += 1
if not count:
    raise SystemExit("沒有可轉換的資料")
temp.rename(out)
print(f"{out} 共 {count:,} 筆")
PY
```

上面的例子會產生三筆，三筆的 assistant 都只回答 `black cat, sitting, window`。不用填 `reasoning_content`，也不用手動加入 `<think>` 或 Muse 控制符號。

## WebUI 設定

在「資料集管理」選取原始分片時，可直接使用「多語言展開 → OpenAI messages」。
輸入勾選 `summary_ja`、`summary_en`。若來源有角色和作品標籤陣列，頁面會預選
`character → copyright → summary_tags`，每個語言各產生一筆對話，共用同一個回答。
合併順序依勾選先後決定，取消再勾選可移到最後。若只要前面程式範例的摘要標籤，
請只勾選 `summary_tags`。WebUI 不會判斷角色或作品是否出現在描述裡。

預設建議會開啟「A1111 標籤格式」、「標籤去重」和「移除空標籤」。
例如角色欄為 `["mimi_(cat)"]`、作品欄為 `[]`、摘要標籤為 `["mimi (cat)", " ", "sitting"]`，
整理後的回答是 `mimi \(cat\), sitting`。若所有輸出都空白，WebUI 會略過該筆。

| 欄位 | 值 |
|---|---|
| 來源模型 | `meta-models/Muse-Glimmer-1.5-30B` 或含官方 tokenizer 和模板的本機模型目錄 |
| 模型載入器 | 自動偵測 |
| Hugging Face dataset | `/workspace/work/datasets/muse-a1111` |
| Config / Split | Config 留空，Split 填 `train` |
| 資料格式 | OpenAI messages / tools |
| 最多樣本數 | `0` 代表使用轉換後的全部樣本 |
| 只訓練 assistant | 勾選 |
| 短樣本 packing | 第一輪先不勾 |
| 空 think 區塊 | Muse 對話使用原生模板，這個選項不影響 Muse |

完整 Muse 使用多模態載入器，這裡只微調語言層。請保留[官方模板](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/chat_template.jinja)的 `{% generation %}` 標記，runner 會依它決定哪些 token 計入 loss。已提供的推理也會計入 assistant 回合。runner 為此任務預設使用 `reasoning_effort=low`，直接使用 runner 的 JSON 設定檔時可改為 `medium`、`high` 或 `xhigh`。推論時建議沿用相同的 system 指令與推理強度。
