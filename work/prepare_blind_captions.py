#!/usr/bin/env python3
"""把 dartags/danbooru-2408-blind-captions 轉成「場面描述 → A1111 Danbooru 標籤」的訓練資料。

資料集每列有 summary_ja（日文一句話場面描述）、rating、character、copyright、
general（貼文全部標籤）、summary_tags（描述裡真的提到的標籤）。訓練目標用
summary_tags 而不是 general：general 有很多從文字看不出來的標籤（畫風、年份、
censored），拿它當答案會教模型憑空補標籤，和「精準」正好相反。

輸出 messages 格式的 train.jsonl（system / user / assistant），WebUI 資料集欄位填
輸出目錄（容器內路徑），資料格式選 messages，empty_think 選 mask：這批樣本沒有
思考，遮罩後不會把思考往短的推，思考長度靠一起混進來的角色扮演資料撐住。

    python prepare_blind_captions.py --shards 3 --max-samples 40000 --r18-ratio 0.5 \\
        --mix /workspace/work/datasets/aratako-rp-think1/train.jsonl

三種取樣方式：
  --max-samples N              隨機抽 N 列（q/e 與 g/s 依 --r18-ratio 分配）
  --min-per-tag K              涵蓋式抽樣：每個標籤至少出現 K 次，含稀有標籤的列全收，
                               其餘常見組合再用 --max-samples 隨機補；掃 27 個分片、
                               K=30 大約得到 30 到 50 萬列，詞彙表就學完了
  --max-samples 0              真的全用（不抽樣、不平衡、串流寫出，不占記憶體）

--mix 會把另一份 messages 格式的 train.jsonl（例如 test4 用的角色扮演資料）併進來
（--mix-samples 可只抽部分當複習），一次訓出同時會角色扮演和轉標籤的 LoRA。
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import re
from pathlib import Path

REPO_ID = "dartags/danbooru-2408-blind-captions"
SHARD_COUNT = 27
SHARD_TEMPLATE = "data/train-{index:05d}-of-00027.parquet"
COLUMNS = ["id", "summary_ja", "rating", "copyright", "character", "summary_tags", "general"]

DEFAULT_SYSTEM = (
    "あなたはイラスト生成用プロンプトの専門家です。与えられた場面描写を、"
    "Stable Diffusion WebUI（A1111）向けの Danbooru タグに変換してください。"
    "描写に含まれる要素だけをタグにし、存在しないタグを作らず、"
    "タグはカンマ区切りで一行に出力してください。"
)
DEFAULT_USER_TEMPLATE = "{scene}"

PAREN = re.compile(r"([()])")

def a1111_tag(tag: str) -> str:
    """danbooru 標籤 → A1111 寫法：底線改空白、括號跳脫。"""
    return PAREN.sub(r"\\\1", tag.replace("_", " ")).strip()


def build_tags(row: dict, nsfw_tag: bool) -> str:
    """assistant 要輸出的標籤串：nsfw → 角色 → 作品 → 描述提到的標籤，去重、保序。"""
    ordered: list[str] = []
    if nsfw_tag and row["rating"] in ("q", "e"):
        ordered.append("nsfw")
    for tag in list(row.get("character") or []) + list(row.get("copyright") or []) + list(row.get("summary_tags") or []):
        tag = a1111_tag(tag)
        if tag and tag not in ordered:
            ordered.append(tag)
    return ", ".join(ordered)


def build_messages(row: dict, system: str, user_template: str, nsfw_tag: bool) -> dict:
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user_template.format(scene=row["summary_ja"].strip())},
            {"role": "assistant", "content": build_tags(row, nsfw_tag)},
        ]
    }


def shard_paths(args) -> list[Path]:
    if args.parquet:
        return [Path(p) for p in args.parquet]
    from huggingface_hub import hf_hub_download

    paths = []
    for index in range(args.shards):
        name = SHARD_TEMPLATE.format(index=index)
        print(f"下載 {REPO_ID}/{name} …", flush=True)
        paths.append(Path(hf_hub_download(REPO_ID, name, repo_type="dataset")))
    return paths


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parquet", nargs="*", help="本機分片路徑；未指定則從 HF 下載前 --shards 個分片（每個約 135 MB、23 萬列）")
    parser.add_argument("--shards", type=int, default=3, help=f"下載的分片數（共 {SHARD_COUNT}）")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "datasets" / "blind-captions")
    parser.add_argument("--max-samples", type=int, default=40_000, help="隨機抽樣上限；0 = 全部保留（串流寫出）")
    parser.add_argument("--min-per-tag", type=int, default=0,
                        help="涵蓋式抽樣：每個標籤至少出現這麼多次，含未達標標籤的列直接收下（0 = 關閉）")
    parser.add_argument("--r18-ratio", type=float, default=0.5, help="q/e 樣本占的比例，其餘給 g/s")
    parser.add_argument("--ratings", default="g,s,q,e", help="保留的 rating，逗號分隔")
    parser.add_argument("--min-chars", type=int, default=20, help="summary_ja 最少字數")
    parser.add_argument("--min-tags", type=int, default=5)
    parser.add_argument("--max-tags", type=int, default=40)
    parser.add_argument("--no-nsfw-tag", action="store_true", help="q/e 樣本不在開頭加 nsfw 標籤")
    parser.add_argument("--system", default=DEFAULT_SYSTEM, help="system prompt；要和推論時用的一模一樣")
    parser.add_argument("--system-file", type=Path, help="從檔案讀 system prompt（優先於 --system）")
    parser.add_argument("--user-template", default=DEFAULT_USER_TEMPLATE, help="user 內容樣板，{scene} 會換成場面描述")
    parser.add_argument("--block-tags", default="", help="額外剔除的標籤，逗號分隔")
    parser.add_argument("--mix", type=Path, nargs="*", default=[], help="一併打散進來的其他 messages 格式 train.jsonl")
    parser.add_argument("--mix-samples", type=int, default=0,
                        help="每個 --mix 檔最多抽幾筆（0 = 整份）；在已合併角色扮演的模型上加訓標籤時，抽幾千筆當複習就夠")
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args(argv)
    args.ratings = set(args.ratings.split(","))
    system = args.system_file.read_text(encoding="utf-8").strip() if args.system_file else args.system

    import pyarrow.parquet as pq

    rng = random.Random(args.seed)
    keep_all = args.max_samples == 0
    quota = {"r18": int(args.max_samples * args.r18_ratio)}
    quota["sfw"] = args.max_samples - quota["r18"]
    pools: dict[str, list[dict]] = {"r18": [], "sfw": []}
    covered: list[dict] = []          # 涵蓋式抽樣直接收下的列
    seen = {"r18": 0, "sfw": 0}
    rejected = collections.Counter()
    vocab: collections.Counter = collections.Counter()      # 全部符合條件列的標籤次數
    kept_counts: collections.Counter = collections.Counter()  # 已收下列的標籤次數（涵蓋式用）

    args.output.mkdir(parents=True, exist_ok=True)
    train_path = args.output / "train.jsonl"
    stream = train_path.open("w", encoding="utf-8") if keep_all else None
    streamed = 0

    for path in shard_paths(args):
        table = pq.read_table(path, columns=COLUMNS)
        for row in table.to_pylist():
            pool = "r18" if row["rating"] in ("q", "e") else "sfw"
            seen[pool] += 1
            tags = row["summary_tags"] or []
            vocab.update(tags)
            sample = build_messages(row, system, args.user_template, not args.no_nsfw_tag)
            if stream is not None:
                stream.write(json.dumps(sample, ensure_ascii=False) + "\n")
                streamed += 1
                continue
            if args.min_per_tag and any(kept_counts[tag] < args.min_per_tag for tag in tags):
                covered.append(sample)
                kept_counts.update(tags)
            elif len(pools[pool]) < quota[pool]:
                pools[pool].append(sample)
            else:  # reservoir sampling：分片內外所有符合條件的列等機率入選
                j = rng.randrange(seen[pool])
                if j < quota[pool]:
                    pools[pool][j] = sample
        print(
            f"{path.name}：符合條件 r18 {seen['r18']:,} / sfw {seen['sfw']:,}，剔除 {rejected['filtered']:,}"
            + (f"，涵蓋式已收 {len(covered):,}" if args.min_per_tag else ""),
            flush=True,
        )

    rows = covered + pools["r18"] + pools["sfw"]
    mixed = 0
    for extra in args.mix:
        with extra.open(encoding="utf-8") as handle:
            extra_rows = [json.loads(line) for line in handle if line.strip()]
        if args.mix_samples and len(extra_rows) > args.mix_samples:
            extra_rows = rng.sample(extra_rows, args.mix_samples)
        rows.extend(extra_rows)
        mixed += len(extra_rows)
    if stream is not None:
        # 全用模式：blind-captions 已串流寫出，混入的資料接在後面即可，訓練時 dataloader 會打散。
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.close()
        rows_written = streamed + len(rows)
    else:
        rng.shuffle(rows)
        with train_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        rows_written = len(rows)
    (args.output / "tag_vocab.txt").write_text(
        "\n".join(f"{tag}\t{count}" for tag, count in vocab.most_common()), encoding="utf-8"
    )
    blind_total = streamed if keep_all else len(covered) + len(pools["r18"]) + len(pools["sfw"])
    stats = {
        "blind_captions": {"r18": len(pools["r18"]), "sfw": len(pools["sfw"]), "covered": len(covered),
                           "streamed_all": streamed, "total": blind_total},
        "mixed_in": mixed, "written": rows_written, "seen": seen, "rejected": rejected["filtered"],
        "min_per_tag": args.min_per_tag, "vocab_size": len(vocab),
        "tags_reaching_min": sum(1 for t in vocab if kept_counts[t] >= min(args.min_per_tag, vocab[t])) if args.min_per_tag else None,
        "system": system, "user_template": args.user_template,
    }
    (args.output / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"完成：{train_path}（blind-captions {blind_total:,} 筆"
        + (f"，其中涵蓋式 {len(covered):,}" if args.min_per_tag else "")
        + f"，混入 {mixed:,}，共 {rows_written:,} 筆；詞彙表 {len(vocab):,} 個標籤 → tag_vocab.txt）"
    )


if __name__ == "__main__":
    main()
