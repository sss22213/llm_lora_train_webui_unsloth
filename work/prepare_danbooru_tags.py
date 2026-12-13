"""從 danbooru2026 metadata 造出 tag 補全訓練資料（prompt/completion 格式）。

DanTagGen/TIPO 式任務：給 rating＋copyright＋character＋部分 general tags
（hint），模型補全其餘 general tags。只用 metadata/posts-snapshot.parquet，
不需下載任何圖片。輸出 train.jsonl 到 --output，WebUI 資料集欄位填該目錄
（容器內路徑），資料格式選 prompt_completion。

用法（容器內或本機皆可，需 pyarrow、huggingface_hub）：
    python prepare_danbooru_tags.py [--max-samples 500000] [--min-score 5]
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pyarrow.parquet as pq

REPO_ID = "nyanko-devs/danbooru2026"
PARQUET_IN_REPO = "metadata/posts-snapshot.parquet"

COLUMNS = [
    "id", "rating", "score", "is_deleted", "is_banned", "is_pending",
    "tag_count_general", "tag_string_general", "tag_string_character",
    "tag_string_copyright",
]


def build_pair(row: dict, rng: random.Random) -> dict:
    general = row["tag_string_general"].split()
    rng.shuffle(general)
    # hint 取 5%～50% 的 general tags，其餘為補全目標；目標維持
    # danbooru 原本的字母序，讓輸出順序穩定可學。
    hint_count = max(1, int(len(general) * rng.uniform(0.05, 0.5)))
    hint = general[:hint_count]
    target = sorted(general[hint_count:])
    prompt_lines = [f"rating: {row['rating']}"]
    if row["tag_string_copyright"]:
        prompt_lines.append(f"copyright: {row['tag_string_copyright']}")
    if row["tag_string_character"]:
        prompt_lines.append(f"character: {row['tag_string_character']}")
    prompt_lines.append(f"hint: {' '.join(hint)}")
    prompt_lines.append("tags:")
    return {"prompt": "\n".join(prompt_lines), "completion": " " + " ".join(target)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, default=None,
                        help="本機 parquet 路徑；未指定則自 HF 下載（4.1GB）")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).parent / "datasets" / "danbooru-tags")
    parser.add_argument("--max-samples", type=int, default=500_000)
    parser.add_argument("--ratings", default="g,s",
                        help="保留的 rating，逗號分隔（g/s/q/e）")
    parser.add_argument("--min-score", type=int, default=5)
    parser.add_argument("--min-general", type=int, default=10)
    parser.add_argument("--max-general", type=int, default=60)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    parquet_path = args.parquet
    if parquet_path is None:
        from huggingface_hub import hf_hub_download

        print(f"下載 {REPO_ID}/{PARQUET_IN_REPO} …", flush=True)
        parquet_path = hf_hub_download(
            REPO_ID, PARQUET_IN_REPO, repo_type="dataset"
        )

    ratings = set(args.ratings.split(","))
    rng = random.Random(args.seed)
    reservoir: list[dict] = []
    seen_matches = 0

    parquet = pq.ParquetFile(parquet_path)
    for group_index in range(parquet.metadata.num_row_groups):
        table = parquet.read_row_group(group_index, columns=COLUMNS)
        columns = {name: table[name].to_pylist() for name in COLUMNS}
        for i in range(table.num_rows):
            if (
                columns["is_deleted"][i] or columns["is_banned"][i]
                or columns["is_pending"][i]
                or columns["rating"][i] not in ratings
                or (columns["score"][i] or 0) < args.min_score
                or not args.min_general <= columns["tag_count_general"][i] <= args.max_general
            ):
                continue
            row = {name: columns[name][i] for name in COLUMNS}
            # 每筆用 post id 決定亂數，結果與掃描順序無關、可重現。
            pair = build_pair(row, random.Random(f"{args.seed}-{row['id']}"))
            seen_matches += 1
            if len(reservoir) < args.max_samples:
                reservoir.append(pair)
            else:  # reservoir sampling：所有符合條件的列等機率入選
                j = rng.randrange(seen_matches)
                if j < args.max_samples:
                    reservoir[j] = pair
        if (group_index + 1) % 20 == 0 or group_index + 1 == parquet.metadata.num_row_groups:
            print(
                f"row group {group_index + 1}/{parquet.metadata.num_row_groups}"
                f"｜符合條件 {seen_matches:,}｜收集 {len(reservoir):,}",
                flush=True,
            )

    args.output.mkdir(parents=True, exist_ok=True)
    train_path = args.output / "train.jsonl"
    with train_path.open("w", encoding="utf-8") as handle:
        for pair in reservoir:
            handle.write(json.dumps(pair, ensure_ascii=False) + "\n")
    print(f"完成：{train_path}（{len(reservoir):,} 筆，來自 {seen_matches:,} 筆符合條件的 post）")


if __name__ == "__main__":
    main()
