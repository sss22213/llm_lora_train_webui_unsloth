"""Read-only dataset sources and streaming format conversion for LoRA Forge."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import re
from contextlib import ExitStack
from itertools import islice
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .dataset_sampling import Sampling, SamplingPlan


SUFFIXES = (".jsonl", ".jsonl.gz", ".parquet", ".csv")


def supported(name: str) -> bool:
    return (
        name.lower().endswith(SUFFIXES)
        and not re.search(r"[\\\x00-\x1f]", name)
        and all(part and not part.startswith(".") for part in name.split("/"))
    )


def local_files(root: Path):
    if root.is_symlink():
        raise ValueError("資料集目錄不可使用符號連結")
    for folder, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and not (Path(folder) / d).is_symlink())
        for name in sorted(files):
            path = Path(folder) / name
            relative = path.relative_to(root).as_posix()
            if supported(relative) and not path.is_symlink() and path.is_file():
                yield {"path": relative, "size": path.stat().st_size}


def source_path(root: Path, name: str) -> Path:
    path = root / name
    if not supported(name) or path.resolve() != path or not path.is_file():
        raise ValueError(f"找不到檔案或路徑不允許：{name}")
    return path


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    files: list[str] = Field(min_length=1, max_length=20000)

    @model_validator(mode="after")
    def validate_files(self):
        if len(set(self.files)) != len(self.files) or not all(map(supported, self.files)):
            raise ValueError("請選擇不同的資料檔案")
        return self


class Mapping(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["pair", "expand", "messages", "sharegpt", "text", "prompt_completion"]
    inputs: list[str] = Field(min_length=1, max_length=64)
    target: str = ""
    targets: list[str] | None = Field(default=None, min_length=1, max_length=64)
    reasoning: str = ""
    tools: str = ""
    system: str = Field(default="", max_length=32768)
    separator: str = Field(default=", ", max_length=100)
    a1111: bool = False
    dedupe_tags: bool = False
    remove_empty_tags: bool = False
    validation_percent: int = Field(default=0, ge=0, le=50)
    group_by: str = ""
    sampling: Sampling | None = None

    @model_validator(mode="after")
    def check_mapping(self):
        if (not all(self.inputs) or len(set(self.inputs)) != len(self.inputs)
                or (self.mode not in ("pair", "expand") and len(self.inputs) != 1)):
            raise ValueError("請檢查輸入欄位")
        if self.targets is not None and (
            self.mode not in ("pair", "expand") or self.target
            or not all(self.targets) or len(set(self.targets)) != len(self.targets)
        ):
            raise ValueError("請檢查輸出欄位與轉換模式")
        if self.mode in ("pair", "expand", "prompt_completion") and not (self.target or self.targets):
            raise ValueError("請選擇輸出欄位")
        if self.validation_percent and not self.group_by:
            raise ValueError("切分驗證集需要分組欄位")
        if self.sampling and self.sampling.mode == "coverage" and self.mode not in ("pair", "expand"):
            raise ValueError("稀有標籤優先僅適用於問答或多語言展開")
        return self

    @property
    def dataset_format(self) -> str:
        return "messages" if self.mode in ("pair", "expand") else self.mode


class PreviewRequest(Selection):
    mapping: Mapping | None = None


class OutputRequest(Selection):
    output_name: str = Field(pattern=r"^[a-zA-Z0-9_-][a-zA-Z0-9._-]{0,99}$")


class Conversion(OutputRequest):
    mapping: Mapping


def read_rows(path: Path, columns=None):
    """Keep the working set independent of the number of shards/rows."""
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        import pyarrow.parquet as pq

        with pq.ParquetFile(path) as parquet:
            for batch in parquet.iter_batches(batch_size=256, columns=columns):
                yield from batch.to_pylist()
        return
    opener = gzip.open if suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
        if suffix == ".csv":
            reader = csv.DictReader(handle, strict=True)
            if reader.fieldnames and len(set(reader.fieldnames)) != len(reader.fieldnames):
                raise ValueError("CSV 欄位名稱重複")
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError("CSV 欄位數量不符")
                yield row
        else:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def rows(root: Path, files: list[str], columns=None):
    for name in files:
        number = 1
        try:
            for row in read_rows(source_path(root, name), columns):
                if not isinstance(row, dict):
                    raise ValueError("每筆資料必須是物件")
                yield name, number, row
                number += 1
        except (OSError, ValueError, csv.Error) as exc:
            raise ValueError(f"{name} 第 {number} 筆：{exc}") from exc


def as_text(value, field: str) -> str:
    if isinstance(value, (str, int, float)) and value != "":
        return str(value)
    raise ValueError(f"欄位缺失、空白或型別不符：{field}")


def array(value, field: str) -> list:
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, list):
        raise ValueError(f"需要陣列：{field}")
    return value


def merged_tags(row: dict, mapping: Mapping) -> list[str] | None:
    """Merge outputs in selection order. Legacy single-target mappings keep their defaults."""
    fields = mapping.targets or [mapping.target]
    tags = []
    for field in fields:
        if field not in row:
            raise ValueError(f"欄位缺失、空白或型別不符：{field}")
        value = row[field]
        if (mapping.remove_empty_tags or len(fields) > 1) and (
            value is None or (isinstance(value, str) and not value.strip())
        ):
            continue
        if isinstance(value, list):
            if not value and len(fields) == 1 and not mapping.remove_empty_tags:
                raise ValueError(f"需要字串陣列：{field}")
            for tag in value:
                if tag is None and mapping.remove_empty_tags:
                    continue
                if not isinstance(tag, str):
                    raise ValueError(f"需要字串陣列：{field}")
                if mapping.a1111:
                    tag = tag.replace("_", " ").replace("(", r"\(").replace(")", r"\)")
                tags.append(tag)
        elif mapping.a1111 or (mapping.sampling and mapping.sampling.mode == "coverage"):
            raise ValueError(f"需要字串陣列：{field}")
        else:
            tags.append(as_text(value, field))

    if mapping.remove_empty_tags:
        tags = [trimmed for tag in tags if (trimmed := tag.strip())]
    if not tags:
        if mapping.remove_empty_tags:
            return None
        raise ValueError("缺少輸出內容")
    if mapping.dedupe_tags:
        tags = list(dict.fromkeys(tags))
    return tags


def convert_row(row: dict, mapping: Mapping, *, output_tags=None):
    """Yield one sample per input language, sharing the same merged answer."""
    key = mapping.inputs[0]
    value = row.get(key)
    if mapping.mode == "text":
        yield key, {"text": as_text(value, key)}
        return
    if mapping.mode in ("messages", "sharegpt"):
        turns = array(value, key)
        if not turns or not all(isinstance(turn, dict) for turn in turns):
            raise ValueError(f"對話格式錯誤：{key}")
        if mapping.mode == "sharegpt":
            if any("from" not in turn or "value" not in turn for turn in turns):
                raise ValueError(f"對話格式錯誤：{key}")
            yield key, {"conversations": turns}
        else:
            if any(not turn.get("role") or ("content" not in turn and "tool_calls" not in turn)
                   for turn in turns):
                raise ValueError(f"對話格式錯誤：{key}")
            sample = {"messages": turns}
            if mapping.tools and row.get(mapping.tools) is not None:
                sample["tools"] = array(row[mapping.tools], mapping.tools)
            yield key, sample
        return

    if mapping.mode == "prompt_completion":
        target = row.get(mapping.target)
        yield key, {"prompt": as_text(value, key), "completion": as_text(target, mapping.target)}
        return
    tags = merged_tags(row, mapping)
    if tags is None:
        return
    if output_tags is not None:
        output_tags.extend(tags)

    assistant = {"role": "assistant", "content": mapping.separator.join(tags)}
    if mapping.reasoning and row.get(mapping.reasoning) is not None:
        assistant["reasoning_content"] = row[mapping.reasoning]
    prefix = [{"role": "system", "content": mapping.system}] if mapping.system else []
    fields = [(field, as_text(row[field], field)) for field in mapping.inputs
              if row.get(field) is not None and row[field] != ""]
    if not fields or (mapping.mode == "pair" and fields[0][0] != key):
        raise ValueError("缺少輸入內容")
    if mapping.mode == "pair":
        fields = [(key, "\n\n".join(text for _, text in fields))]
    for field, text in fields:
        yield field, {"messages": [*prefix, {"role": "user", "content": text}, assistant]}


def mapped_examples(name: str, number: int, row: dict, mapping: Mapping, *, collect_tags=False):
    """Use identical grouping and eligibility rules for counting, preview and export."""
    try:
        split = "train"
        if mapping.validation_percent:
            group = as_text(row.get(mapping.group_by), mapping.group_by)
            bucket = int.from_bytes(hashlib.blake2s(group.encode(), digest_size=4).digest(), "big") % 100
            if bucket < mapping.validation_percent:
                split = "validation"
        tags = [] if collect_tags and split == "train" else None
        for field, sample in convert_row(row, mapping, output_tags=tags):
            yield split, field, sample, tags
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} 第 {number} 筆：{exc}") from exc


def map_sample(name: str, number: int, row: dict, mapping: Mapping, plan: SamplingPlan | None = None):
    for split, field, sample, _ in mapped_examples(name, number, row, mapping):
        if plan and not plan.accept(name, split, field):
            # A valid example outside the sample is not an empty output.
            yield split, field, None
            continue
        try:
            yield split, field, json.dumps(sample, ensure_ascii=False, allow_nan=False)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{name} 第 {number} 筆：{exc}") from exc


def parquet_row_count(root: Path, files: list[str]) -> int | None:
    """Use only footers for the initial estimate. Keep previews bounded."""
    if len(files) > 256 or not all(name.lower().endswith(".parquet") for name in files):
        return None
    import pyarrow.parquet as pq

    try:
        return sum(pq.read_metadata(source_path(root, name)).num_rows for name in files)
    except (OSError, ValueError):
        return None


def preview(root: Path, request: PreviewRequest) -> dict:
    samples, columns = [], {}
    array_columns = {}
    for name, number, row in islice(rows(root, request.files), 5):
        columns.update(dict.fromkeys(row))
        array_columns.update(dict.fromkeys(k for k, v in row.items() if isinstance(v, list)))
        before = json.dumps(row, ensure_ascii=False, indent=2, default=str)
        after = []
        if request.mapping:
            for split, field, line in map_sample(name, number, row, request.mapping):
                after.append({"split": split, "field": field, "json": line[:16384], "truncated": len(line) > 16384})
        samples.append({"file": name, "number": number, "raw": before[:32768],
                        "truncated": len(before) > 32768, "outputs": after})
    if not samples:
        raise ValueError("沒有可轉換的資料")
    result = {"columns": list(columns), "array_columns": list(array_columns), "samples": samples}
    if request.mapping is None:
        result["source_rows"] = parquet_row_count(root, request.files)
    return result


def convert(root: Path, request: Conversion, destination: Path, progress) -> None:
    counts = {"rows": 0, "train": 0, "validation": 0, "fields": {}}
    mapping = request.mapping
    columns = None
    plan = None
    if mapping.sampling:
        plan = SamplingPlan(mapping.sampling)
        # Avoid decoding large unused Parquet columns during both passes.
        columns = sorted(set(mapping.inputs + (mapping.targets or []) + [
            mapping.target, mapping.group_by, mapping.reasoning, mapping.tools]) - {""})
        collect_tags = mapping.sampling.mode == "coverage"
        scanned = 0
        for name, number, row in rows(root, request.files, columns):
            if scanned % 256 == 0:
                progress(phase="counting", rows=scanned, file=name)
            for split, field, _, tags in mapped_examples(name, number, row, mapping, collect_tags=collect_tags):
                plan.observe(name, number, split, field, tags)
            scanned += 1
        progress(phase="counting", rows=scanned)
        counts.update(phase="sampling", source_rows=scanned, **plan.prepare())

    with ExitStack() as stack:
        streams = {}
        for name, number, row in rows(root, request.files, columns):
            if counts["rows"] % 256 == 0:
                progress(**counts, file=name)
            emitted = False
            for split, field, line in map_sample(name, number, row, mapping, plan):
                emitted = True
                if line is None:
                    continue
                if split not in streams:
                    streams[split] = stack.enter_context((destination / f"{split}.jsonl").open("x", encoding="utf-8"))
                streams[split].write(line + "\n")
                counts[split] += 1
                counts["fields"][field] = counts["fields"].get(field, 0) + 1
            if not emitted:
                counts["skipped"] = counts.get("skipped", 0) + 1
            counts["rows"] += 1
    if plan:
        if plan.positions != plan.sizes or counts["rows"] != scanned or any(
            counts[split] != target for split, target in counts["targets"].items()
        ):
            raise ValueError("抽樣期間來源資料有變動，請重新轉換")
        counts["phase"] = "done"
    progress(**counts)
    if not counts["train"]:
        raise ValueError("訓練集沒有樣本，請檢查資料與切分比例")
