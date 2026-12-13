import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("prepare_blind_captions", ROOT / "work" / "prepare_blind_captions.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def row(**overrides):
    base = {
        "id": 1, "rating": "e", "summary_ja": "電車の中で、桂言葉は男性キャラクターに触られながら自慰行為にふけっている。",
        "copyright": ["school days"], "character": ["katsura kotonoha"],
        "summary_tags": ["1girl", "2boys", "hetero", "penis", "handjob", "train interior"],
        "general": ["1girl", "2boys", "hetero", "penis", "handjob", "train interior", "censored"],
    }
    base.update(overrides)
    return base


def test_tags_are_a1111_style_and_ordered():
    text = script.build_tags(row(character=["artoria pendragon (fate)"], copyright=["fate_(series)"]), nsfw_tag=True)
    assert text.startswith("nsfw, artoria pendragon \\(fate\\), fate \\(series\\), 1girl, ")
    assert text.endswith("train interior")
    sfw = script.build_tags(row(rating="s"), nsfw_tag=True)
    assert not sfw.startswith("nsfw")


def test_messages_use_system_and_template():
    sample = script.build_messages(row(), "SYS", "変換して：\n{scene}", nsfw_tag=False)
    roles = [m["role"] for m in sample["messages"]]
    assert roles == ["system", "user", "assistant"]
    assert sample["messages"][0]["content"] == "SYS"
    assert sample["messages"][1]["content"].startswith("変換して：\n電車の中で")
    assert sample["messages"][2]["content"].startswith("katsura kotonoha, school days, 1girl")


def test_underage_rows_are_dropped():
    assert script.is_blocked(row(general=["1girl", "loli"]), script.BLOCK_TAGS, script.BLOCK_WORDS)
    assert script.is_blocked(row(summary_ja="幼女が公園で遊んでいる。"), script.BLOCK_TAGS, script.BLOCK_WORDS)
    assert not script.is_blocked(row(), script.BLOCK_TAGS, script.BLOCK_WORDS)


def test_main_writes_mixed_shuffled_dataset(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    rows = [row(id=i, rating="e" if i % 2 else "s", summary_ja=f"場面{i}：" + "描写" * 10) for i in range(40)]
    rows.append(row(id=99, general=["loli"]))  # 要被剔除
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "shard.parquet")
    mix = tmp_path / "rp.jsonl"
    mix.write_text(json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}) + "\n", encoding="utf-8")

    script.main([
        "--parquet", str(tmp_path / "shard.parquet"), "--output", str(tmp_path / "out"),
        "--max-samples", "10", "--r18-ratio", "0.5", "--mix", str(mix),
    ])
    lines = [json.loads(l) for l in (tmp_path / "out" / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 11
    stats = json.loads((tmp_path / "out" / "stats.json").read_text(encoding="utf-8"))
    assert stats["blind_captions"]["r18"] == 5 and stats["blind_captions"]["sfw"] == 5
    assert stats["mixed_in"] == 1 and stats["rejected"] == 1
    assert "handjob" in (tmp_path / "out" / "tag_vocab.txt").read_text(encoding="utf-8")
    assistant = [l["messages"][-1]["content"] for l in lines if l["messages"][0]["role"] == "system"]
    assert sum(1 for a in assistant if a.startswith("nsfw")) == 5

    # --mix-samples 只抽部分角色扮演資料當複習
    mix.write_text("".join(json.dumps({"messages": [{"role": "user", "content": str(i)}, {"role": "assistant", "content": "yo"}]}) + "\n" for i in range(20)), encoding="utf-8")
    script.main([
        "--parquet", str(tmp_path / "shard.parquet"), "--output", str(tmp_path / "out2"),
        "--max-samples", "10", "--mix", str(mix), "--mix-samples", "4",
    ])
    stats = json.loads((tmp_path / "out2" / "stats.json").read_text(encoding="utf-8"))
    assert stats["mixed_in"] == 4 and stats["written"] == 14

    # --max-samples 0：全部保留、串流寫出，混入的資料接在後面
    script.main(["--parquet", str(tmp_path / "shard.parquet"), "--output", str(tmp_path / "all"),
                 "--max-samples", "0", "--mix", str(mix), "--mix-samples", "2"])
    stats = json.loads((tmp_path / "all" / "stats.json").read_text(encoding="utf-8"))
    assert stats["blind_captions"]["streamed_all"] == 40 and stats["written"] == 42
    tail = (tmp_path / "all" / "train.jsonl").read_text(encoding="utf-8").splitlines()[-2:]
    assert all(json.loads(l)["messages"][0]["role"] == "user" for l in tail)


def test_coverage_sampling_keeps_rows_with_rare_tags(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    common = ["1girl", "solo", "long hair", "breasts", "smile"]
    rows = [row(id=i, summary_tags=common) for i in range(30)]
    rows += [row(id=100 + i, summary_tags=common + [f"rare tag {i}"]) for i in range(5)]
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "shard.parquet")
    script.main(["--parquet", str(tmp_path / "shard.parquet"), "--output", str(tmp_path / "cov"),
                 "--max-samples", "4", "--min-per-tag", "2"])
    stats = json.loads((tmp_path / "cov" / "stats.json").read_text(encoding="utf-8"))
    # 前兩列把常見標籤湊到 2 次，之後只有帶稀有標籤的 5 列會被涵蓋式收下；
    # 其餘走隨機配額：max-samples 4 × r18 比例 0.5 = 2 列（測試列全是 rating e）
    assert stats["blind_captions"]["covered"] == 7 and stats["written"] == 9
    lines = [json.loads(l)["messages"][-1]["content"] for l in (tmp_path / "cov" / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum(1 for l in lines if "rare tag" in l) == 5
