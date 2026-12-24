import gzip
import json
import threading
import time
from collections import Counter
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import webui.dataset_manager as datasets
from webui.dataset_io import Mapping, convert_row
from webui.dataset_manager import DatasetManager, dataset_router

SECRET = "hf_test_only"
SHA = "a" * 40


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "datasets"
    root.mkdir()
    manager = DatasetManager(root, tmp_path / "history", lambda: SECRET)
    app = FastAPI()
    app.include_router(dataset_router(manager))
    return root, TestClient(app, base_url="http://testserver/api/datasets/"), manager


def write(path, *rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def wait(client):
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        job = client.get("jobs").json()[0]
        if job["status"] not in ("running", "cancelling"):
            return job
        time.sleep(.02)
    pytest.fail("dataset job timed out")


def test_expand_does_not_clean_or_overwrite(workspace):
    root, client, manager = workspace
    row = {"en": "  cat  ", "ja": "猫", "tags": ["black_cat", "black_cat", "cat_(animal)"]}
    write(root / "samples.jsonl", row, row)
    original = (root / "samples.jsonl").read_bytes()
    request = {"files": ["samples.jsonl"], "mapping": {
        "mode": "expand", "inputs": ["en", "ja"], "target": "tags", "system": "tags only", "a1111": True,
    }}
    sample = client.post("preview", json=request).json()
    assert sample["columns"] == ["en", "ja", "tags"]
    outputs = sample["samples"][0]["outputs"]
    assert len(outputs) == 2
    assert json.loads(outputs[0]["json"])["messages"] == [
        {"role": "system", "content": "tags only"}, {"role": "user", "content": "  cat  "},
        {"role": "assistant", "content": r"black cat, black cat, cat \(animal\)"},
    ]
    assert list(root.iterdir()) == [root / "samples.jsonl"]
    request["output_name"] = "result"
    assert client.post("convert", json=request).status_code == 202
    job = wait(client)
    assert job["status"] == "completed" and job["format"] == "messages"
    assert job["progress"] == {"fields": {"en": 2, "ja": 2}, "rows": 2, "train": 4, "validation": 0}
    assert (root / "samples.jsonl").read_bytes() == original
    assert (root / "result/train.jsonl").read_text().splitlines() == [s["json"] for s in outputs] * 2
    assert client.post("convert", json=request).status_code == 409
    assert DatasetManager(root, manager.history, lambda: None).list() == [job]


def test_merged_tag_preview_and_export_match(workspace):
    root, client, _ = workspace
    source = root / "tags.jsonl"
    write(source, {
        "summary_ja": "猫", "summary_en": "  Cat  ", "copyright": ["story", "story"],
        "character": ["mimi_(cat)", "  ", None], "summary_tags": ["mimi (cat)", "black_cat", "", " story "],
    }, {
        "summary_ja": "空", "summary_en": "Empty", "copyright": [], "character": None,
        "summary_tags": [" ", "", None, "_"],
    }, {
        "summary_ja": "", "summary_en": "Dog", "copyright": [], "character": [],
        "summary_tags": ["dog", " dog ", "sitting"],
    })
    original = source.read_bytes()
    request = {"files": [source.name], "mapping": {
        "mode": "expand", "inputs": ["summary_ja", "summary_en"],
        "targets": ["character", "copyright", "summary_tags"], "separator": " | ",
        "a1111": True, "dedupe_tags": True, "remove_empty_tags": True,
    }}
    preview = client.post("preview", json=request).json()
    assert preview["array_columns"] == ["copyright", "character", "summary_tags"]
    samples = preview["samples"]
    assert [len(s["outputs"]) for s in samples] == [2, 0, 1]
    lines = [output["json"] for s in samples for output in s["outputs"]]
    turns = [json.loads(line)["messages"] for line in lines]
    assert [t[0]["content"] for t in turns] == ["猫", "  Cat  ", "Dog"]
    assert [t[1]["content"] for t in turns] == [r"mimi \(cat\) | story | black cat"] * 2 + ["dog | sitting"]
    assert client.post("convert", json={**request, "output_name": "merged"}).status_code == 202
    job = wait(client)
    assert job["status"] == "completed"
    assert job["progress"] == {"rows": 3, "train": 3, "validation": 0, "skipped": 1,
                               "fields": {"summary_ja": 1, "summary_en": 2}}
    assert (root / "merged/train.jsonl").read_text().splitlines() == lines
    assert source.read_bytes() == original


@pytest.mark.parametrize("dedupe,remove,expected", [
    (False, False, "cat, , cat,  cat , dog"),
    (True, False, "cat, ,  cat , dog"),
    (False, True, "cat, cat, cat, dog"),
    (True, True, "cat, dog"),
])
def test_cleanup_options_are_independent(dedupe, remove, expected):
    mapping = Mapping(mode="pair", inputs=["q"], targets=["a", "b"], reasoning="r",
                      dedupe_tags=dedupe, remove_empty_tags=remove)
    row = {"q": "question", "a": "cat", "b": ["", "cat", " cat ", "dog"], "r": "why"}
    [(_, result)] = convert_row(row, mapping)
    assert result["messages"][-1] == {"role": "assistant", "content": expected, "reasoning_content": "why"}


def test_single_output_cleanup_and_invalid_tag_errors(workspace):
    root, client, _ = workspace
    mapping = Mapping(mode="expand", inputs=["en"], target="tags", dedupe_tags=True, remove_empty_tags=True)
    [(_, result)] = convert_row({"en": "cat", "tags": ["", "cat", " cat "]}, mapping)
    assert result["messages"][-1]["content"] == "cat"
    write(root / "bad.jsonl", {"en": "cat", "tags": ["cat"], "names": [42]})
    response = client.post("preview", json={"files": ["bad.jsonl"], "mapping": {
        "mode": "expand", "inputs": ["en"], "targets": ["tags", "names"], "remove_empty_tags": True,
    }})
    assert response.status_code == 400
    assert "bad.jsonl 第 1 筆" in response.json()["detail"] and "names" in response.json()["detail"]


def test_all_empty_tags_do_not_publish_a_dataset(workspace):
    root, client, _ = workspace
    write(root / "empty.jsonl", {"en": "cat", "tags": [" ", None], "names": []})
    response = client.post("convert", json={
        "files": ["empty.jsonl"], "output_name": "empty-out",
        "mapping": {"mode": "expand", "inputs": ["en"], "targets": ["tags", "names"], "remove_empty_tags": True},
    })
    assert response.status_code == 202
    job = wait(client)
    assert job["status"] == "failed" and job["progress"]["skipped"] == 1
    assert not (root / "empty-out").exists()


@pytest.mark.parametrize("settings", [
    {"targets": []}, {"targets": ["a", "a"]}, {"targets": [""]}, {"targets": ["a"], "target": "b"},
    {"mode": "prompt_completion", "targets": ["a", "b"]}, {"mode": "text", "targets": ["a"]},
])
def test_invalid_output_selection(workspace, settings):
    _, client, _ = workspace
    mapping = {"mode": "expand", "inputs": ["en"], **settings}
    assert client.post("preview", json={"files": ["a.jsonl"], "mapping": mapping}).status_code == 422


def test_grouping_is_stable_across_shards_and_languages(workspace):
    root, client, _ = workspace
    for shard in (1, 2):
        write(root / f"{shard}.jsonl", *[
            {"id": i, "a": "A", "b": "B", "label": str(i)} for i in range(100)
        ])
    request = {"files": ["1.jsonl", "2.jsonl"], "output_name": "grouped", "mapping": {
        "mode": "expand", "inputs": ["a", "b"], "target": "label", "group_by": "id", "validation_percent": 25,
    }}
    assert client.post("convert", json=request).status_code == 202
    assert wait(client)["status"] == "completed"
    groups = []
    for split in ("train", "validation"):
        lines = (root / f"grouped/{split}.jsonl").read_text().splitlines()
        ids = {json.loads(line)["messages"][-1]["content"] for line in lines}
        assert len(lines) == 4 * len(ids) > 0
        groups.append(ids)
    assert groups[0].isdisjoint(groups[1])
    assert len(set.union(*groups)) == 100


def test_balanced_percentage_counts_eligible_conversations_and_redistributes(workspace):
    root, client, _ = workspace
    for name, size in (("a", 4), ("b", 15)):
        write(root / f"{name}.jsonl", *[
            {"en": f"en-{name}-{i}", "ja": f"ja-{name}-{i}" if i or name == "b" else "", "tags": ["cat"]}
            for i in range(size)
        ], {"en": "skip", "ja": "skip", "tags": [" "]})
    request = {"files": ["a.jsonl", "b.jsonl"], "output_name": "balanced", "mapping": {
        "mode": "expand", "inputs": ["en", "ja"], "target": "tags", "remove_empty_tags": True,
        "sampling": {"mode": "balanced", "unit": "percent", "percent": 52.8},
    }}
    assert client.post("convert", json=request).status_code == 202
    job = wait(client)
    assert job["status"] == "completed"
    stats = job["progress"]
    assert stats["available"] == {"train": 37, "validation": 0}
    assert stats["rows"] == 21 and stats["skipped"] == 2
    assert stats["fields"] == {"en": 10, "ja": 10}
    lines = (root / "balanced/train.jsonl").read_text().splitlines()
    assert len(set(lines)) == len(lines) == 20
    assert Counter(json.loads(line)["messages"][0]["content"][:4] for line in lines) == {
        "en-a": 4, "ja-a": 3, "en-b": 6, "ja-b": 7,
    }


def test_sample_reproducibility_rounding_and_limits(workspace):
    root, client, _ = workspace
    write(root / "in.jsonl", *[{"text": str(i)} for i in range(20)])

    def sample(name, **settings):
        request = {"files": ["in.jsonl"], "output_name": name, "mapping": {
            "mode": "text", "inputs": ["text"], "sampling": {"mode": "random", **settings}
        }}
        assert client.post("convert", json=request).status_code == 202
        assert wait(client)["status"] == "completed"
        return (root / name / "train.jsonl").read_text().splitlines()

    result = sample("one", percent=12.5, seed=0)
    assert len(result) == 3
    assert result == sample("two", unit="count", count=3, seed=0)
    assert result != sample("three", percent=12.5, seed=1)
    assert len(sample("tiny", percent=0.001)) == 1
    assert len(sample("all", unit="count", count=30)) == 20


def test_rare_tags_and_balanced_sampling_preserve_the_same_validation_set(workspace):
    root, client, _ = workspace
    write(root / "input.jsonl", *[
        # The stable id split puts 0 in validation and 1 in training.
        {"id": i, "ja": f"ja-{i}", "en": f"en-{i}", "character": ["rare_tag"] if i == 1 else [],
         "tags": ["cat", "cat", " "]} for i in range(300)
    ])
    results = {}
    for mode in ("balanced", "coverage"):
        request = {"files": ["input.jsonl"], "output_name": mode, "mapping": {
            "mode": "expand", "inputs": ["ja", "en"], "targets": ["character", "tags"], "a1111": True,
            "dedupe_tags": True, "remove_empty_tags": True, "group_by": "id", "validation_percent": 20,
            "sampling": {"mode": mode, "unit": "count", "count": 40, "tag_goal": 2},
        }}
        assert client.post("convert", json=request).status_code == 202
        job = wait(client)
        assert job["status"] == "completed"
        stats = job["progress"]
        assert stats["train"] == 40
        assert stats["validation"] == round(40 * stats["available"]["validation"] / stats["available"]["train"])
        results[mode] = {}
        for split in ("train", "validation"):
            lines = (root / mode / f"{split}.jsonl").read_text().splitlines()
            results[mode][split] = [json.loads(line)["messages"] for line in lines]
        train, validation = results[mode].values()
        assert Counter(pair[0]["content"][:2] for pair in train) == {"ja": 20, "en": 20}
        assert {p[0]["content"][3:] for p in train}.isdisjoint(p[0]["content"][3:] for p in validation)
    assert results["coverage"]["validation"] == results["balanced"]["validation"]
    assert any(pair[-1]["content"] == "rare tag, cat" for pair in results["coverage"]["train"])


@pytest.mark.parametrize("invalid", [
    {"percent": 0}, {"percent": 100.1}, {"unit": "count", "count": 0}, {"seed": -1},
    {"mode": "coverage"}, {"unit": "rows"}, {"tag_goal": 0},
])
def test_invalid_sampling(workspace, invalid):
    _, client, _ = workspace
    mapping = {"mode": "text", "inputs": ["text"], "sampling": {"mode": "random", **invalid}}
    assert client.post("preview", json={"files": ["a.jsonl"], "mapping": mapping}).status_code == 422


@pytest.mark.parametrize("config,row,expected", [
    (dict(mode="pair", inputs=["instruction", "input"], target="out", reasoning="why"),
     dict(instruction="I", input="there", why="because", out="OK"),
     {"messages": [dict(role="user", content="I\n\nthere"),
                   dict(role="assistant", content="OK", reasoning_content="because")]}),
    (dict(mode="messages", inputs=["chat"], tools="tools"),
     dict(chat='[{"role":"assistant","tool_calls":[]}]', tools=[{"name": "f"}]),
     dict(messages=[dict(role="assistant", tool_calls=[])], tools=[{"name": "f"}])),
    (dict(mode="sharegpt", inputs=["chat"]), {"chat": [{"from": "human", "value": "X"}]},
     {"conversations": [{"from": "human", "value": "X"}]}),
    (dict(mode="text", inputs=["body"]), dict(body=" hello "), dict(text=" hello ")),
    (dict(mode="prompt_completion", inputs=["q"], target="a"), dict(q="2+2", a=4),
     dict(prompt="2+2", completion="4")),
])
def test_formats(config, row, expected):
    mapping = Mapping(**config)
    assert list(convert_row(row, mapping)) == [(mapping.inputs[0], expected)]


def test_streaming_preview_and_failure_are_isolated(workspace):
    root, client, _ = workspace
    path = root / "bad.jsonl"
    write(path, *[{"text": str(n)} for n in range(5)], {"other": 42})
    request = {"files": [path.name], "mapping": {"mode": "text", "inputs": ["text"]}}
    assert len(client.post("preview", json=request).json()["samples"]) == 5
    request["output_name"] = "broken"
    assert client.post("convert", json=request).status_code == 202
    error = wait(client)["error"]
    assert "bad.jsonl 第 6 筆" in error and "text" in error
    assert not (root / "broken").exists()


def test_file_types(workspace):
    root, client, _ = workspace
    (root / "input.csv").write_text('text\n"a,b"\n')
    with gzip.open(root / "input.jsonl.gz", "wt") as f:
        f.write('{"text":"ok"}\n')
    files = client.get("files").json()["files"]
    assert [item["path"] for item in files] == ["input.csv", "input.jsonl.gz"]
    result = client.post("preview", json={"files": [f["path"] for f in files]}).json()
    assert [json.loads(item["raw"])["text"] for item in result["samples"]] == ["a,b", "ok"]


def test_parquet_and_runner_load_dataset(workspace):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    root, client, _ = workspace
    pq.write_table(pa.Table.from_pylist([{"id": i, "text": str(i)} for i in range(100)]), root / "input.parquet")
    request = {"files": ["input.parquet"], "mapping": {
        "mode": "text", "inputs": ["text"], "group_by": "id", "validation_percent": 20,
    }, "output_name": "out"}
    assert client.post("convert", json=request).status_code == 202
    job = wait(client)
    assert job["status"] == "completed" and job["format"] == "text"
    hf = pytest.importorskip("datasets")
    train = hf.load_dataset(job["output_directory"], split="train", cache_dir=str(root.parent / "cache"))
    assert len(train) == job["progress"]["train"] < 100


def test_sampling_parquet_estimate_and_cancellation(workspace, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    root, client, _ = workspace
    files = ["one.parquet", "two.parquet"]
    for name in files:
        pq.write_table(pa.table({"text": [str(i) for i in range(500)], "extra": range(500)}), root / name)
    preview = client.post("preview", json={"files": files}).json()
    assert preview["source_rows"] == 1000 and len(preview["samples"]) == 5
    request = {"files": files, "output_name": "sample", "mapping": {
        "mode": "text", "inputs": ["text"], "sampling": {"mode": "balanced", "percent": 1},
    }}
    assert client.post("convert", json=request).status_code == 202
    assert wait(client)["progress"]["train"] == 10

    from webui.dataset_sampling import SamplingPlan
    started, release = threading.Event(), threading.Event()
    observe = SamplingPlan.observe

    def slow_observe(self, *args):
        started.set()
        release.wait(5)
        return observe(self, *args)

    monkeypatch.setattr(SamplingPlan, "observe", slow_observe)
    job = client.post("convert", json={**request, "output_name": "cancel"}).json()
    assert started.wait(3)
    assert client.get("jobs").json()[0]["progress"]["phase"] == "counting"
    assert client.post(f"jobs/{job['id']}/cancel").status_code == 200
    release.set()
    assert wait(client)["status"] == "cancelled"
    assert not (root / "cancel").exists() and not list(root.glob(".dataset-*"))


def test_confined_paths_and_validation(workspace):
    root, client, _ = workspace
    write(root.parent / "outside.jsonl", {"text": "outside"})
    (root / "trap.jsonl").symlink_to(root.parent / "outside.jsonl")
    (root / "escape").symlink_to(root.parent)
    assert client.get("files").json()["files"] == []
    for name in ["../outside.jsonl", "trap.jsonl", "escape/outside.jsonl", "/absolute.jsonl",
                 "a/../x.csv", ".hidden.jsonl", "x.py", "file\\name.csv"]:
        assert client.post("preview", json={"files": [name]}).status_code in (400, 422)
    for name in ["..", ".", "../out", "/tmp/test", "a/b"]:
        assert client.post("convert", json={
            "files": ["a.csv"], "mapping": {"mode": "text", "inputs": ["text"]}, "output_name": name,
        }).status_code == 422


def test_cancel_and_concurrent_requests(workspace, monkeypatch):
    root, client, _ = workspace
    started, release = threading.Event(), threading.Event()

    def slow_download(request, stage, token, progress):
        (stage / "part.csv").write_text("partial")
        started.set()
        release.wait(5)
        progress(bytes=7)

    monkeypatch.setattr(datasets, "download", slow_download)
    data = {"repo_id": "org/data", "files": ["part.csv"], "output_name": "download"}
    job = client.post("download", json=data).json()
    assert started.wait(3)
    assert client.get("files").json()["files"] == []
    assert client.post("download", json=data).status_code == 409
    assert client.post(f"jobs/{job['id']}/cancel").status_code == 200
    release.set()
    assert wait(client)["status"] == "cancelled"
    assert not (root / "download").exists()


def test_hub_only_downloads_selected_files_from_pinned_revision(workspace, monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    root, client, manager = workspace
    content = b'{"x":1}\n'
    seen = []

    def info(self, repo_id, **kwargs):
        assert self.token == SECRET
        return SimpleNamespace(sha=SHA, siblings=[
            SimpleNamespace(rfilename=name, size=len(content))
            for name in ["data/a.jsonl", "b.csv", "../bad.csv", "run.py"]
        ])

    def handler(req):
        seen.append(req.url.path)
        assert req.headers["authorization"] == "Bearer " + SECRET
        return httpx.Response(200, content=content)

    original = httpx.Client
    monkeypatch.setattr(hub.HfApi, "dataset_info", info)
    monkeypatch.setattr(httpx, "Client", lambda **kw: original(transport=httpx.MockTransport(handler), **kw))
    data = {"repo_id": "org/data"}
    result = client.post("hub", json=data).json()
    assert [f["path"] for f in result["files"]] == ["data/a.jsonl", "b.csv"]
    data.update(revision=result["revision"], files=["data/a.jsonl"], output_name="copy")
    assert client.post("download", json=data).status_code == 202
    job = wait(client)
    assert job["status"] == "completed"
    assert seen == [f"/datasets/org/data/resolve/{SHA}/data/a.jsonl"]
    assert (root / "copy/data/a.jsonl").read_bytes() == content
    assert SECRET not in json.dumps(job) and SECRET not in next(manager.history.glob("*.json")).read_text()


def test_restart_only_discards_interrupted_job_staging(workspace):
    root, _, manager = workspace
    job = {"id": "123456abcdef", "status": "running", "created_at": "2026-01-01"}
    manager._save(job)
    stage = root / ".dataset-123456abcdef"
    stage.mkdir()
    write(stage / "part.jsonl", {"text": "partial"})
    write(root / "source.jsonl", {"text": "untouched"})
    resumed = DatasetManager(root, manager.history, lambda: None)
    assert resumed.list()[0]["status"] == "failed"
    assert not stage.exists()
    assert (root / "source.jsonl").is_file()
