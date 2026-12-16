import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import webui.main as webui_main
from webui.main import JobManager, TrainingRequest, app, safe_slug
from webui.unsloth_version import UnslothVersionManager


client = TestClient(app)


@pytest.fixture(autouse=True)
def unsloth_versions(tmp_path, monkeypatch):
    """版本管理的狀態檔與 slot 放在 tmp_path，不碰真正的 webui-data。"""
    versions = UnslothVersionManager(tmp_path / "unsloth-data", tmp_path / "patches")
    monkeypatch.setattr(webui_main, "unsloth_version_manager", versions)
    return versions


def test_index_and_health_are_available():
    index = client.get("/")
    assert index.status_code == 200
    assert "LoRA Forge" in index.text

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"


def test_fable_request_gets_safe_defaults():
    request = TrainingRequest(
        dataset="Crownelius/Complete-FABLE.5-traces-2M",
        dataset_format="fable_trace",
    )
    assert request.source_filter == "greghavens/fable-5-coding-and-debugging-traces"
    assert request.assistant_only_loss is True


def test_text_dataset_disables_assistant_only_loss():
    request = TrainingRequest(dataset_format="text", assistant_only_loss=True)
    assert request.assistant_only_loss is False


def test_safe_slug_rejects_path_characters():
    assert safe_slug("../Qwen model / test") == "Qwen-model-test"
    assert "/" not in safe_slug("model/name")


def test_adapter_endpoint_returns_a_list():
    response = client.get("/api/adapters")
    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_static_assets_exist():
    root = Path(__file__).resolve().parents[1]
    assert (root / "webui" / "static" / "index.html").is_file()
    assert (root / "webui" / "static" / "styles.css").is_file()
    assert (root / "webui" / "static" / "app.js").is_file()


def test_job_manager_runs_subprocess_and_detects_adapter(tmp_path, monkeypatch):
    work_dir = tmp_path / "work"
    jobs_dir = tmp_path / "jobs"
    output_dir = tmp_path / "outputs"
    work_dir.mkdir()
    jobs_dir.mkdir()
    output_dir.mkdir()
    runner = work_dir / "fake_runner.py"
    runner.write_text(
        """\
import json
import sys
from pathlib import Path

config = json.loads(Path(sys.argv[1]).read_text())
adapter = Path(config["output_directory"]) / "adapter"
adapter.mkdir(parents=True)
(adapter / "adapter_config.json").write_text('{"r": 16}')
(adapter / "adapter_model.safetensors").write_bytes(b"test")
print("fake training complete", flush=True)
""",
        encoding="utf-8",
    )

    monkeypatch.setattr(webui_main, "WORK_DIR", work_dir)
    monkeypatch.setattr(webui_main, "JOBS_DIR", jobs_dir)
    monkeypatch.setattr(webui_main, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(webui_main, "RUNNER", runner)

    local_manager = JobManager()
    job = local_manager.create(TrainingRequest(output_name="test-run"))
    deadline = time.monotonic() + 5
    while local_manager.get(job.id).status in ("queued", "running") and time.monotonic() < deadline:
        time.sleep(0.02)

    completed = local_manager.get(job.id)
    assert completed.status == "completed"
    assert "fake training complete" in local_manager.log(job.id, 0)[0]
    assert (Path(completed.output_directory) / "adapter" / "adapter_config.json").is_file()


def run_fake_job(tmp_path, monkeypatch, runner_source: str):
    work_dir = tmp_path / "work"
    jobs_dir = tmp_path / "jobs"
    output_dir = tmp_path / "outputs"
    for directory in (work_dir, jobs_dir, output_dir):
        directory.mkdir()
    runner = work_dir / "fake_runner.py"
    runner.write_text(runner_source, encoding="utf-8")
    monkeypatch.setattr(webui_main, "WORK_DIR", work_dir)
    monkeypatch.setattr(webui_main, "JOBS_DIR", jobs_dir)
    monkeypatch.setattr(webui_main, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(webui_main, "RUNNER", runner)

    local_manager = JobManager()
    job = local_manager.create(TrainingRequest(output_name="test-run"))
    deadline = time.monotonic() + 5
    while local_manager.get(job.id).status in ("queued", "running") and time.monotonic() < deadline:
        time.sleep(0.02)
    return local_manager, local_manager.get(job.id)


PRINT_UNSLOTH_ENVIRONMENT = """\
import json
import os

print(json.dumps({key: os.environ.get(key) for key in ("PYTHONPATH", "UNSLOTH_COMPILE_LOCATION")}), flush=True)
"""


def test_unsloth_version_starts_on_the_image_build():
    status = client.get("/api/unsloth/version").json()
    assert status["active_slot"] == "image"
    assert status["slots"] == {"A": None, "B": None}
    assert status["rollback_available"] is False
    assert set(status["image_versions"]) == {"unsloth", "unsloth_zoo"}


def test_unsloth_version_actions_check_confirmation_and_target():
    activate = "/api/unsloth/version/activate"
    assert client.post(activate, json={"confirmation": "UPDATE", "slot": "A"}).status_code == 400
    assert client.post(activate, json={"confirmation": "ACTIVATE"}).status_code == 400
    assert client.post(activate, json={"confirmation": "ACTIVATE", "slot": "C"}).status_code == 422
    # 還沒建置過的 slot、沒有上一個版本，都是 409 而不是切過去
    assert client.post(activate, json={"confirmation": "ACTIVATE", "slot": "A"}).status_code == 409
    assert client.post("/api/unsloth/version/rollback", json={"confirmation": "ROLLBACK"}).status_code == 409
    assert client.post("/api/unsloth/version/update", json={"confirmation": "ROLLBACK"}).status_code == 400
    assert client.get("/api/unsloth/version").json()["active_slot"] == "image"


def test_unsloth_version_cannot_switch_while_training(monkeypatch):
    monkeypatch.setattr(webui_main.manager, "list", lambda: [SimpleNamespace(status="running")])
    response = client.post("/api/unsloth/version/activate", json={"confirmation": "ACTIVATE", "slot": "image"})
    assert response.status_code == 409
    assert "訓練任務執行中" in response.json()["detail"]


def test_job_on_the_image_build_keeps_the_environment(tmp_path, monkeypatch):
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.delenv("UNSLOTH_COMPILE_LOCATION", raising=False)
    local_manager, job = run_fake_job(tmp_path, monkeypatch, PRINT_UNSLOTH_ENVIRONMENT)
    assert json.loads(local_manager.log(job.id, 0)[0]) == {"PYTHONPATH": None, "UNSLOTH_COMPILE_LOCATION": None}
    assert job.unsloth_runtime == {"slot": "image", "components": {}}


def test_job_runs_with_the_active_slot(tmp_path, monkeypatch, unsloth_versions):
    components = {"unsloth": {"commit": "a" * 40, "short_commit": "aaaaaaa", "version": "2026.12.1"}}
    monkeypatch.setattr(
        unsloth_versions, "runtime_info",
        lambda: {"slot": "B", "pythonpath": "/slots/B/site", "components": components},
    )
    monkeypatch.setenv("PYTHONPATH", "/already/there")
    local_manager, job = run_fake_job(tmp_path, monkeypatch, PRINT_UNSLOTH_ENVIRONMENT)
    assert json.loads(local_manager.log(job.id, 0)[0]) == {
        "PYTHONPATH": "/slots/B/site" + os.pathsep + "/already/there",
        "UNSLOTH_COMPILE_LOCATION": os.path.join("unsloth_compiled_cache", "slot-B"),
    }
    assert job.unsloth_runtime == {"slot": "B", "components": components}
    # 儀表板顯示的是下一個任務會用的版本，不是映像檔內建的
    assert client.get("/api/system").json()["versions"]["unsloth"] == "2026.12.1"


def test_job_fails_instead_of_training_on_another_version(tmp_path, monkeypatch, unsloth_versions):
    def missing_slot():
        raise RuntimeError("Unsloth slot A 已遺失")

    monkeypatch.setattr(unsloth_versions, "runtime_info", missing_slot)
    local_manager, job = run_fake_job(tmp_path, monkeypatch, PRINT_UNSLOTH_ENVIRONMENT)
    assert job.status == "failed"
    assert "slot A 已遺失" in job.error
    assert local_manager.log(job.id, 0)[0] == ""


def test_log_chunks_rebuild_the_whole_file_without_broken_characters(tmp_path):
    path = tmp_path / "run.log"
    text = "x" + " 86%|████████▌ | 進度\n" * 20_000  # 開頭的 x 讓 256 KB 邊界落在字元中間
    path.write_text(text, encoding="utf-8")
    parts, offset = [], 0
    while True:
        content, offset = webui_main.read_log_chunk(path, offset)
        if not content:
            break
        parts.append(content)
    assert len(parts) > 2
    assert "".join(parts) == text
    assert offset == path.stat().st_size
