"""Dataset downloads and conversions run independently from GPU jobs."""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from webui.dataset_io import (
    Conversion, OutputRequest, PreviewRequest, convert, local_files, preview, source_path, supported,
)


class HubRequest(BaseModel):
    repo_id: str = Field(min_length=1, max_length=200, pattern=r"^[\w.-]+(/[\w.-]+)?$")
    revision: str = Field(default="main", min_length=1, max_length=150, pattern=r"^[\w./-]+$")


class Download(OutputRequest, HubRequest):
    pass


def hub_files(request: HubRequest, token: str | None) -> dict:
    from huggingface_hub import HfApi
    from huggingface_hub.utils import validate_repo_id

    try:
        validate_repo_id(request.repo_id)
        if ".." in request.revision or request.revision.startswith("/"):
            raise ValueError
        info = HfApi(token=token or False).dataset_info(
            request.repo_id, revision=request.revision, files_metadata=True, timeout=30,
        )
        if not info.sha or not re.fullmatch(r"[0-9a-f]{40}", info.sha):
            raise ValueError
    except Exception as exc:
        # Hub exceptions can include signed URLs. Don't return these to clients or job files.
        raise ValueError("無法讀取 Hugging Face 資料集，請確認 ID、版本與存取權限") from exc
    return {
        "revision": info.sha,
        "files": [{"path": f.rfilename, "size": f.size} for f in info.siblings or []
                  if supported(f.rfilename)],
    }


def download(request: Download, destination: Path, token: str | None, progress) -> None:
    from huggingface_hub import hf_hub_url

    info = hub_files(request, token)
    sizes = {item["path"]: item["size"] for item in info["files"]}
    if not all(name in sizes for name in request.files):
        raise ValueError("請重新取得 Hugging Face 檔案清單")
    total = sum(sizes[name] or 0 for name in request.files)
    done = 0
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    with httpx.Client(follow_redirects=True, timeout=60, headers=headers) as client:
        for name in request.files:
            progress(file=name, bytes=done, total=total)
            path = destination / name
            path.parent.mkdir(parents=True, exist_ok=True)
            url = hf_hub_url(request.repo_id, name, repo_type="dataset", revision=info["revision"])
            try:
                with client.stream("GET", url) as response, path.open("xb") as out:
                    response.raise_for_status()
                    for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                        out.write(chunk)
                        done += len(chunk)
                        progress(file=name, bytes=done, total=total)
            except httpx.HTTPError as exc:
                raise ValueError(f"下載失敗：{name}") from exc
            if sizes[name] is not None and path.stat().st_size != sizes[name]:
                raise ValueError(f"下載檔案大小不符：{name}")
    progress(bytes=done, total=total, revision=info["revision"])


class Cancelled(Exception):
    pass


class DatasetManager:
    def __init__(self, root: Path, history: Path, get_token):
        self.root = root.absolute()
        self.history = history
        self.get_token = get_token
        self.lock = threading.RLock()
        self.jobs = {}
        for path in history.glob("*.json"):
            try:
                job = json.loads(path.read_text(encoding="utf-8"))
                if job["id"] != path.stem or not re.fullmatch(r"[a-f0-9]{12}", path.stem):
                    continue
                if job["status"] in ("running", "cancelling"):
                    if not self.root.is_symlink():
                        shutil.rmtree(self.root / (".dataset-" + path.stem), ignore_errors=True)
                    job.update(status="failed", error="WebUI 服務重啟，請重新執行資料集任務")
                    self._save(job)
                self.jobs[job["id"]] = job
            except (OSError, KeyError, ValueError, TypeError):
                continue

    def _save(self, job):
        self.history.mkdir(exist_ok=True, parents=True)
        path = self.history / (job["id"] + ".json")
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)

    def token(self):
        return self.get_token() or os.environ.get("HF_TOKEN") or None

    def list(self):
        with self.lock:
            return sorted((job.copy() for job in self.jobs.values()), key=lambda j: j["created_at"], reverse=True)

    def start(self, request: Conversion | Download) -> dict:
        converting = isinstance(request, Conversion)
        if converting:
            for name in request.files:
                source_path(self.root, name)
        destination = self.root / request.output_name
        with self.lock:
            if self.root.is_symlink():
                raise ValueError("資料集目錄不可使用符號連結")
            if destination.exists() or destination.is_symlink():
                raise HTTPException(409, "輸出目錄已存在，請換一個名稱")
            if any(j["status"] in ("running", "cancelling") for j in self.jobs.values()):
                raise HTTPException(409, "已有資料集任務執行中")
            job = {
                "id": uuid.uuid4().hex[:12], "status": "running",
                "kind": "convert" if converting else "download",
                "created_at": datetime.now(UTC).isoformat(), "output_directory": str(destination),
                "name": request.output_name, "file_count": len(request.files),
                "source": request.files[0] if converting else request.repo_id,
                "format": request.mapping.dataset_format if converting else None,
                "progress": {}, "error": None,
            }
            if converting and request.mapping.sampling:
                job["sampling"] = request.mapping.sampling.model_dump()
            self._save(job)
            self.jobs[job["id"]] = job
            threading.Thread(target=self._run, args=(job, request, destination), daemon=True).start()
            return job.copy()

    def _run(self, job, request, destination):
        def progress(**values):
            with self.lock:
                if job["status"] == "cancelling":
                    raise Cancelled
                if "fields" in values:
                    values["fields"] = values["fields"].copy()
                job["progress"] = values

        stage = None
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            staging_path = self.root / (".dataset-" + job["id"])
            staging_path.mkdir(mode=0o700)
            stage = staging_path
            progress()
            if isinstance(request, Conversion):
                convert(self.root, request, stage, progress)
            else:
                download(request, stage, self.token(), progress)
            with self.lock:
                if job["status"] == "cancelling":
                    raise Cancelled
                if destination.exists() or destination.is_symlink():
                    raise ValueError("輸出目錄已存在，請換一個名稱")
                stage.chmod(0o755)
                stage.rename(destination)
                stage = None
                job["status"] = "completed"
                self._save(job)
        except Exception as exc:
            if stage is not None:
                shutil.rmtree(stage, ignore_errors=True)
            with self.lock:
                if isinstance(exc, Cancelled) or job["status"] == "cancelling":
                    job["status"] = "cancelled"
                elif job["status"] == "completed":
                    raise
                else:
                    job.update(status="failed", error=str(exc))
                self._save(job)

    def cancel(self, job_id):
        with self.lock:
            if job_id not in self.jobs:
                raise HTTPException(404, "找不到任務")
            job = self.jobs[job_id]
            if job["status"] != "running":
                raise HTTPException(409, "此任務目前無法取消")
            job["status"] = "cancelling"
            return job.copy()


def dataset_router(manager: DatasetManager) -> APIRouter:
    router = APIRouter(prefix="/api/datasets", tags=["datasets"])

    def checked(fn, *args):
        try:
            return fn(*args)
        except (ValueError, OSError, RuntimeError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.get("/files")
    def files():
        return {"root": str(manager.root), "files": checked(lambda: list(local_files(manager.root)))}

    @router.post("/hub")
    def hub(request: HubRequest):
        return checked(hub_files, request, manager.token())

    @router.post("/preview")
    def samples(request: PreviewRequest):
        return checked(preview, manager.root, request)

    @router.post("/convert", status_code=202)
    def export(request: Conversion):
        return checked(manager.start, request)

    @router.post("/download", status_code=202)
    def fetch(request: Download):
        return checked(manager.start, request)

    @router.get("/jobs")
    def jobs():
        return manager.list()

    @router.post("/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        return manager.cancel(job_id)

    return router
