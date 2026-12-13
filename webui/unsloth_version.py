# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unsloth / unsloth_zoo 的 A/B slot 版本管理。

torch、transformers、trl 等訓練生態系一律以 Docker image 為準；只有 unsloth 與
unsloth_zoo 這一對純 Python 套件可以不重建 image 就換版本：把兩者的上游原始碼
建進 A/B 其中一個 slot，訓練任務（獨立 python 程序）以 PYTHONPATH 指向 slot 的
site/ 目錄，蓋過 image 內建的版本。

- 初始狀態是 "image"：不啟用任何 slot，直接用 image 內建的 Unsloth。讀狀態不需要
  git，也不連網。
- 更新一律建進非啟用中的 slot：先在暫存目錄 clone、套受管 patch、編譯並實際
  import，全部通過才改名成正式 slot 並寫入狀態檔；任何一步失敗，啟用中的版本與
  狀態檔都不變。
- 兩個套件永遠一起抓、一起建、一起驗證、一起切換：unsloth import 時會檢查
  unsloth_zoo 的版本，只換其中一個很容易不相容。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import tomllib
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from fnmatch import fnmatchcase
from pathlib import Path


@dataclass(frozen=True)
class Component:
    """slot 內的一個套件；name 同時是 import 名稱與 repo 根目錄下的 package 目錄名。"""

    name: str
    url: str
    branch: str
    # 相對 repo 根目錄、內含 __version__ = "..." 的檔案；上游搬過位置，依序找第一個讀得到的。
    version_files: tuple[str, ...]


DEFAULT_COMPONENTS: tuple[Component, ...] = (
    Component(
        "unsloth", "https://github.com/unslothai/unsloth.git", "main",
        # 2026.12 起在 _version.py，之前寫在 models/_utils.py
        ("unsloth/_version.py", "unsloth/models/_utils.py"),
    ),
    Component(
        "unsloth_zoo", "https://github.com/unslothai/unsloth-zoo.git", "main",
        ("unsloth_zoo/__init__.py",),
    ),
)

SLOTS = ("A", "B")
TARGETS = ("image", *SLOTS)
STATE_SCHEMA = 3
REMOTE = "origin"
# 真正的 import 會初始化 torch / CUDA 並 patch transformers、trl，慢機器上要好幾分鐘。
SMOKE_TEST_TIMEOUT = 300

VERSION_PATTERN = re.compile(r"""^__version__\s*=\s*["']([^"'\s]+)["']""", re.MULTILINE)
# 版本字串會成為 dist-info 目錄名，只接受 PEP 440 會用到的字元。
SAFE_VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9.+!_-]{0,63}")
MISSING_MODULE = re.compile(r"ModuleNotFoundError: No module named '([^']+)'")
SMOKE_MARKER = "@@lora-forge-unsloth-slot@@"
# 由子程序自己攔下最後那個例外再回報：只有它才是讓 import 失敗的原因（鏈上較早的
# ModuleNotFoundError 可能是已處理的選用 import），而且不會被結束時 torch 等
# 套件印到 stderr 的雜訊蓋掉。照 self.components 的順序 import：unsloth 必須比
# transformers 先載入，並由它自己 import unsloth_zoo。
SMOKE_TEST = """\
import importlib, json, pathlib, sys, traceback
marker, names = sys.argv[1], sys.argv[2:]
try:
    paths = {}
    for name in names:
        module = importlib.import_module(name)
        location = getattr(module, "__file__", None)
        paths[name] = str(pathlib.Path(location).resolve()) if location else None
    report = {"paths": paths}
except BaseException as exc:
    traceback.print_exc()
    report = {"error": f"{type(exc).__name__}: {exc}"}
sys.stdout.write("\\n" + marker + json.dumps(report) + "\\n")
sys.stdout.flush()
sys.exit(1 if "error" in report else 0)
"""
IMAGE_HINT = "可能是 image 太舊、與這個版本不相容；必要時請更新 Dockerfile 的映像檔 digest 並重建 image。"


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _tail(text: str, lines: int = 20, limit: int = 4000) -> str:
    kept = [line for line in text.strip().splitlines() if line.strip()][-lines:]
    return "\n".join(kept)[-limit:]


class UnslothVersionManager:
    """Build, validate and switch A/B slots holding the unsloth + unsloth_zoo pair."""

    def __init__(
        self,
        data_dir: Path,
        patch_dir: Path | None = None,
        components: tuple[Component, ...] = DEFAULT_COMPONENTS,
    ) -> None:
        self.data_dir = data_dir.resolve()
        self.state_file = self.data_dir / "unsloth_version.json"
        self.sources_dir = self.data_dir / "unsloth_sources"
        self.slots_dir = self.data_dir / "unsloth_slots"
        self.patch_dir = patch_dir.resolve() if patch_dir else None
        self.components = tuple(components)
        names = [component.name for component in self.components]
        # name 會直接拿來當目錄名與 import 名稱。
        if not names or len(set(names)) != len(names) or not all(n.isidentifier() for n in names):
            raise ValueError("components 必須是名稱不重複的 Python 套件")
        # 一次只做一個會改動 slot 或狀態檔的操作。讀取（status、runtime_info）不拿
        # 這把鎖：更新要跑好幾分鐘，期間頁面與新任務都還要能讀到目前啟用的版本；
        # 狀態檔是原子替換，建置也只動非啟用中的 slot。
        self.lock = threading.Lock()

    @contextmanager
    def _exclusive(self):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("另一個 Unsloth 版本操作進行中，請稍後再試")
        try:
            yield
        finally:
            self.lock.release()

    # ---- 子程序 ---------------------------------------------------------

    def _execute(
        self,
        command: list[str],
        *,
        label: str,
        timeout: int,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        try:
            process = subprocess.Popen(
                command,
                cwd=cwd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf-8",
                errors="replace",
                start_new_session=True,
            )
        except OSError as exc:
            raise RuntimeError(f"無法執行 {label}：{exc}") from exc
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            # import 測試可能留下 torch 的 worker 子程序；整個 process group 一起砍，
            # 否則它們握著 pipe，communicate 會一直等下去，鎖也放不掉。
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.communicate()
            raise RuntimeError(f"{label} 逾時（超過 {timeout} 秒）") from None
        return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)

    def _run(
        self,
        command: list[str],
        *,
        label: str,
        timeout: int = 60,
        env: dict[str, str] | None = None,
    ) -> str:
        result = self._execute(command, label=label, timeout=timeout, env=env)
        if result.returncode != 0:
            message = (result.stderr or result.stdout).strip()
            raise RuntimeError(message or f"{label} 結束碼：{result.returncode}")
        return result.stdout.strip()

    def _git(self, *arguments: str, repo: Path | None = None, timeout: int = 60) -> str:
        # 容器以 root 執行，webui-data 卻可能是宿主機使用者建立的，git 會拒絕操作
        # 「別人的」repo，因此標記 safe.directory（本機 upload-pack 另見
        # _upload_pack）。相對地以 GIT_CEILING_DIRECTORIES 禁止往上層找 repo：
        # cache 的 .git 壞掉時不能誤操作到外層的專案 repo。
        env = {
            key: value for key, value in os.environ.items()
            if key not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE")
        }
        env["GIT_TERMINAL_PROMPT"] = "0"
        command = ["git"]
        if repo is not None:
            command += ["-C", str(repo)]
            env["GIT_CEILING_DIRECTORIES"] = str(repo.parent)
        command += ["-c", "safe.directory=*", *arguments]
        return self._run(command, label=f"git {arguments[0]}", timeout=timeout, env=env)

    @staticmethod
    def _upload_pack(location: str) -> list[str]:
        # 從本機路徑 clone / fetch 時，git 在來源 repo 另起 upload-pack，並把命令列
        # 設定（GIT_CONFIG_PARAMETERS）從它的環境移除，上面的 safe.directory 傳不
        # 過去：clone --shared 讀別人擁有的 cache 就會被拒。只對本機路徑另外指定，
        # https / ssh 用不到，ssh 伺服器也不接受自訂的 upload-pack 指令。
        head = location.split("/", 1)[0]
        if location.startswith("file://") or ("://" not in location and ":" not in head):
            return ["--upload-pack", "git -c 'safe.directory=*' upload-pack"]
        return []

    # ---- 上游原始碼 cache -----------------------------------------------

    def _source_path(self, component: Component) -> Path:
        return self.sources_dir / component.name

    def _ensure_source_repo(self, component: Component) -> Path:
        cache = self._source_path(component)
        if (cache / ".git").exists():
            return cache
        if cache.exists() and (not cache.is_dir() or any(cache.iterdir())):
            raise RuntimeError(f"{component.name} 的 Git cache 不是空目錄且缺少 .git：{cache}")
        self.sources_dir.mkdir(parents=True, exist_ok=True)
        for stale in self.sources_dir.glob(f".{component.name}.*.cloning"):
            shutil.rmtree(stale, ignore_errors=True)
        temporary = self.sources_dir / f".{component.name}.{uuid.uuid4().hex}.cloning"
        try:
            # cache 只當 object 來源（slot 從它 clone --shared），不需要工作目錄。
            self._git(
                "clone", "--quiet", "--no-checkout", "--single-branch",
                "--branch", component.branch,
                "--no-tags", *self._upload_pack(component.url), "--", component.url,
                str(temporary),
                timeout=600,
            )
            temporary.replace(cache)
        except Exception as exc:
            shutil.rmtree(temporary, ignore_errors=True)
            raise RuntimeError(f"無法下載 {component.name} 原始碼：{exc}") from exc
        return cache

    def _fetch(self, component: Component) -> str:
        cache = self._ensure_source_repo(component)
        try:
            self._git(
                "fetch", "--quiet", "--no-tags", *self._upload_pack(component.url),
                REMOTE, component.branch,
                repo=cache, timeout=600,
            )
            return self._git("rev-parse", "FETCH_HEAD^{commit}", repo=cache)
        except RuntimeError as exc:
            raise RuntimeError(
                f"無法取得 {component.name} 最新版本（{component.branch}）：{exc}"
            ) from exc

    def _remote_head(self, component: Component) -> str:
        # 直接問上游，不經過 cache：只是檢查更新，不該為此先 clone 整個 repo。
        try:
            output = self._git(
                "ls-remote", *self._upload_pack(component.url),
                "--", component.url, f"refs/heads/{component.branch}", timeout=60,
            )
        except RuntimeError as exc:
            raise RuntimeError(f"無法檢查 {component.name} 遠端版本：{exc}") from exc
        if not output:
            raise RuntimeError(f"{component.name} 遠端找不到 branch：{component.branch}")
        return output.split()[0]

    # ---- 狀態檔 ---------------------------------------------------------

    @staticmethod
    def _initial_state() -> dict:
        return {
            "schema": STATE_SCHEMA,
            "active_slot": "image",
            "previous_slot": None,
            "slots": {},
            "switched_at": None,
        }

    def _load_state(self) -> dict:
        # 舊版（schema 1，git checkout 模式）的狀態檔也在同一路徑，一律視為初始狀態。
        try:
            value = json.loads(self.state_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            value = None
        if not isinstance(value, dict) or value.get("schema") != STATE_SCHEMA:
            return self._initial_state()
        slots = value.get("slots")
        active = value.get("active_slot")
        previous = value.get("previous_slot")
        switched_at = value.get("switched_at")
        return {
            "schema": STATE_SCHEMA,
            "active_slot": active if active in TARGETS else "image",
            "previous_slot": previous if previous in TARGETS else None,
            "slots": {
                name: meta for name, meta in slots.items()
                if name in SLOTS and isinstance(meta, dict)
            } if isinstance(slots, dict) else {},
            "switched_at": switched_at if isinstance(switched_at, str) else None,
        }

    def _save_state(self, value: dict) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.state_file.with_name(f".{self.state_file.name}.{uuid.uuid4().hex}.tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.state_file)

    # ---- slot -----------------------------------------------------------

    def _slot_path(self, name: str) -> Path:
        if name not in SLOTS:
            raise RuntimeError(f"無效的 Unsloth slot：{name}")
        return self.slots_dir / name

    def _slot_view(self, state: dict, name: str | None) -> dict | None:
        """slot 的 metadata；尚未建置或目錄已遺失時為 None。"""
        if name not in SLOTS:
            return None
        meta = state["slots"].get(name)
        path = self._slot_path(name)
        if not meta or not path.is_dir():
            return None
        # 路徑以目前的 data_dir 為準：宿主機與容器內的掛載路徑不同。
        return {**meta, "slot": name, "path": str(path), "pythonpath": str(path / "site")}

    def _target_available(self, state: dict, target: str | None) -> bool:
        return target == "image" or self._slot_view(state, target) is not None

    @staticmethod
    def _label(target: str) -> str:
        return "image 內建版本" if target == "image" else f"slot {target}"

    def _describe(self, meta: dict) -> str:
        parts = []
        for component in self.components:
            info = meta.get("components", {}).get(component.name, {})
            version = info.get("version") or info.get("short_commit") or "?"
            parts.append(f"{component.name} {version}")
        return "、".join(parts)

    def _is_current(self, meta: dict | None, commits: dict[str, str], signature: str) -> bool:
        if meta is None or meta.get("patches_signature") != signature:
            return False
        built = meta.get("components", {})
        return all(
            built.get(component.name, {}).get("commit") == commits.get(component.name)
            for component in self.components
        )

    # ---- patch ----------------------------------------------------------

    def _patches(self, component: Component) -> list[Path]:
        if self.patch_dir is None:
            return []
        directory = self.patch_dir / component.name
        if not directory.is_dir():
            return []
        return sorted(path for path in directory.glob("*.patch") if path.is_file())

    def _patches_signature(self) -> str:
        digest = hashlib.sha256()

        def feed(data: bytes) -> None:
            digest.update(len(data).to_bytes(8, "big"))
            digest.update(data)

        # 含套件名稱：同名 patch 從 unsloth/ 移到 unsloth_zoo/ 也必須重建。
        for component in self.components:
            patches = self._patches(component)
            feed(component.name.encode())
            feed(str(len(patches)).encode())
            for patch in patches:
                feed(patch.name.encode())
                feed(patch.read_bytes())
        return digest.hexdigest()

    def _apply_patches(
        self, component: Component, checkout: Path, revision: str
    ) -> list[dict[str, str]]:
        # 寫明套件、branch 與目標 commit：toast 常是唯一看得到失敗的地方，
        # 兩個套件的 patch 也可能同名。
        target = f"{component.name} {component.branch} @ {revision[:9]}"
        results = []
        for patch in self._patches(component):
            try:
                self._git("apply", "--check", str(patch), repo=checkout)
            except RuntimeError as apply_error:
                try:
                    self._git("apply", "--reverse", "--check", str(patch), repo=checkout)
                except RuntimeError:
                    raise RuntimeError(
                        f"Patch 無法套用（{target}）：{patch.name}：{apply_error}"
                    ) from apply_error
                results.append({"name": patch.name, "status": "included_upstream"})
                continue
            self._git("apply", str(patch), repo=checkout)
            results.append({"name": patch.name, "status": "applied"})
        return results

    # ---- 建置與驗證 -----------------------------------------------------

    def _commit_info(self, repo: Path, revision: str) -> dict:
        values = self._git(
            "show", "-s", "--format=%H%x00%s%x00%cI", revision, repo=repo
        ).split("\0")
        if len(values) != 3:
            raise RuntimeError(f"無法讀取 commit 資訊：{revision}")
        return {
            "commit": values[0],
            "short_commit": values[0][:9],
            "subject": values[1],
            "committed_at": values[2],
        }

    @staticmethod
    def _read_version(checkout: Path, component: Component) -> str | None:
        for version_file in component.version_files:
            try:
                text = (checkout / version_file).read_text(encoding="utf-8")
            except (OSError, ValueError):
                continue
            match = VERSION_PATTERN.search(text)
            if match and SAFE_VERSION.fullmatch(match.group(1)):
                return match.group(1)
        return None

    @staticmethod
    def _packages(checkout: Path, component: Component) -> list[str]:
        """這個 repo 用 pip 安裝時會放進 site-packages 的頂層 package。

        一個 repo 不只出貨與它同名的 package（unsloth-zoo 還有 unsloth_zoo_downloads，
        少了它 unsloth_zoo 就 import 不起來），而且清單會隨版本變，所以照上游
        pyproject.toml 的 [tool.setuptools.packages.find] 來，不寫死、也不用前綴去猜
        （上游註明過 unsloth_zoo* 會誤收旁邊不出貨的目錄）。讀不到就只放同名的那個。
        """
        include: list[str] = []
        exclude: list[str] = []
        try:
            data = tomllib.loads((checkout / "pyproject.toml").read_text(encoding="utf-8"))
            find = data["tool"]["setuptools"]["packages"]["find"]
            include = [item for item in find.get("include", []) if isinstance(item, str)]
            exclude = [item for item in find.get("exclude", []) if isinstance(item, str)]
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
        packages = [component.name]
        for entry in sorted(checkout.iterdir(), key=lambda path: path.name):
            name = entry.name
            if name in packages or not name.isidentifier():
                continue
            if not (entry / "__init__.py").is_file():
                continue
            # 只看頂層：帶點的樣式（unsloth_zoo.*）描述的是子 package。
            if any(fnmatchcase(name, pattern) for pattern in exclude if "." not in pattern):
                continue
            if any(fnmatchcase(name, pattern) for pattern in include if "." not in pattern):
                packages.append(name)
        return packages

    def _populate_site(self, slot_dir: Path, components: dict[str, dict]) -> None:
        # site/ 只放上游會安裝的 package：repo 根目錄還有 tests/、scripts/、cli.py 等，
        # 不能讓它們出現在訓練程序的 import 路徑上。symlink 用相對路徑，暫存目錄
        # 改名成正式 slot、或宿主機與容器掛載路徑不同時都還有效。
        site = slot_dir / "site"
        site.mkdir()
        for component in self.components:
            name = component.name
            for package in components[name]["packages"]:
                if (site / package).is_symlink() or (site / package).exists():
                    raise RuntimeError(f"{name} 與另一個套件都出貨 {package}/，無法放進同一個 slot")
                (site / package).symlink_to(
                    Path("..", "src", name, package), target_is_directory=True
                )
            version = components[name]["version"]
            if not version:
                continue
            # Unsloth import 時以 importlib.metadata 檢查 unsloth_zoo 的版本；沒有這份
            # dist-info 就會讀到 image 內建版本的 metadata。
            dist_info = site / f"{name}-{version.replace('-', '_')}.dist-info"
            dist_info.mkdir()
            (dist_info / "METADATA").write_text(
                f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n", encoding="utf-8"
            )
            (dist_info / "top_level.txt").write_text(f"{name}\n", encoding="utf-8")

    def _validate_slot(self, slot_dir: Path, components: dict[str, dict]) -> None:
        names = [component.name for component in self.components]
        for name in names:
            for package in components[name]["packages"]:
                try:
                    self._run(
                        [sys.executable, "-m", "compileall", "-q",
                         str(slot_dir / "src" / name / package)],
                        label=f"{package} 編譯檢查", timeout=300,
                    )
                except RuntimeError as exc:
                    raise RuntimeError(f"{package} 編譯檢查失敗：{exc}") from exc

        env = os.environ.copy()
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = str(slot_dir / "site") + (os.pathsep + existing if existing else "")
        # 在空的暫存目錄執行：cwd 會排在 sys.path 最前面，而 Unsloth import 時會在
        # cwd 寫 unsloth_compiled_cache，不能留在 slot 裡。
        scratch = slot_dir / ".smoke"
        scratch.mkdir()
        try:
            result = self._execute(
                [sys.executable, "-c", SMOKE_TEST, SMOKE_MARKER, *names],
                label="import 測試", timeout=SMOKE_TEST_TIMEOUT, cwd=scratch, env=env,
            )
        except RuntimeError as exc:
            raise RuntimeError(
                f"新版 Unsloth 在目前的 image 上 import 失敗：{exc}\n{IMAGE_HINT}"
            ) from exc
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

        report = None
        for line in reversed(result.stdout.splitlines()):
            if line.startswith(SMOKE_MARKER):
                try:
                    report = json.loads(line[len(SMOKE_MARKER):])
                except ValueError:
                    pass
                break
        error = None
        if not isinstance(report, dict):
            # 沒回報就結束（例如 segfault）：退回讀 stderr 最後一行。
            lines = [line for line in result.stderr.splitlines() if line.strip()]
            error = lines[-1].strip() if lines else f"結束碼 {result.returncode}"
        elif "error" in report:
            error = str(report["error"])
        elif result.returncode != 0:
            error = f"結束碼 {result.returncode}"
        if error is not None:
            tail = _tail(result.stderr or result.stdout)
            # slot 只提供這兩個 repo 出貨的 package，其餘第三方套件都來自 image；缺的若
            # 不是它們自己的模組，就代表新版需要 image 沒有的相依套件。
            missing = MISSING_MODULE.match(error)
            provided = {package for name in names for package in components[name]["packages"]}
            top_level = missing.group(1).split(".")[0] if missing else None
            owner = next(
                (name for name in names if top_level and (slot_dir / "src" / name / top_level).is_dir()),
                None,
            )
            if top_level and top_level not in provided and owner:
                # 模組就在上游 repo 裡，只是沒被放上 import 路徑：是 slot 的問題，換 image 沒用。
                raise RuntimeError(
                    f"{owner} 的 repo 裡有 {top_level}/，但它的 pyproject.toml 打包清單沒有列出，"
                    f"slot 沒有把它放上 import 路徑。這不是 image 的問題。\n{tail}"
                )
            if top_level and top_level not in provided:
                raise RuntimeError(
                    f"新版 Unsloth 需要目前 image 沒有的套件 {missing.group(1)}；"
                    "請更新 Dockerfile 的映像檔 digest 並重建 image 後再更新。\n"
                    f"{tail}"
                )
            raise RuntimeError(
                f"新版 Unsloth 在目前的 image 上 import 失敗：{error}\n{IMAGE_HINT}\n{tail}"
            )

        paths = report.get("paths") if isinstance(report.get("paths"), dict) else {}
        root = slot_dir.resolve()
        for name in names:
            location = paths.get(name)
            if not location or not Path(location).is_relative_to(root):
                raise RuntimeError(
                    f"import 測試載入的 {name} 不是待啟用 slot 內的版本：{location or '（沒有 __file__）'}"
                )

    def _build_slot(self, name: str, targets: dict[str, str], signature: str) -> dict:
        destination = self._slot_path(name)
        self.slots_dir.mkdir(parents=True, exist_ok=True)
        for stale in self.slots_dir.glob(f".{name}.*.building"):
            shutil.rmtree(stale, ignore_errors=True)
        temporary = self.slots_dir / f".{name}.{uuid.uuid4().hex}.building"
        try:
            components: dict[str, dict] = {}
            for component in self.components:
                revision = targets[component.name]
                checkout = temporary / "src" / component.name
                checkout.parent.mkdir(parents=True, exist_ok=True)
                # 從 cache 的 object 取出 commit，cache 工作目錄裡未提交的修改不會混進來。
                source = str(self._source_path(component))
                self._git(
                    "clone", "--quiet", "--no-checkout", "--shared",
                    *self._upload_pack(source), source, str(checkout),
                    timeout=180,
                )
                self._git("checkout", "--quiet", "--detach", revision, repo=checkout)
                patches = self._apply_patches(component, checkout, revision)
                if not (checkout / component.name).is_dir():
                    raise RuntimeError(
                        f"{component.name} 的原始碼缺少 {component.name}/ package 目錄"
                    )
                components[component.name] = {
                    **self._commit_info(checkout, revision),
                    "version": self._read_version(checkout, component),
                    "packages": self._packages(checkout, component),
                    "patches": patches,
                }
            self._populate_site(temporary, components)
            self._validate_slot(temporary, components)
            metadata = {
                "slot": name,
                "built_at": utc_now(),
                "path": str(destination),
                "pythonpath": str(destination / "site"),
                "components": components,
                "patches_signature": signature,
            }
            shutil.rmtree(destination, ignore_errors=True)
            temporary.replace(destination)
            return metadata
        except Exception:
            shutil.rmtree(temporary, ignore_errors=True)
            raise

    # ---- 對外操作 -------------------------------------------------------

    def status(self, *, check_remote: bool = False) -> dict:
        state = self._load_state()
        active = state["active_slot"]
        previous = state["previous_slot"]
        slots = {name: self._slot_view(state, name) for name in SLOTS}
        active_meta = slots.get(active)
        signature = self._patches_signature()
        result = {
            "available": True,
            "active_slot": active,
            "previous_slot": previous,
            "rollback_available": (
                previous is not None and self._target_available(state, previous)
            ),
            "slots": slots,
            "components": [
                {"name": c.name, "url": c.url, "branch": c.branch} for c in self.components
            ],
            "patches": {
                c.name: [patch.name for patch in self._patches(c)] for c in self.components
            },
            # 受管 patch 換過但 slot 還是舊的：即使上游沒新 commit，更新也會重建。
            "patch_update_available": (
                active_meta is not None and active_meta.get("patches_signature") != signature
            ),
            "updated_at": state["switched_at"],
            # 下一次更新會建進（並覆蓋）哪個 slot。
            "update_target": self._update_target(active),
            "busy": self.lock.locked(),
        }
        if shutil.which("git") is None:
            result["available"] = False
            result["error"] = "找不到 git 執行檔，無法更新 Unsloth 版本"
            return result
        if check_remote:
            commits = {c.name: self._remote_head(c) for c in self.components}
            result["latest"] = {
                name: {"commit": commit, "short_commit": commit[:9]}
                for name, commit in commits.items()
            }
            result["update_available"] = not self._is_current(active_meta, commits, signature)
        return result

    @staticmethod
    def _update_target(active: str) -> str:
        return "B" if active == "A" else "A"

    def _result(self, **extra) -> dict:
        # 操作本身握著鎖，回傳時它已經做完了。
        return {**self.status(), "busy": False, **extra}

    def update(self) -> dict:
        with self._exclusive():
            state = self._load_state()
            active = state["active_slot"]
            targets = {component.name: self._fetch(component) for component in self.components}
            signature = self._patches_signature()
            latest = {
                name: {"commit": commit, "short_commit": commit[:9]}
                for name, commit in targets.items()
            }
            if self._is_current(self._slot_view(state, active), targets, signature):
                return self._result(
                    latest=latest, update_available=False,
                    changed=False, message="目前已是最新版本",
                )
            candidate = self._update_target(active)
            try:
                metadata = self._build_slot(candidate, targets, signature)
            except Exception as exc:
                kept = f"active slot {active} 保持不變" if active in SLOTS else "仍使用 image 內建版本"
                raise RuntimeError(f"更新未啟用；{kept}：{exc}") from exc
            self._save_state(
                {
                    "schema": STATE_SCHEMA,
                    "active_slot": candidate,
                    "previous_slot": active,
                    "slots": {**state["slots"], candidate: metadata},
                    "switched_at": utc_now(),
                }
            )
            return self._result(
                latest=latest, update_available=False, changed=True,
                message=(
                    f"Unsloth 已切換至 slot {candidate}（{self._describe(metadata)}），"
                    "下一個訓練任務生效"
                ),
            )

    def activate(self, target: str, *, message: str | None = None) -> dict:
        with self._exclusive():
            if target not in TARGETS:
                raise RuntimeError(f"無效的 Unsloth 版本：{target}（可用：image、A、B）")
            state = self._load_state()
            if not self._target_available(state, target):
                raise RuntimeError(f"Unsloth slot {target} 尚未建置或已遺失")
            active = state["active_slot"]
            if target == active:
                return self._result(
                    changed=False, message=f"目前已在使用 {self._label(target)}"
                )
            self._save_state(
                {
                    **state,
                    "active_slot": target,
                    "previous_slot": active,
                    "switched_at": utc_now(),
                }
            )
            return self._result(
                changed=True,
                message=message or f"已切換至 {self._label(target)}，下一個訓練任務生效",
            )

    def rollback(self) -> dict:
        state = self._load_state()
        previous = state["previous_slot"]
        if previous is None:
            raise RuntimeError("沒有可退回的上一個版本")
        if not self._target_available(state, previous):
            raise RuntimeError(f"上一個版本（slot {previous}）已遺失，無法退回")
        return self.activate(
            previous, message=f"已退回 {self._label(previous)}，下一個訓練任務生效"
        )

    def runtime_info(self) -> dict:
        """訓練任務啟動時用：要蓋上去的 PYTHONPATH。不連網、不跑 git。"""
        state = self._load_state()
        active = state["active_slot"]
        if active == "image":
            return {"slot": "image", "pythonpath": None, "components": {}}
        meta = self._slot_view(state, active)
        if meta is None or not (self._slot_path(active) / "site").is_dir():
            # 不默默退回 image：那會讓使用者以為自己在用更新後的版本。
            raise RuntimeError(
                f"目前啟用的 Unsloth slot {active} 已遺失；請切回 image 內建版本或重新更新"
            )
        return {
            "slot": active,
            "pythonpath": meta["pythonpath"],
            "components": {
                name: {
                    "commit": info.get("commit"),
                    "short_commit": info.get("short_commit"),
                    "version": info.get("version"),
                }
                for name, info in meta.get("components", {}).items()
            },
        }
