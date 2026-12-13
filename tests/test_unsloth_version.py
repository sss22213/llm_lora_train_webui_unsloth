import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from webui import unsloth_version
from webui.unsloth_version import Component, UnslothVersionManager


def run_git(directory: Path, *arguments: str) -> str:
    result = subprocess.run(
        [
            "git", "-C", str(directory),
            "-c", "user.email=test@example.com",
            "-c", "user.name=test",
            "-c", "commit.gpgsign=false",
            *arguments,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def write_files(root: Path, files: dict[str, str]) -> None:
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)


def commit(repo: Path, files: dict[str, str], message: str) -> str:
    write_files(repo, files)
    run_git(repo, "add", "-A")
    run_git(repo, "commit", "-q", "-m", message)
    return run_git(repo, "rev-parse", "HEAD")


def utils_py(version: str) -> str:
    return f'__version__ = "{version}"\n'


def zoo_init(version: str, value: int = 1) -> str:
    return f'__version__ = "{version}"\nVALUE = {value}\n'


# 假 unsloth 會自己 import unsloth_zoo：slot 裡少了 zoo 或配錯就 import 不起來。
UNSLOTH_INIT = "import unsloth_zoo\nfrom unsloth.models._utils import __version__\n"


def make_patch(upstream: Path, scratch: Path, files: dict[str, str]) -> str:
    subprocess.run(["git", "clone", "-q", str(upstream), str(scratch)], check=True)
    write_files(scratch, files)
    return run_git(scratch, "diff") + "\n"


def run_python(pythonpath: str, code: str, cwd: Path) -> str:
    env = {**os.environ, "PYTHONPATH": pythonpath}
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, cwd=cwd,
        capture_output=True, text=True, check=True,
    )
    return result.stdout.strip()


@pytest.fixture()
def env(tmp_path):
    unsloth_repo = tmp_path / "upstream" / "unsloth"
    zoo_repo = tmp_path / "upstream" / "unsloth-zoo"
    for repo in (unsloth_repo, zoo_repo):
        repo.mkdir(parents=True)
        subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    commit(
        unsloth_repo,
        {
            "unsloth/__init__.py": UNSLOTH_INIT,
            "unsloth/models/__init__.py": "PATCHED = False\n",
            "unsloth/models/_utils.py": utils_py("2026.1.0"),
            # 真正的 repo 根目錄還有這些，不能出現在 PYTHONPATH 上。
            "tests/__init__.py": "",
            "cli.py": "# cli\n",
        },
        "unsloth one",
    )
    commit(zoo_repo, {"unsloth_zoo/__init__.py": zoo_init("2026.1.0")}, "zoo one")
    components = (
        Component("unsloth", str(unsloth_repo), "main", ("unsloth/_version.py", "unsloth/models/_utils.py")),
        Component("unsloth_zoo", str(zoo_repo), "main", ("unsloth_zoo/__init__.py",)),
    )
    data = tmp_path / "data"
    patches = tmp_path / "patches"
    return SimpleNamespace(
        tmp=tmp_path,
        unsloth=unsloth_repo,
        zoo=zoo_repo,
        data=data,
        patches=patches,
        state_file=data / "unsloth_version.json",
        slots_dir=data / "unsloth_slots",
        manager=UnslothVersionManager(data, patches, components),
    )


def write_patch(env, component: str, name: str, content: str) -> None:
    directory = env.patches / component
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(content)


def test_initial_status_is_image_without_git_or_network(env, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("讀狀態不應執行任何子程序")

    monkeypatch.setattr(unsloth_version.subprocess, "Popen", forbidden)
    status = env.manager.status()
    assert status["available"] is True
    assert status["active_slot"] == "image"
    assert status["previous_slot"] is None
    assert status["rollback_available"] is False
    assert status["slots"] == {"A": None, "B": None}
    assert status["patch_update_available"] is False
    assert status["updated_at"] is None
    assert [c["name"] for c in status["components"]] == ["unsloth", "unsloth_zoo"]
    assert status["components"][1]["branch"] == "main"
    assert status["patches"] == {"unsloth": [], "unsloth_zoo": []}
    assert "latest" not in status
    assert env.manager.runtime_info() == {"slot": "image", "pythonpath": None, "components": {}}
    assert not env.data.exists()

    # 舊版（schema 1）或損壞的狀態檔都視為初始狀態。
    env.data.mkdir()
    env.state_file.write_text(json.dumps({"schema": 1, "previous": None}))
    assert env.manager.status()["active_slot"] == "image"
    env.state_file.write_text("{not json")
    assert env.manager.status()["active_slot"] == "image"


def test_missing_git_marks_unavailable(env, monkeypatch):
    monkeypatch.setattr(unsloth_version.shutil, "which", lambda name: None)
    status = env.manager.status()
    assert status["available"] is False
    assert "git" in status["error"]
    assert status["active_slot"] == "image"


def test_check_remote_reports_update_from_image(env):
    status = env.manager.status(check_remote=True)
    assert status["active_slot"] == "image"
    assert status["latest"]["unsloth"]["commit"] == run_git(env.unsloth, "rev-parse", "HEAD")
    assert status["latest"]["unsloth_zoo"]["commit"] == run_git(env.zoo, "rev-parse", "HEAD")
    assert status["latest"]["unsloth_zoo"]["short_commit"] == status["latest"]["unsloth_zoo"]["commit"][:9]
    assert status["update_available"] is True


def test_update_from_image_builds_slot_a(env):
    result = env.manager.update()
    assert result["changed"] is True
    assert result["active_slot"] == "A"
    assert result["previous_slot"] == "image"
    assert result["rollback_available"] is True
    assert result["slots"]["B"] is None
    assert "slot A" in result["message"]

    slot = env.slots_dir / "A"
    site = slot / "site"
    meta = result["slots"]["A"]
    assert meta["path"] == str(slot)
    assert meta["pythonpath"] == str(site)
    unsloth_meta = meta["components"]["unsloth"]
    zoo_meta = meta["components"]["unsloth_zoo"]
    assert unsloth_meta["commit"] == run_git(env.unsloth, "rev-parse", "HEAD")
    assert unsloth_meta["subject"] == "unsloth one"
    assert unsloth_meta["version"] == "2026.1.0"
    assert unsloth_meta["patches"] == []
    assert zoo_meta["commit"] == run_git(env.zoo, "rev-parse", "HEAD")
    assert zoo_meta["version"] == "2026.1.0"

    # site/ 只有兩個 package 與它們的 dist-info；symlink 是相對路徑。
    assert sorted(os.listdir(site)) == [
        "unsloth", "unsloth-2026.1.0.dist-info", "unsloth_zoo", "unsloth_zoo-2026.1.0.dist-info",
    ]
    assert os.readlink(site / "unsloth") == os.path.join("..", "src", "unsloth", "unsloth")
    assert (site / "unsloth_zoo" / "__init__.py").read_text() == zoo_init("2026.1.0")

    output = run_python(
        str(site),
        "import importlib.metadata as m, unsloth, unsloth_zoo, pathlib\n"
        "print(m.version('unsloth'), m.version('unsloth_zoo'))\n"
        "print(pathlib.Path(unsloth.__file__).resolve())\n"
        "print(pathlib.Path(unsloth_zoo.__file__).resolve())\n",
        env.tmp,
    ).splitlines()
    assert output[0] == "2026.1.0 2026.1.0"
    assert Path(output[1]).is_relative_to(slot.resolve())
    assert Path(output[2]).is_relative_to(slot.resolve())

    state = json.loads(env.state_file.read_text())
    assert state["schema"] == 3
    assert state["active_slot"] == "A"
    assert state["previous_slot"] == "image"
    assert result["updated_at"] == state["switched_at"]
    assert sorted(path.name for path in env.slots_dir.iterdir()) == ["A"]
    assert env.manager.status(check_remote=True)["update_available"] is False


def test_noop_update_then_zoo_only_change_builds_b(env):
    env.manager.update()
    again = env.manager.update()
    assert again["changed"] is False
    assert again["message"] == "目前已是最新版本"
    assert again["active_slot"] == "A"
    assert again["slots"]["B"] is None

    new_zoo = commit(env.zoo, {"unsloth_zoo/__init__.py": zoo_init("2026.1.1")}, "zoo two")
    assert env.manager.status(check_remote=True)["update_available"] is True
    result = env.manager.update()
    assert result["changed"] is True
    assert result["active_slot"] == "B"
    assert result["previous_slot"] == "A"
    built_a = result["slots"]["A"]["components"]
    built_b = result["slots"]["B"]["components"]
    assert built_b["unsloth_zoo"]["commit"] == new_zoo
    assert built_b["unsloth_zoo"]["version"] == "2026.1.1"
    assert built_b["unsloth"]["commit"] == built_a["unsloth"]["commit"]
    assert built_a["unsloth_zoo"]["version"] == "2026.1.0"
    version = run_python(
        result["slots"]["B"]["pythonpath"],
        "import importlib.metadata as m; print(m.version('unsloth_zoo'))",
        env.tmp,
    )
    assert version == "2026.1.1"


def test_rollback_and_activate_between_slots(env):
    with pytest.raises(RuntimeError, match="沒有可退回的上一個版本"):
        env.manager.rollback()
    env.manager.update()
    commit(env.zoo, {"unsloth_zoo/__init__.py": zoo_init("2026.1.1")}, "zoo two")
    env.manager.update()

    rolled = env.manager.rollback()
    assert rolled["changed"] is True
    assert rolled["active_slot"] == "A"
    assert rolled["previous_slot"] == "B"
    assert rolled["rollback_available"] is True
    assert "已退回 slot A" in rolled["message"]
    assert env.manager.runtime_info()["components"]["unsloth_zoo"]["version"] == "2026.1.0"

    redone = env.manager.activate("B")
    assert redone["changed"] is True
    assert redone["active_slot"] == "B"
    assert redone["previous_slot"] == "A"
    assert env.manager.runtime_info()["components"]["unsloth_zoo"]["version"] == "2026.1.1"


def test_activate_image_and_invalid_targets(env):
    with pytest.raises(RuntimeError, match="無效"):
        env.manager.activate("C")
    with pytest.raises(RuntimeError, match="slot A"):
        env.manager.activate("A")
    assert env.manager.activate("image")["changed"] is False

    env.manager.update()
    with pytest.raises(RuntimeError, match="slot B"):
        env.manager.activate("B")

    result = env.manager.activate("image")
    assert result["changed"] is True
    assert result["active_slot"] == "image"
    assert result["previous_slot"] == "A"
    assert result["rollback_available"] is True
    assert result["patch_update_available"] is False
    assert env.manager.runtime_info()["slot"] == "image"
    # 從 image 也能查遠端；slot A 仍在，但 image 啟用中就算有更新可用。
    assert env.manager.status(check_remote=True)["update_available"] is True

    back = env.manager.rollback()
    assert back["active_slot"] == "A"
    assert back["previous_slot"] == "image"
    assert env.manager.activate("A")["changed"] is False


def test_runtime_info_and_missing_slot(env):
    env.manager.update()
    slot = env.slots_dir / "A"
    info = env.manager.runtime_info()
    assert info["slot"] == "A"
    assert info["pythonpath"] == str(slot / "site")
    assert set(info["components"]) == {"unsloth", "unsloth_zoo"}
    zoo = info["components"]["unsloth_zoo"]
    assert zoo["commit"] == run_git(env.zoo, "rev-parse", "HEAD")
    assert zoo["short_commit"] == zoo["commit"][:9]
    assert zoo["version"] == "2026.1.0"

    shutil.rmtree(slot)
    with pytest.raises(RuntimeError, match="image"):
        env.manager.runtime_info()
    status = env.manager.status()
    assert status["active_slot"] == "A"
    assert status["slots"]["A"] is None
    assert status["patch_update_available"] is False

    # 遺失的 slot 不算最新：更新會重建到另一個 slot。
    rebuilt = env.manager.update()
    assert rebuilt["changed"] is True
    assert rebuilt["active_slot"] == "B"
    assert rebuilt["previous_slot"] == "A"
    assert rebuilt["rollback_available"] is False
    with pytest.raises(RuntimeError, match="已遺失"):
        env.manager.rollback()


def test_patches_applied_and_included_upstream(env):
    write_patch(
        env, "unsloth_zoo", "0001-value.patch",
        make_patch(env.zoo, env.tmp / "scratch-zoo", {"unsloth_zoo/__init__.py": zoo_init("2026.1.0", 2)}),
    )
    write_patch(
        env, "unsloth", "0001-flag.patch",
        make_patch(env.unsloth, env.tmp / "scratch-flag", {"unsloth/models/__init__.py": "PATCHED = True\n"}),
    )
    write_patch(
        env, "unsloth", "0002-cli.patch",
        make_patch(env.unsloth, env.tmp / "scratch-cli", {"cli.py": "# cli v2\n"}),
    )
    # 上游已經合併了同樣的修改。
    commit(env.unsloth, {"cli.py": "# cli v2\n"}, "upstream cli v2")

    status = env.manager.status()
    assert status["patches"] == {
        "unsloth": ["0001-flag.patch", "0002-cli.patch"],
        "unsloth_zoo": ["0001-value.patch"],
    }
    result = env.manager.update()
    built = result["slots"]["A"]["components"]
    assert built["unsloth"]["patches"] == [
        {"name": "0001-flag.patch", "status": "applied"},
        {"name": "0002-cli.patch", "status": "included_upstream"},
    ]
    assert built["unsloth_zoo"]["patches"] == [{"name": "0001-value.patch", "status": "applied"}]
    assert result["patch_update_available"] is False
    output = run_python(
        result["slots"]["A"]["pythonpath"],
        "import unsloth, unsloth.models, unsloth_zoo; print(unsloth.models.PATCHED, unsloth_zoo.VALUE)",
        env.tmp,
    )
    assert output == "True 2"


def test_conflicting_patch_keeps_active_slot(env):
    env.manager.update()
    state_before = env.state_file.read_bytes()
    write_patch(
        env, "unsloth_zoo", "0001-value.patch",
        make_patch(env.zoo, env.tmp / "scratch", {"unsloth_zoo/__init__.py": zoo_init("2026.1.0", 2)}),
    )
    target = commit(env.zoo, {"unsloth_zoo/__init__.py": zoo_init("2026.1.0", 3)}, "rewrite")

    with pytest.raises(RuntimeError) as error:
        env.manager.update()
    message = str(error.value)
    assert f"Patch 無法套用（unsloth_zoo main @ {target[:9]}）：0001-value.patch：" in message
    assert "patch does not apply" in message
    assert "更新未啟用；active slot A 保持不變" in message
    assert env.state_file.read_bytes() == state_before
    assert env.manager.status()["active_slot"] == "A"
    assert sorted(path.name for path in env.slots_dir.iterdir()) == ["A"]


def test_patch_set_change_rebuilds_on_same_commits(env):
    first = env.manager.update()
    write_patch(
        env, "unsloth_zoo", "0001-value.patch",
        make_patch(env.zoo, env.tmp / "scratch", {"unsloth_zoo/__init__.py": zoo_init("2026.1.0", 2)}),
    )
    status = env.manager.status(check_remote=True)
    assert status["patch_update_available"] is True
    assert status["update_available"] is True

    second = env.manager.update()
    assert second["changed"] is True
    assert second["active_slot"] == "B"
    assert second["patch_update_available"] is False
    for name in ("unsloth", "unsloth_zoo"):
        assert (
            second["slots"]["B"]["components"][name]["commit"]
            == first["slots"]["A"]["components"][name]["commit"]
        )
    assert second["slots"]["B"]["components"]["unsloth_zoo"]["patches"] == [
        {"name": "0001-value.patch", "status": "applied"}
    ]
    assert second["slots"]["B"]["patches_signature"] != first["slots"]["A"]["patches_signature"]
    assert env.manager.update()["changed"] is False


def test_failing_import_is_refused(env):
    env.manager.update()
    state_before = env.state_file.read_bytes()

    commit(
        env.unsloth,
        {"unsloth/__init__.py": UNSLOTH_INIT + "import lora_forge_missing_module_xyz\n"},
        "needs a new dependency",
    )
    with pytest.raises(RuntimeError) as error:
        env.manager.update()
    message = str(error.value)
    assert "image 沒有的套件 lora_forge_missing_module_xyz" in message
    assert "Dockerfile" in message
    assert "No module named 'lora_forge_missing_module_xyz'" in message
    assert "更新未啟用；active slot A 保持不變" in message
    assert env.state_file.read_bytes() == state_before
    assert sorted(path.name for path in env.slots_dir.iterdir()) == ["A"]

    # 其他失敗（含套件自己的模組不見、已處理的選用 import）不說成缺相依套件，
    # 但仍提示 image 可能太舊。
    for source in (
        "raise RuntimeError('boom from unsloth')\n",
        "import unsloth_zoo.missing_part\n",
        "try:\n"
        "    import lora_forge_optional_xyz\n"
        "except ModuleNotFoundError:\n"
        "    from json import does_not_exist\n",
    ):
        commit(env.unsloth, {"unsloth/__init__.py": UNSLOTH_INIT + source}, "broken release")
        with pytest.raises(RuntimeError) as error:
            env.manager.update()
        message = str(error.value)
        assert "沒有的套件" not in message
        assert "image" in message
        assert "active slot A 保持不變" in message
        assert env.state_file.read_bytes() == state_before
        assert sorted(path.name for path in env.slots_dir.iterdir()) == ["A"]
    assert "does_not_exist" in message


def test_failing_import_from_image_keeps_image(env):
    commit(env.zoo, {"unsloth_zoo/__init__.py": "raise ImportError('needs newer transformers')\n"}, "bad")
    with pytest.raises(RuntimeError) as error:
        env.manager.update()
    message = str(error.value)
    assert "更新未啟用；仍使用 image 內建版本" in message
    assert "needs newer transformers" in message
    assert not env.state_file.exists()
    assert env.manager.status()["active_slot"] == "image"


def test_missing_package_directory_names_component(env):
    run_git(env.zoo, "mv", "unsloth_zoo", "renamed_zoo")
    run_git(env.zoo, "commit", "-q", "-m", "move package")
    with pytest.raises(RuntimeError, match="unsloth_zoo 的原始碼缺少 unsloth_zoo/ package"):
        env.manager.update()
    assert env.manager.status()["active_slot"] == "image"


def test_uncommitted_cache_edits_do_not_leak(env):
    env.manager.update()
    # cache 沒有 checkout 工作目錄；有人在裡面放了檔案也不該影響 slot
    cache_file = env.data / "unsloth_sources" / "unsloth_zoo" / "unsloth_zoo" / "__init__.py"
    cache_file.parent.mkdir(exist_ok=True)
    cache_file.write_text(zoo_init("9999.0.0", 42))
    commit(env.zoo, {"unsloth_zoo/extra.py": "X = 1\n"}, "zoo extra")

    result = env.manager.update()
    assert result["active_slot"] == "B"
    site = Path(result["slots"]["B"]["pythonpath"])
    assert (site / "unsloth_zoo" / "__init__.py").read_text() == zoo_init("2026.1.0")
    assert (site / "unsloth_zoo" / "extra.py").is_file()
    assert result["slots"]["B"]["components"]["unsloth_zoo"]["version"] == "2026.1.0"


def test_repositories_owned_by_another_user(env, monkeypatch):
    # 容器以 root 執行，webui-data 卻屬於宿主機使用者；以 git 的測試開關模擬
    # 每個 repo 都是別人的。clone --shared 讀 cache 時的 upload-pack 也要過得去。
    monkeypatch.setenv("GIT_TEST_ASSUME_DIFFERENT_OWNER", "1")
    assert env.manager.status(check_remote=True)["update_available"] is True
    assert env.manager.update()["active_slot"] == "A"
    cache = env.data / "unsloth_sources" / "unsloth_zoo"
    refused = subprocess.run(["git", "-C", str(cache), "status"], capture_output=True, text=True)
    assert "dubious ownership" in refused.stderr

    monkeypatch.delenv("GIT_TEST_ASSUME_DIFFERENT_OWNER")
    commit(env.zoo, {"unsloth_zoo/__init__.py": zoo_init("2026.1.1")}, "zoo two")
    monkeypatch.setenv("GIT_TEST_ASSUME_DIFFERENT_OWNER", "1")
    assert env.manager.update()["active_slot"] == "B"


def test_broken_cache_does_not_reach_outer_repository(env):
    # cache 的 .git 壞掉時，git 不能往上找到外層 repo（例如專案本身）去操作。
    subprocess.run(["git", "init", "-q", str(env.tmp)], check=True)
    (env.data / "unsloth_sources" / "unsloth" / ".git").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="not a git repository"):
        env.manager.update()
    assert run_git(env.tmp, "remote") == ""


def test_cache_directory_without_git_is_rejected(env):
    cache = env.data / "unsloth_sources" / "unsloth"
    cache.mkdir(parents=True)
    (cache / "junk.txt").write_text("not a repo\n")
    with pytest.raises(RuntimeError, match="缺少 .git"):
        env.manager.update()
    assert env.manager.status()["active_slot"] == "image"
    assert (cache / "junk.txt").read_text() == "not a repo\n"


def test_check_remote_does_not_clone_the_sources(env):
    status = env.manager.status(check_remote=True)
    assert status["update_available"] is True
    assert not (env.data / "unsloth_sources").exists()


def test_update_target_is_the_slot_not_in_use(env):
    assert env.manager.status()["update_target"] == "A"
    assert env.manager.update()["update_target"] == "B"
    env.manager.activate("image")
    assert env.manager.status()["update_target"] == "A"


def test_one_operation_at_a_time_while_reads_keep_working(env):
    env.manager.update()
    assert env.manager.status()["busy"] is False
    # 模擬另一個請求正在更新（握著鎖跑好幾分鐘）
    with env.manager._exclusive():
        for operation in (env.manager.update, env.manager.rollback, lambda: env.manager.activate("image")):
            with pytest.raises(RuntimeError, match="進行中"):
                operation()
        status = env.manager.status()
        assert status["busy"] is True and status["active_slot"] == "A"
        assert env.manager.runtime_info()["slot"] == "A"
    result = env.manager.activate("image")
    assert result["changed"] is True and result["busy"] is False


def test_version_is_read_from_wherever_upstream_keeps_it(env):
    # 2026.12 起 unsloth 把 __version__ 搬到 _version.py，models/_utils.py 只剩 import
    commit(
        env.unsloth,
        {
            "unsloth/_version.py": '__version__ = "2026.12.8"\n',
            "unsloth/models/_utils.py": "from .._version import __version__\n",
        },
        "move version",
    )
    result = env.manager.update()
    assert result["slots"]["A"]["components"]["unsloth"]["version"] == "2026.12.8"
    site = result["slots"]["A"]["pythonpath"]
    code = "from importlib.metadata import version; print(version('unsloth'))"
    assert run_python(site, code, env.tmp) == "2026.12.8"


ZOO_PYPROJECT = """\
[project]
name = "unsloth_zoo"

[tool.setuptools.packages.find]
include = ["unsloth_zoo", "unsloth_zoo.*", "unsloth_zoo_downloads", "unsloth_zoo_downloads.*"]
exclude = ["tests*", "scripts*"]
"""


def test_slot_exposes_every_package_the_repo_ships(env):
    # unsloth-zoo 的 repo 出貨兩個頂層 package，unsloth_zoo 會 import 旁邊那個；
    # 沒列在打包清單裡的目錄（即使是 package）不能跟著上 import 路徑。
    commit(
        env.zoo,
        {
            "pyproject.toml": ZOO_PYPROJECT,
            "unsloth_zoo/__init__.py": zoo_init("2026.2.0") + "from unsloth_zoo_downloads import hf_cache\n",
            "unsloth_zoo_downloads/__init__.py": "",
            "unsloth_zoo_downloads/hf_cache.py": "READY = True\n",
            "unsloth_zoo_cache/__init__.py": "",
            "tests/__init__.py": "",
        },
        "zoo ships a second package",
    )
    result = env.manager.update()
    slot = result["slots"]["A"]
    assert slot["components"]["unsloth_zoo"]["packages"] == ["unsloth_zoo", "unsloth_zoo_downloads"]
    assert slot["components"]["unsloth"]["packages"] == ["unsloth"]
    site = Path(slot["pythonpath"])
    assert sorted(path.name for path in site.iterdir() if not path.name.endswith(".dist-info")) == [
        "unsloth", "unsloth_zoo", "unsloth_zoo_downloads",
    ]
    code = "import unsloth, unsloth_zoo_downloads.hf_cache as c; print(c.READY)"
    assert run_python(str(site), code, env.tmp) == "True"


def test_unpackaged_sibling_is_not_blamed_on_the_image(env):
    commit(
        env.zoo,
        {
            "pyproject.toml": ZOO_PYPROJECT,
            "unsloth_zoo/__init__.py": zoo_init("2026.2.0") + "import unsloth_zoo_extra\n",
            "unsloth_zoo_extra/__init__.py": "",
        },
        "zoo imports a package it does not ship",
    )
    with pytest.raises(RuntimeError) as failure:
        env.manager.update()
    message = str(failure.value)
    assert "unsloth_zoo_extra" in message and "不是 image 的問題" in message
    assert "digest" not in message
    assert env.manager.status()["active_slot"] == "image"
