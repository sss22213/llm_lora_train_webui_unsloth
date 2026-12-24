"""介面語言檔的完整性：原文改了或新增了，對照表沒跟上時要在這裡失敗。"""
import ast
import json
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "webui" / "static"
LANGUAGES = ("en", "ja", "ko", "zh-CN")
CJK = re.compile(r"[　-〿一-鿿＀-￯]")
HAN = re.compile(r"[一-鿿]")
PLACEHOLDER = re.compile(r"\{(\w+)\}")
# 後端把兩段接在一起、中間沒有固定文字，前端分不開，所以另外收整句的樣板
COMBINED_MESSAGES = {
    "連不到推理伺服器（{}{}）：{}；伺服器要求 API key（vLLM 的 --api-key / VLLM_API_KEY），請填在表單的 API key 欄",
}


class TextCollector(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.found: set[str] = set()

    def handle_starttag(self, tag, attrs):
        self.found |= {value for name, value in attrs if name in ("placeholder", "aria-label", "title") and value}

    def handle_data(self, data):
        self.found.add(data.strip())


def ui_sources() -> set[str]:
    collector = TextCollector()
    collector.feed((STATIC / "index.html").read_text(encoding="utf-8"))
    script = re.sub(r"(?m)(^|\s)//.*$", "", "\n".join(
        (STATIC / name).read_text(encoding="utf-8") for name in ("app.js", "datasets.js")
    ))
    literals = {json.loads(match) for match in re.findall(r'"(?:[^"\\\n]|\\.)*"', script)}
    return {text for text in collector.found | literals if CJK.search(text)}


def template_of(node) -> str | None:
    """字串或 f-string 還原成樣板，變數部分寫成 {}；不是字串就回傳 None。"""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(part.value if isinstance(part, ast.Constant) else "{}" for part in node.values)
    return None


def branches(node) -> list:
    """`a if x else b`、`a or b` 拆成各個可能的值。"""
    if isinstance(node, ast.IfExp):
        return branches(node.body) + branches(node.orelse)
    if isinstance(node, ast.BoolOp):
        return [leaf for value in node.values for leaf in branches(value)]
    return [node]


def server_sources() -> set[str]:
    """後端會顯示在畫面上的訊息：raise 的內容、detail= / message=，以及寫進 error 的字串。"""
    found: set[str] = set()
    for name in ("main.py", "unsloth_version.py", "dataset_io.py", "dataset_manager.py"):
        for node in ast.walk(ast.parse((ROOT / "webui" / name).read_text(encoding="utf-8"))):
            values = []
            if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
                values = [*node.exc.args, *(keyword.value for keyword in node.exc.keywords)]
            elif isinstance(node, ast.Call):
                values = [keyword.value for keyword in node.keywords if keyword.arg in ("detail", "message", "label", "error")]
            elif isinstance(node, ast.Assign):
                target = node.targets[0]
                label = getattr(target, "attr", None) or getattr(target, "id", None)
                if isinstance(target, ast.Subscript) and isinstance(target.slice, ast.Constant):
                    label = target.slice.value
                if label in ("error", "kept", "hint", "label", "IMAGE_HINT"):
                    values = [node.value]
            elif isinstance(node, ast.FunctionDef) and node.name == "_label":
                values = [inner.value for inner in ast.walk(node) if isinstance(inner, ast.Return)]
            for value in values:
                for leaf in branches(value):
                    text = template_of(leaf)
                    if text and HAN.search(text):
                        found.add(text)
    return found


def load(language: str) -> dict:
    return json.loads((STATIC / "i18n" / f"{language}.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("language", LANGUAGES)
def test_every_ui_string_is_translated(language):
    assert set(load(language)["ui"]) == ui_sources()


@pytest.mark.parametrize("language", LANGUAGES)
def test_every_server_message_is_translated(language):
    known = {PLACEHOLDER.sub("{}", source) for source in load(language)["server"]}
    assert known - COMBINED_MESSAGES == server_sources()


@pytest.mark.parametrize("language", LANGUAGES)
def test_translations_keep_placeholders_and_are_not_empty(language):
    for section in load(language).values():
        for source, target in section.items():
            assert target.strip(), source
            assert sorted(PLACEHOLDER.findall(source)) == sorted(PLACEHOLDER.findall(target)), source
            # 譯文會放進 innerHTML；只有原文本來就有 < 的（靜態文字節點）才允許
            assert "<" in source or "<" not in target, source


@pytest.mark.parametrize("language", ["en", "ko"])
def test_translations_contain_no_leftover_chinese(language):
    for section in load(language).values():
        assert not [target for target in section.values() if HAN.search(target)]


def test_language_files_match_the_selector():
    script = (STATIC / "i18n.js").read_text(encoding="utf-8")
    declared = set(re.findall(r'^  "?([\w-]+)"?: \{ name:', script, re.M))
    assert declared == {"zh-TW", *LANGUAGES}
    assert {path.stem for path in (STATIC / "i18n").glob("*.json")} == set(LANGUAGES)
