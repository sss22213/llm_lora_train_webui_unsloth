import pytest

from work import webui_runner as runner


@pytest.mark.parametrize(
    "name,model_type,expected",
    [
        ("meta-models/Muse-Glimmer-1.5-30B", "", ("multimodal", True)),
        ("/workspace/models/renamed", "muse_glimmer", ("multimodal", True)),
        ("Muse-Glimmer-text", "muse_glimmer_text", ("language", True)),
        ("Muse-Glimmer-1.5-30B-assistant", "muse_glimmer_assistant", ("language", False)),
        ("LatitudeGames/Muse-12B", "mistral", ("language", False)),
        ("Qwen4", "qwen4_moe", ("language", False)),
        ("Qwen3-VL", "qwen3_vl", ("multimodal", False)),
        ("gemma-4-12b-it", "gemma4", ("multimodal", False)),
    ],
)
def test_auto_loader_and_muse_format(name, model_type, expected):
    assert runner.resolve_model_family(name, "auto", model_type) == expected


def test_explicit_loader_does_not_change_muse_chat_format():
    assert runner.resolve_model_family("local", "language", "muse_glimmer") == ("language", True)


class Tokenizer:
    def __init__(self, ids, mask):
        self.ids = ids
        self.mask = mask

    def apply_chat_template(self, messages, **kwargs):
        self.kwargs = kwargs
        return {"input_ids": self.ids, "assistant_masks": self.mask}


def test_muse_native_mask_keeps_all_assistant_spans_and_excludes_tool_results():
    # system, user, assistant tool call, tool result, assistant reasoning and final reply
    tok = Tokenizer([1, 2, 3, 4, 5, 6, 7, 8], [0, 0, 1, 1, 0, 1, 1, 1])
    out = runner.encode_muse_chat(tok, [], assistant_only=True, reasoning_effort="low")
    assert tok.kwargs == {
        "add_generation_prompt": False, "tokenize": True, "return_dict": True,
        "return_assistant_tokens_mask": True, "reasoning_effort": "low",
    }
    assert out["input_ids"] == tok.ids
    assert out["labels"] == [-100, -100, 3, 4, -100, 6, 7, 8]


def test_muse_full_loss_needs_no_generation_mask():
    tok = Tokenizer([2, 3, 4], None)
    out = runner.encode_muse_chat(tok, [], assistant_only=False)
    assert not tok.kwargs["return_assistant_tokens_mask"]
    assert out["labels"] == out["input_ids"] == tok.ids


@pytest.mark.parametrize("mask", [None, [], [0, 0], [1]])
def test_muse_invalid_masks_fail_before_training(mask):
    with pytest.raises(ValueError, match="assistant"):
        runner.encode_muse_chat(Tokenizer([1, 2], mask), [], assistant_only=True)


def test_muse_rejects_batched_processor_result():
    with pytest.raises(ValueError, match="一維"):
        runner.encode_muse_chat(Tokenizer([[1, 2]], [[0, 1]]), [], assistant_only=True)


def test_muse_tool_arguments_accept_openai_strings_and_dicts():
    calls = [{"function": {"arguments": x}} for x in ('{"tag":"cat"}', {"tag": "dog"})]
    runner.parse_tool_arguments([{"tool_calls": None}, {"tool_calls": calls}])
    assert [c["function"]["arguments"] for c in calls] == [{"tag": "cat"}, {"tag": "dog"}]
