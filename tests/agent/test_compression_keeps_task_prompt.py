"""keep_task_prompt: a one-message task survives every compaction verbatim.

Studio's executor runs a whole task as ONE user message followed by a long
tool loop. With protect_first_n decaying to 0 after the first compaction
(#11996), the second compaction found that message in the compressible
middle and summarised it away: the second pass still shrinks the tokens
(old tool results are pruned first), but the task is then nowhere in the
transcript verbatim - only inside a summary the model is told is reference.
"""
from unittest.mock import MagicMock, patch

from agent.context_compressor import ContextCompressor
from agent.model_metadata import estimate_messages_tokens_rough as tokens

TASK = "Task: create the `video_edit` project and export `lake.mov`."


def _summary(*_a, **_kw):
    got = MagicMock()
    got.choices = [MagicMock()]
    got.choices[0].message.content = "Done so far: clicked things."
    return got


def _steps(first, n):
    """`n` tool exchanges of ~600 tokens each, numbered from `first`."""
    out = []
    for i in range(first, first + n):
        out.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": f"c{i}", "type": "function",
             "function": {"name": "do", "arguments": f'{{"step": {i}}}'}}]})
        out.append({"role": "tool", "tool_call_id": f"c{i}",
                    "content": f"step {i}: " + "the screen changed. " * 120})
    return out


def _compressor(keep):
    with patch("agent.context_compressor.get_model_context_length",
               return_value=1_050_000):
        return ContextCompressor(model="test", quiet_mode=True,
                                 threshold_tokens_cap=60_000,
                                 summary_target_ratio=0.30,
                                 keep_task_prompt=keep)


def _twice(c):
    msgs = [{"role": "user", "content": TASK}] + _steps(0, 120)
    with patch("agent.context_compressor.call_llm", side_effect=_summary):
        once = c.compress(msgs)
        grown = once + _steps(1000, 120)
        twice = c.compress(grown)
    return msgs, once, grown, twice


def test_the_task_is_first_and_verbatim_after_two_compactions():
    """Studio's settings: compact at 60k, to about 25k."""
    c = _compressor(keep=True)
    msgs, once, grown, twice = _twice(c)
    assert c.compression_count == 2
    for after in (once, twice):
        assert after[0] == {"role": "user", "content": TASK}
        assert sum(1 for m in after if m.get("content") == TASK) == 1
    for before, after in ((msgs, once), (grown, twice)):
        assert tokens(before) > 60_000 and tokens(after) < 30_000


def test_without_it_the_second_compaction_loses_the_task():
    """The behaviour the setting exists for, pinned so a change upstream that
    fixes it is noticed."""
    c = _compressor(keep=False)
    _msgs, once, _grown, twice = _twice(c)
    assert once[0] == {"role": "user", "content": TASK}
    assert not any(m.get("content") == TASK for m in twice)


def test_it_is_off_unless_asked_for():
    c = _compressor(keep=False)
    c.compression_count = 1
    assert c._effective_protect_first_n() == 0
    c.keep_task_prompt = True
    assert c._effective_protect_first_n() == 1
