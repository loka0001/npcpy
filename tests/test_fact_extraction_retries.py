"""get_facts and zoom_in must stop asking after n_attempts replies without facts."""
import pytest

from npcpy import llm_funcs

FACT = {"statement": "Paris is in France"}


@pytest.fixture
def replies(monkeypatch):
    """Answer each model call with the next reply, then repeat the last one."""
    state = {"queue": [], "calls": []}

    def fake_response(prompt, **kwargs):
        state["calls"].append(kwargs)
        assert len(state["calls"]) <= 20, "the model is asked without a limit"
        queue = state["queue"]
        return {"response": queue.pop(0) if len(queue) > 1 else queue[0]}

    monkeypatch.setattr(llm_funcs, "get_llm_response", fake_response)
    return state


FUNCTIONS = [
    pytest.param(lambda **kw: llm_funcs.get_facts("text", **kw), "facts", id="get_facts"),
    pytest.param(lambda **kw: llm_funcs.zoom_in([FACT], **kw), "implied_facts", id="zoom_in"),
]


@pytest.mark.parametrize("call, key", FUNCTIONS)
@pytest.mark.parametrize("reply", ["empty list", "no key", "null", "not JSON"])
def test_stops_after_n_attempts(replies, call, key, reply):
    replies["queue"] = [{"empty list": {key: []}, "no key": {}, "null": {key: None}, "not JSON": "Sorry."}[reply]]
    assert call(model="m", provider="p") == []
    assert len(replies["calls"]) == 3


@pytest.mark.parametrize("call, key", FUNCTIONS)
def test_retry_sends_the_same_request(replies, call, key):
    replies["queue"] = [{key: []}, "Sorry.", {key: [FACT]}]
    assert call(model="m", provider="p", context="notes", temperature=0) == [FACT]
    first, *retries = replies["calls"]
    assert retries == [first, first]


def test_retry_does_not_repeat_the_npc_context(replies):
    class Npc:
        context = "npc notes"

    replies["queue"] = [{"facts": []}]
    llm_funcs.get_facts("text", npc=Npc(), context="notes")
    assert {call["context"] for call in replies["calls"]} == {"npc notes\n\nnotes"}
