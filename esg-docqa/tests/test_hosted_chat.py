"""The hosted model call: request sent to each service, and cost counted towards the spending limit. No network."""
import pytest

from docqa import common


class Reply:
    status_code = 200

    def __init__(self, usage):
        self.usage = usage

    def json(self):
        return {"choices": [{"message": {"content": "<think></think> entailed"}}], "usage": self.usage}


@pytest.fixture
def send(monkeypatch):
    def run(backend, usage, limit="1"):
        sent = {}

        class Session:
            def post(self, url, json, timeout, headers):
                sent.update(url=url, body=json, headers=headers)
                return Reply(usage)

        monkeypatch.setattr(common, "USAGE", {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0})
        monkeypatch.setattr(common._SESSION, "s", Session(), raising=False)
        monkeypatch.setenv("DOCQA_BACKEND", backend)
        monkeypatch.setenv(common.KEYS[backend], "k")
        monkeypatch.setenv("DOCQA_MAX_COST", limit)
        monkeypatch.delenv("DOCQA_OPENROUTER_PROVIDER", raising=False)
        call = lambda: common.chat("qwen3:14b", [{"role": "user", "content": "x"}], num_ctx=8192, max_tokens=9,
                                   think=False, response_format={"type": "object"})
        return call, sent
    return run


def test_vercel_request_and_token_priced_cost(send):
    call, sent = send("vercel", {"prompt_tokens": 1_000_000, "completion_tokens": 500_000}, limit="0.2")
    assert call() == "entailed"
    assert sent["url"].startswith("https://ai-gateway.vercel.sh/")
    body = sent["body"]
    assert body["model"] == "alibaba/qwen-3-14b" and body["temperature"] == 0.0 and body["max_tokens"] == 9
    assert body["providerOptions"] == {"gateway": {"only": ["deepinfra"]}} and "provider" not in body
    assert body["reasoning"]["enabled"] is False and body["response_format"]["type"] == "json_schema"
    assert common.USAGE["cost"] == pytest.approx(0.24)
    with pytest.raises(common.BudgetExceeded):
        call()


def test_vercel_stated_cost_wins(send):
    call, _ = send("vercel", {"prompt_tokens": 1_000_000, "completion_tokens": 0, "cost": 0.05})
    call()
    assert common.USAGE["cost"] == pytest.approx(0.05)


def test_openrouter_request_unchanged(send):
    call, sent = send("openrouter", {"prompt_tokens": 10, "completion_tokens": 1, "cost": 0.01})
    call()
    assert sent["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert sent["body"] == {
        "model": "qwen/qwen3-14b", "messages": [{"role": "user", "content": "x"}], "temperature": 0.0, "seed": 0,
        "provider": {"order": ["deepinfra/fp8"], "allow_fallbacks": False, "require_parameters": True},
        "usage": {"include": True}, "max_tokens": 9, "reasoning": {"enabled": False, "exclude": True},
        "response_format": {"type": "json_schema", "json_schema": {"name": "response", "schema": {"type": "object"}}}}
    assert common.USAGE["cost"] == pytest.approx(0.01)
