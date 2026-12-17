"""agy: plans with the user's Antigravity plan over `agy acp` (ACP, JSON-RPC
on stdio). An in-process fake stands in for agy: no process, no network."""

import asyncio

import pytest

from freefall.cli import _key_vendor
from freefall.config import Config
from freefall.providers import agy, get_provider
from freefall.providers.base import Message, ProviderError
from freefall.types import Frame


class FakeAgy:
    """Answers like `agy acp`. `script` says what one prompt turn sends back."""

    def __init__(self, script):
        self.script = script
        self.sent = []  # every message Freefall sent
        self.inbox: asyncio.Queue = asyncio.Queue()
        self.sessions = 0

    async def start(self):
        pass

    def stderr_tail(self):
        return ""

    async def send(self, msg):
        self.sent.append(msg)
        method, rid = msg.get("method"), msg.get("id")
        if method == "initialize":
            await self.inbox.put({"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": 1}})
        elif method == "session/new":
            self.sessions += 1
            await self.inbox.put({"jsonrpc": "2.0", "id": rid, "result": {"sessionId": f"s{self.sessions}"}})
        elif method == "session/set_config_option":
            await self.inbox.put({"jsonrpc": "2.0", "id": rid, "result": {}})
        elif method == "session/prompt":
            sid = msg["params"]["sessionId"]
            for kind, value in self.script:
                if kind == "text":
                    update = {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": value}}
                    await self.inbox.put(
                        {"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": update}}
                    )
                elif kind == "tool":
                    update = {"sessionUpdate": "tool_call", "toolCallId": "t1", "title": value}
                    await self.inbox.put(
                        {"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": update}}
                    )
                    return  # the turn never ends by itself
                elif kind == "permission":
                    await self.inbox.put(
                        {
                            "jsonrpc": "2.0",
                            "id": 900,
                            "method": "session/request_permission",
                            "params": {"sessionId": sid},
                        }
                    )
                    return
            await self.inbox.put(
                {
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": {"stopReason": "end_turn", "usage": {"inputTokens": 10, "outputTokens": 4}},
                }
            )

    async def recv(self):
        return await self.inbox.get()

    async def close(self):
        await self.inbox.put(None)


def frame():
    return Frame(jpeg=b"\xff\xd8jpeg", width=1280, height=800, seq=1, t=0.0)


def provider(fake, model="", tmp_path=None):
    return agy.AgyProvider(
        model,
        agy_bin="/test/agy",
        workdir=str(tmp_path) if tmp_path else None,
        transport_factory=lambda argv, cwd: fake,
    )


async def collect(p, **kw):
    return "".join(
        [d async for d in p.stream([Message("system", "Write commands."), Message("user", "open Safari")], **kw)]
    )


@pytest.fixture(autouse=True)
def _fresh_clients():
    yield
    asyncio.run(agy.close_all())


def test_plans_with_plain_text_and_inline_screenshot(tmp_path):
    fake = FakeAgy([("text", "click 500 "), ("text", '300\ndone "opened"\n')])
    p = provider(fake, "medium", tmp_path)

    async def run():
        first = await collect(p, images=[frame()])
        second = await collect(p, images=[frame()])
        return first, second

    first, second = asyncio.run(run())
    assert first == second == 'click 500 300\ndone "opened"\n'
    methods = [m.get("method") for m in fake.sent]
    assert methods.count("initialize") == 1, "one agy acp for the whole brain"
    assert methods.count("session/new") == 2, "a fresh session per turn: nothing carried over"
    level = next(m for m in fake.sent if m.get("method") == "session/set_config_option")["params"]
    assert level == {"sessionId": "s1", "configId": "thought_level", "value": "medium"}
    prompt = next(m for m in fake.sent if m.get("method") == "session/prompt")["params"]["prompt"]
    assert (
        prompt[0]["type"] == "text"
        and "Do not use any tool" in prompt[0]["text"]
        and "open Safari" in prompt[0]["text"]
    )
    assert prompt[1] == {"type": "image", "mimeType": "image/jpeg", "data": frame().b64()}
    assert p.timing.input_tokens == 10 and p.timing.output_tokens == 4


@pytest.mark.parametrize("script", [[("text", "click 1 2\n"), ("tool", "Run shell")], [("permission", "")]])
def test_any_tool_use_stops_the_turn(script):
    fake = FakeAgy(script)
    p = provider(fake)
    with pytest.raises(ProviderError, match="does not allow"):
        asyncio.run(collect(p))
    sent = {m.get("method") for m in fake.sent}
    if script[0][0] == "permission":
        reply = next(m for m in fake.sent if m.get("id") == 900)
        assert reply["result"] == {"outcome": {"outcome": "cancelled"}}
    else:
        assert "session/cancel" in sent


def test_spec_and_keys(monkeypatch):
    monkeypatch.setattr(agy.accounts, "find", lambda _cli: "/test/agy")
    p = get_provider("agy:", Config())
    assert p.name == "agy:low" and p.agy_bin == "/test/agy" and p.coordinate_space == "norm1000"
    assert get_provider("antigravity:high", Config()).name == "agy:high"
    with pytest.raises(ValueError, match="thinking level"):
        get_provider("agy:gpt-5", Config())
    assert _key_vendor("agy:") is None and _key_vendor("antigravity:high") is None


def test_missing_agy_says_how_to_fix(monkeypatch):
    monkeypatch.setattr(agy.accounts, "find", lambda _cli: None)
    with pytest.raises(ProviderError, match="agy login"):
        asyncio.run(collect(get_provider("agy:", Config())))
