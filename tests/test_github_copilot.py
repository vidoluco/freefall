"""Exercise the native Copilot stdio boundary without credentials, network or a real model."""

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

from freefall import cli
from freefall.providers import Frame, Message, ProviderError, get_provider
from freefall.providers import github_copilot as copilot

FRAME = Frame(b"frame", 1, 1, 0)
MESSAGES = [Message("system", "Commands only"), Message("user", "Open Safari")]


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    log = tmp_path / "calls.jsonl"
    processes = []
    start = asyncio.create_subprocess_exec

    def configure(mode):
        async def spawn(exe, *args, **kwargs):
            assert "--stdio" in args and "--headless" in args
            assert "GH_TOKEN" not in kwargs["env"] and "COPILOT_ALLOW_ALL" not in kwargs["env"]
            proc = await start(
                sys.executable, str(Path(__file__).with_name("copilot_peer.py")), mode, str(log), **kwargs
            )
            processes.append(proc)
            return proc

        monkeypatch.setenv("GH_TOKEN", "not-for-the-child")
        monkeypatch.setenv("COPILOT_ALLOW_ALL", "true")
        monkeypatch.setattr(copilot, "find_binary", lambda _: sys.executable)
        monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)

    def calls():
        return {v["method"]: v["params"] for v in map(json.loads, log.read_text().splitlines())}

    return configure, calls, processes


async def collect(provider):
    return [s async for s in provider.stream(MESSAGES, images=[FRAME])]


def test_image_and_conversation_stream_once(runtime):
    configure, calls, processes = runtime
    configure("stream")
    planner = get_provider("github-copilot:vision")
    assert asyncio.run(collect(planner)) == ["open ", '"Safari"\n']
    assert planner.timing.first_token_at <= planner.timing.done_at
    session = calls()["session.create"]
    assert session["allowedModels"] == ["vision"]
    assert session["systemMessage"] == {"mode": "replace", "content": "Commands only"}
    assert session["availableTools"] == [] and not session["enableConfigDiscovery"]
    assert not Path(session["configDir"]).exists()
    request = calls()["session.send"]
    assert request["attachments"] == [{"type": "blob", "mimeType": "image/jpeg", "data": "ZnJhbWU="}]
    assert "Open Safari" in request["prompt"]
    assert processes[0].returncode is not None


@pytest.mark.parametrize(
    "mode,error",
    [
        ("signed-out", "copilot login"),
        ("missing-model", "model ID"),
        ("text", "screenshots"),
        ("tools", "tools are disabled"),
        ("switch", "requested model"),
        ("old", "protocol v3"),
    ],
)
def test_refusal_before_sending_screen(runtime, mode, error):
    configure, calls, _ = runtime
    configure(mode)
    with pytest.raises(ProviderError, match=error):
        asyncio.run(collect(get_provider("github-copilot:vision")))
    assert "session.send" not in calls()


@pytest.mark.parametrize("mode", ["permission", "tool", "error", "malformed", "request"])
def test_unexpected_activity_fails_closed(runtime, mode):
    configure, _, processes = runtime
    configure(mode)
    with pytest.raises(ProviderError) as exc:
        asyncio.run(collect(get_provider("github-copilot:vision")))
    assert "private detail" not in str(exc.value)
    assert processes[0].returncode is not None


def test_status_is_only_a_category(runtime, capsys, monkeypatch):
    configure, calls, _ = runtime
    for mode, result in [("stream", "signed-in"), ("signed-out", "signed-out"), ("old", "unknown")]:
        configure(mode)
        assert cli.main(["copilot-status"]) == 0
        assert capsys.readouterr().out.strip() == result
    assert set(calls()) == {"connect", "auth.getStatus"}
    monkeypatch.setattr(copilot, "find_binary", lambda _: None)
    assert asyncio.run(copilot.status()) == "missing"


@pytest.mark.parametrize("mode", ["catalog", "signed-out", "catalog-error", "missing-model"])
def test_picker_uses_current_account_without_a_prompt(runtime, capsys, mode):
    configure, calls, _ = runtime
    configure(mode)
    assert cli.main(["models", "--provider", "github-copilot", "--vision", "--json"]) == int(
        mode in ("signed-out", "catalog-error")
    )
    output = capsys.readouterr().out
    assert "private detail" not in output
    data = json.loads(output)
    assert data["status"] == (mode if mode in ("signed-out", "catalog-error") else "signed-in")
    assert data["login"] == ("" if mode == "signed-out" else "example_user")
    assert [(m["id"], m["name"]) for m in data["models"]] == (
        [("vision", "vision"), ("vision-2", "Vision Two")] if mode == "catalog" else []
    )
    assert "session.create" not in calls()
    assert ("models.list" in calls()) == (mode != "signed-out")


def test_cancel_during_stream_reaps_runtime_and_removes_session(runtime):
    configure, calls, processes = runtime
    configure("hang")

    async def cancel():
        stream = get_provider("github-copilot:vision").stream(MESSAGES)
        assert await asyncio.wait_for(anext(stream), 5) == "open "
        pending = asyncio.create_task(anext(stream))
        await asyncio.sleep(0)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert processes[0].returncode is not None
        assert not os.path.exists(calls()["session.create"]["configDir"])

    asyncio.run(cancel())


@pytest.mark.parametrize("mode", ["v4", "repeat"])
def test_protocol_v4_and_repeated_replies_run_once(runtime, mode):
    configure, _, processes = runtime
    configure(mode)
    assert asyncio.run(collect(get_provider("github-copilot:vision"))) == ["open ", '"Safari"\n']
    assert processes[0].returncode is not None


def test_a_reply_split_over_two_messages_keeps_both(runtime):
    configure, _, _ = runtime
    configure("split")
    assert asyncio.run(collect(get_provider("github-copilot:vision"))) == ["open ", '"Safari"\n', "done\n"]
