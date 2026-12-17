"""GitHub Copilot CLI's native stdio protocol (v3 and v4). One isolated process per turn."""

from __future__ import annotations

import asyncio
import json
import os
import signal
from contextlib import asynccontextmanager, suppress
from tempfile import TemporaryDirectory
from typing import AsyncIterator, Sequence

from ..accounts import find_binary
from ..config import Config
from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec
from .chatgpt import child_env

PROTOCOL_VERSIONS = (3, 4)  # CLI 1.0.128 answers 4
_PROTOCOL_ERROR = "Invalid GitHub Copilot CLI response. Update Copilot CLI and check copilot login."


class _RPC:
    """Sequential JSON-RPC requests, with unsolicited events during session.send."""

    def __init__(self, process: asyncio.subprocess.Process):
        self.process = process
        self.request_id = 0
        self.model: str | None = None

    async def send(self, method: str, **params) -> None:
        self.request_id += 1
        body = json.dumps({"jsonrpc": "2.0", "id": self.request_id, "method": method, "params": params}).encode()
        writer = self.process.stdin
        assert writer is not None
        writer.write(f"Content-Length: {len(body)}\r\n\r\n".encode())
        writer.write(body)
        await writer.drain()

    async def read(self) -> dict:
        reader = self.process.stdout
        assert reader is not None
        header = await reader.readuntil(b"\r\n\r\n")
        key, _, size = header.partition(b":")
        if key.lower() != b"content-length" or not size.strip().isdigit() or not 0 < int(size) <= 16 * 1024 * 1024:
            raise ProviderError(_PROTOCOL_ERROR)
        msg = json.loads(await reader.readexactly(int(size)))
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            raise ProviderError(_PROTOCOL_ERROR)
        if "method" in msg and "id" in msg:
            raise ProviderError("Copilot requested an external action. Freefall stopped the turn.")
        if "error" in msg:
            raise ProviderError("GitHub Copilot request failed. Check copilot login, model access and quota.")
        if "id" in msg and msg["id"] != self.request_id:
            raise ProviderError(_PROTOCOL_ERROR)
        if msg.get("method") == "session.event":
            event = msg["params"]["event"]
            if event["type"] == "session.model_change" and event["data"]["newModel"] != self.model:
                raise ProviderError("Copilot switched models. Choose an available model in Settings.")
        return msg

    async def request(self, method: str, **params) -> dict:
        await self.send(method, **params)
        while True:
            msg = await self.read()
            if msg.get("id") == self.request_id:
                if not isinstance(msg.get("result"), dict):
                    raise ProviderError(_PROTOCOL_ERROR)
                return msg["result"]
            _event(msg)

    async def account(self) -> str | None:
        """None means signed out. Some hosts authenticate without returning a login."""
        if (await self.request("connect")).get("protocolVersion") not in PROTOCOL_VERSIONS:
            raise ProviderError("GitHub Copilot CLI must support stdio protocol v3 or v4.")
        auth = await self.request("auth.getStatus")
        if not isinstance(auth.get("isAuthenticated"), bool):
            raise ProviderError(_PROTOCOL_ERROR)
        if not auth["isAuthenticated"]:
            return None
        login = auth.get("login")
        return (
            login
            if isinstance(login, str) and login.isascii() and login.replace("-", "").replace("_", "").isalnum()
            else ""
        )

    async def models(self) -> dict[str, dict]:
        """Use the same account catalog for the picker and the preflight, never a global cache."""
        result = {}
        for entry in (await self.request("models.list"))["models"]:
            mid = entry["id"]
            if not mid or mid == "auto" or (entry.get("policy") or {}).get("state") == "disabled":
                continue
            supports = entry.get("capabilities", {}).get("supports", {})
            result[mid] = {
                "id": mid,
                "name": entry.get("name") or mid,
                "vision": supports.get("vision") is True,
                "tools": False,
            }
        return result


def _event(msg: dict) -> tuple[str, dict]:
    if msg.get("method") != "session.event":
        return "", {}
    event = msg["params"]["event"]
    kind, data = event["type"], event["data"]
    if not isinstance(kind, str) or not isinstance(data, dict):
        raise ProviderError(_PROTOCOL_ERROR)
    if kind.startswith(("tool.", "permission.", "external_tool.", "subagent.")) or data.get("toolRequests"):
        raise ProviderError("Copilot tried to use a tool. Only Freefall can execute commands.")
    if kind == "session.error" or data.get("aborted"):
        raise ProviderError("Copilot could not finish the turn. Check the selected model and quota.")
    if event.get("agentId") or data.get("parentToolCallId"):
        return "", {}
    return kind, data


def _continuation(sent: str, message: str) -> str:
    """What a further message adds to the reply: nothing when it starts with a line
    already handed on (a repeat, which must not click twice), else all of it, on a
    new line."""
    lines = [line.strip() for line in message.splitlines() if line.strip()]
    if not lines or lines[0] in {line.strip() for line in sent.splitlines()}:
        return ""
    return message if not sent or sent.endswith("\n") else "\n" + message


@asynccontextmanager
async def _runtime(exe: str) -> AsyncIterator[tuple[_RPC, str]]:
    # Keep the CLI's own login, but not token overrides, custom providers or shell settings.
    env = child_env(exe)
    env.update(
        COPILOT_AUTO_UPDATE="false",
        COPILOT_DISABLE_LOGIN_SHELL_ENV="1",
        COPILOT_PLUGIN_DIR_ONLY="true",
        COPILOT_TELEMETRY_DISABLED="true",
        USE_TGREP="false",
    )
    with TemporaryDirectory(prefix="freefall-copilot-") as directory:
        env["COPILOT_PROVIDERS_CONFIG"] = os.path.join(directory, "providers.json")
        try:
            process = await asyncio.create_subprocess_exec(
                exe,
                "--headless",
                "--stdio",
                "--no-auto-update",
                "--log-level",
                "none",
                "--disable-builtin-mcps",
                "--no-custom-instructions",
                env=env,
                cwd=directory,
                start_new_session=True,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            try:
                yield _RPC(process), directory
            finally:
                # Includes cancellation, a closed generator and an unexpected permission request.
                with suppress(ProcessLookupError):
                    if hasattr(os, "killpg"):
                        os.killpg(process.pid, signal.SIGKILL)
                    else:
                        process.kill()
                await process.communicate()
        except TimeoutError:
            raise
        except (
            OSError,
            asyncio.IncompleteReadError,
            asyncio.LimitOverrunError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
        ):
            raise ProviderError(_PROTOCOL_ERROR) from None


async def status() -> str:
    exe = find_binary("copilot")
    if not exe:
        return "missing"
    try:
        async with asyncio.timeout(10), _runtime(exe) as (rpc, _):
            return "signed-in" if await rpc.account() is not None else "signed-out"
    except (ProviderError, TimeoutError):
        return "unknown"


async def model_choices() -> dict:
    """Only account name and display metadata cross the app boundary, never raw auth or diagnostics."""
    exe = find_binary("copilot")
    result = {"vendor": "github-copilot", "status": "missing", "login": "", "models": []}
    if not exe:
        return result
    result["status"] = "unknown"
    try:
        async with asyncio.timeout(15), _runtime(exe) as (rpc, _):
            login = await rpc.account()
            if login is None:
                result["status"] = "signed-out"
            else:
                result.update(status="catalog-error", login=login)
                result.update(status="signed-in", models=list((await rpc.models()).values()))
    except (ProviderError, TimeoutError):
        return result
    return result


class CopilotProvider:
    supports_images = True
    supports_audio_in = False

    def __init__(self, model: str):
        self.model = model
        self.name = f"github-copilot:{model}"

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        self.timing = StreamTiming()
        exe = find_binary("copilot")
        if not exe:
            raise ProviderError("Install GitHub Copilot CLI in a trusted folder and run copilot login.")
        try:
            async with _runtime(exe) as (rpc, directory):
                deadline = asyncio.get_running_loop().time() + 90
                async with asyncio.timeout_at(deadline):
                    if await rpc.account() is None:
                        raise ProviderError("Sign in to GitHub Copilot with copilot login.")
                    selected = (await rpc.models()).get(self.model)
                    if not selected:
                        raise ProviderError(
                            "Choose an available GitHub Copilot model ID in Settings > Models or run freefall models --provider github-copilot --vision."
                        )
                    if images and not selected["vision"]:
                        raise ProviderError("Choose a GitHub Copilot model that accepts screenshots.")
                    system = "\n\n".join(m.content for m in messages if m.role == "system")
                    prompt = "\n\n".join(f"[{m.role}]\n{m.content}" for m in messages if m.role != "system")
                    rpc.model = self.model
                    session = await rpc.request(
                        "session.create",
                        model=self.model,
                        allowedModels=[self.model],
                        streaming=True,
                        systemMessage={"mode": "replace", "content": system or "Answer the user directly."},
                        availableTools=[],
                        includedBuiltinAgents=[],
                        requestPermission=True,
                        mcpServers={},
                        enableConfigDiscovery=False,
                        enableFileHooks=False,
                        enableSkills=False,
                        enableHostGitOperations=False,
                        enableSessionStore=False,
                        enableSessionTelemetry=False,
                        infiniteSessions={"enabled": False},
                        configDir=directory,
                        workingDirectory=directory,
                    )
                    sid = session["sessionId"]
                    if not isinstance(sid, str) or not sid:
                        raise ProviderError(_PROTOCOL_ERROR)
                    if session["modelState"]["modelId"] != self.model:
                        raise ProviderError("Copilot did not select the requested model.")
                    await rpc.request("session.tools.initializeAndValidate", sessionId=sid)
                    metadata = await rpc.request("session.tools.getCurrentMetadata", sessionId=sid)
                    if metadata.get("tools") != []:
                        raise ProviderError("Could not verify that Copilot tools are disabled.")
                    self.timing.mark_headers()
                    await rpc.send(
                        "session.send",
                        sessionId=sid,
                        prompt=prompt,
                        attachments=[{"type": "blob", "mimeType": frame.mime, "data": frame.b64()} for frame in images],
                    )
                # The acknowledgement can follow the first events. The first message streams;
                # any later one is read whole. GPT models split a reply over several messages,
                # and also send the same lines again: see _continuation.
                first_id, sent = None, ""
                while True:
                    async with asyncio.timeout_at(deadline):
                        msg = await rpc.read()
                    kind, data = _event(msg)
                    if not kind or msg["params"]["sessionId"] != sid:
                        continue
                    if kind == "session.idle":
                        if first_id is None:
                            raise ProviderError("GitHub Copilot returned no text.")
                        return
                    if kind not in ("assistant.message_delta", "assistant.message"):
                        continue
                    whole = kind == "assistant.message"
                    text = data["content" if whole else "deltaContent"]
                    if not isinstance(text, str) or not isinstance(data["messageId"], str):
                        raise ProviderError(_PROTOCOL_ERROR)
                    if whole:
                        text = "" if data["messageId"] == first_id else _continuation(sent, text)
                    elif first_id not in (None, data["messageId"]):
                        continue
                    if text:
                        first_id = first_id or data["messageId"]
                        sent += text
                        self.timing.mark_token()
                        yield text
        except TimeoutError:
            raise ProviderError("GitHub Copilot timed out.") from None
        finally:
            self.timing.mark_done()


def create(model: str, config: Config) -> CopilotProvider:
    return CopilotProvider(model)
