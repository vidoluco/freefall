"""Plan with the user's Antigravity plan (Google AI Pro or Ultra) through their
own Antigravity CLI, `agy acp`: the Agent Client Protocol over stdio
(JSON-RPC, one JSON object per line).

Same boundary as the ChatGPT plan provider (providers/chatgpt.py):

- Freefall never signs in for the user and never reads agy's credentials.
  `agy login` is the user's own step; agy keeps its tokens.
- One `agy acp` process per brain, started once and kept, so a turn pays
  only for the model (a fresh `agy -p` spends about 15 s starting up).
- Each turn is a new ACP session: the system text, the request and the
  screenshot go in one prompt, and the reply is read as plain command lines,
  like any text provider. Nothing is kept between turns.
- agy is an agent with tools of its own. Freefall uses it as a planner only:
  any tool call or permission request ends the turn with an error, and the
  turn is cancelled. Freefall's own safety gate still checks every line.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Sequence

from .. import accounts
from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec
from .chatgpt import ProcessTransport, Transport, child_env

THOUGHT_LEVELS = ("low", "medium", "high")
SIGN_IN_HINT = "Run `agy login` in Terminal and sign in with your Google account."
INSTALL_HINT = "Freefall could not find a trusted Antigravity CLI (agy). Install agy and run `agy login`."
PREAMBLE = (
    "You are the planner inside Freefall, an app that controls this Mac. Do not use any tool: "
    "no shell, no files, no web, no MCP. Reply only with Freefall command lines as plain text, "
    "following the instructions below.\n\n"
)
_DONE = object()


class AcpClient:
    """JSON-RPC client for `agy acp`. Session updates go to the session's queue."""

    def __init__(self, transport: Transport):
        self.t = transport
        self._next = 0
        self._pending: dict[int, asyncio.Future] = {}
        self._sessions: dict[str, asyncio.Queue] = {}
        self._reader: asyncio.Task | None = None
        self.closed = False
        self.loop = asyncio.get_running_loop()

    async def start(self) -> None:
        self._reader = asyncio.create_task(self._read_loop())
        await self.request(
            "initialize",
            {
                "protocolVersion": 1,
                "clientCapabilities": {"fs": {"readTextFile": False, "writeTextFile": False}, "terminal": False},
            },
            timeout=30,
        )

    async def _read_loop(self) -> None:
        try:
            while (msg := await self.t.recv()) is not None:
                params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
                if "method" in msg:
                    q = self._sessions.get(str(params.get("sessionId") or ""))
                    if q is not None:
                        q.put_nowait(msg)
                    elif "id" in msg:  # a request for no session we run
                        await self.reply(msg, error={"code": -32601, "message": "not supported by Freefall"})
                elif "id" in msg:
                    fut = self._pending.pop(msg["id"], None)
                    if fut and not fut.done():
                        fut.set_result(msg)
        except ProviderError:
            pass
        finally:
            self.closed = True
            gone = ProviderError("agy stopped" + (f": {self.t.stderr_tail()}" if self.t.stderr_tail() else ""))
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(gone)
            self._pending.clear()
            for q in self._sessions.values():
                q.put_nowait(None)

    async def request(self, method: str, params: dict, timeout: float = 60) -> Any:
        if self.closed:
            raise ProviderError("agy is not running")
        self._next += 1
        rid = self._next
        fut = asyncio.get_running_loop().create_future()
        self._pending[rid] = fut
        await self.t.send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        try:
            async with asyncio.timeout(timeout):
                msg = await fut
        except TimeoutError as exc:
            self._pending.pop(rid, None)
            raise ProviderError(f"agy did not answer {method} in {timeout:.0f} s") from exc
        if "error" in msg:
            err = msg["error"] if isinstance(msg["error"], dict) else {}
            raise ProviderError(f"agy {method} failed: {str(err.get('message') or 'error')[:200]}. {SIGN_IN_HINT}")
        return msg.get("result")

    async def notify(self, method: str, params: dict) -> None:
        try:
            await self.t.send({"jsonrpc": "2.0", "method": method, "params": params})
        except ProviderError:
            pass

    async def reply(self, request: dict, result: Any = None, error: dict | None = None) -> None:
        body: dict[str, Any] = {"jsonrpc": "2.0", "id": request["id"]}
        body.update({"error": error} if error is not None else {"result": result})
        try:
            await self.t.send(body)
        except ProviderError:
            pass

    def subscribe(self, session_id: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        self._sessions[session_id] = q
        if self.closed:
            q.put_nowait(None)
        return q

    def unsubscribe(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    async def close(self) -> None:
        self.closed = True
        await self.t.close()
        if self._reader:
            self._reader.cancel()


# One `agy acp` per command line, on the event loop that started it.
_CLIENTS: dict[tuple[str, ...], AcpClient] = {}
_LOCKS: dict[tuple[str, ...], tuple[asyncio.AbstractEventLoop, asyncio.Lock]] = {}


async def shared_client(
    argv: list[str], cwd: str | None, transport_factory: Callable[[list[str], str | None], Transport] | None = None
) -> AcpClient:
    loop = asyncio.get_running_loop()
    key = tuple(argv)
    if key not in _LOCKS or _LOCKS[key][0] is not loop:
        _LOCKS[key] = (loop, asyncio.Lock())
    async with _LOCKS[key][1]:
        client = _CLIENTS.get(key)
        if client is not None and not client.closed and client.loop is loop:
            return client
        if transport_factory is not None:
            transport = transport_factory(argv, cwd)
        else:
            transport = ProcessTransport(argv, cwd, env=child_env(argv[0]))
        if hasattr(transport, "start"):
            try:
                await transport.start()
            except ProviderError as exc:
                raise ProviderError(f"could not start agy. {INSTALL_HINT}") from exc
        client = AcpClient(transport)
        try:
            await client.start()
        except BaseException:
            await client.close()
            raise
        _CLIENTS[key] = client
        return client


async def close_all() -> None:
    """Stop every `agy acp` this process started (tests, shutdown)."""
    for key, client in list(_CLIENTS.items()):
        _CLIENTS.pop(key, None)
        await client.close()
    _LOCKS.clear()


def build_prompt(messages: Sequence[Message], images: Sequence[Frame]) -> list[dict]:
    """One ACP prompt: the text first, then each screenshot inline (never on disk)."""
    system = "\n\n".join(m.content for m in messages if m.role == "system" and m.content)
    convo = [m for m in messages if m.role != "system" and m.content]
    if len(convo) == 1:
        text = convo[0].content
    else:
        text = "\n\n".join(f"[{m.role}]\n{m.content}" for m in convo)
    blocks: list[dict] = [
        {
            "type": "text",
            "text": PREAMBLE + system + "\n\n" + (text or "Look at the screen and choose the next commands."),
        }
    ]
    blocks += [{"type": "image", "mimeType": "image/jpeg", "data": f.b64()} for f in images]
    return blocks


class AgyProvider:
    """Plans with the user's Antigravity plan through their own `agy acp`."""

    supports_images = True
    supports_audio_in = False
    coordinate_space = "norm1000"  # a Gemini model: the 0-1000 grid, as for gemini:

    def __init__(
        self,
        model: str = "",
        *,
        agy_bin: str | None = None,
        workdir: str | None = None,
        transport_factory: Callable[[list[str], str | None], Transport] | None = None,
        turn_timeout_s: float = 90.0,
    ):
        level = model.strip().lower() or "low"
        if level not in THOUGHT_LEVELS:
            raise ValueError(f"agy: takes a thinking level ({', '.join(THOUGHT_LEVELS)}), not {model!r}")
        self.level = level
        self.name = f"agy:{level}"
        self.agy_bin = agy_bin
        self.workdir = workdir
        self._factory = transport_factory
        self.turn_timeout_s = turn_timeout_s
        self.timing = StreamTiming()

    async def _client(self) -> AcpClient:
        if not self.agy_bin and self._factory is None:
            raise ProviderError(INSTALL_HINT)
        if self.workdir:
            Path(self.workdir).mkdir(mode=0o700, parents=True, exist_ok=True)
        return await shared_client([self.agy_bin or "agy", "acp"], self.workdir, self._factory)

    async def warm(self) -> None:
        """Start `agy acp` now, so the first request does not wait for it."""
        await self._client()

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        self.timing = StreamTiming()
        client = await self._client()
        session = await client.request("session/new", {"cwd": self.workdir or str(Path.home()), "mcpServers": []})
        sid = str((session or {}).get("sessionId") or "")
        if not sid:
            raise ProviderError("agy session/new returned no session id")
        await client.request(
            "session/set_config_option", {"sessionId": sid, "configId": "thought_level", "value": self.level}
        )
        queue = client.subscribe(sid)
        finished = False
        prompt = asyncio.ensure_future(
            client.request(
                "session/prompt",
                {"sessionId": sid, "prompt": build_prompt(messages, images)},
                timeout=self.turn_timeout_s,
            )
        )
        prompt.add_done_callback(lambda _: queue.put_nowait(_DONE))
        self.timing.mark_headers()
        try:
            while True:
                msg = await queue.get()
                if msg is _DONE:
                    result = prompt.result()  # raises the request's ProviderError, if any
                    finished = True
                    usage = (result or {}).get("usage") or {}
                    self.timing.input_tokens = usage.get("inputTokens", self.timing.input_tokens)
                    self.timing.output_tokens = usage.get("outputTokens", self.timing.output_tokens)
                    if (result or {}).get("stopReason") not in (None, "end_turn", "max_tokens"):
                        raise ProviderError(f"agy ended the turn: {result.get('stopReason')}")
                    break
                if msg is None:
                    raise ProviderError("agy stopped mid-turn")
                if "id" in msg:  # agy asks for something (a permission): never granted
                    await client.reply(msg, {"outcome": {"outcome": "cancelled"}})
                    raise ProviderError("agy asked to use a tool, which Freefall does not allow; the step was stopped")
                update = (msg.get("params") or {}).get("update") or {}
                kind = update.get("sessionUpdate")
                if kind in ("tool_call", "tool_call_update"):
                    raise ProviderError("agy started a tool call, which Freefall does not allow; the step was stopped")
                if kind == "agent_message_chunk":
                    content = update.get("content") or {}
                    text = content.get("text") if content.get("type") == "text" else None
                    if text:
                        self.timing.mark_token()
                        yield text
        finally:
            client.unsubscribe(sid)
            if not finished:
                prompt.cancel()
                if not client.closed:
                    await client.notify("session/cancel", {"sessionId": sid})
            self.timing.mark_done()


def create(model: str, config: Any) -> AgyProvider:
    data_dir = Path(getattr(config, "data_dir", "") or Path.home() / ".freefall").expanduser()
    agent = next(c for c in accounts.CLIS if c.id == "antigravity")
    return AgyProvider(model, agy_bin=accounts.find(agent), workdir=str(data_dir / "agy-workdir"))
