"""Offline Copilot CLI peer. Deliberately sends text before the send acknowledgement."""

import json
import sys
import time


def write(**msg):
    body = json.dumps({"jsonrpc": "2.0", **msg}).encode()
    sys.stdout.buffer.write(f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
    sys.stdout.buffer.flush()


def event(kind, **data):
    write(method="session.event", params={"sessionId": "s", "event": {"type": kind, "data": data}})


def main(mode, log):
    model = {"id": "vision", "capabilities": {"supports": {"vision": mode != "text"}}}
    available = [model]
    if mode == "catalog":
        available += [
            dict(model, id="auto"),
            dict(model, id="off", policy={"state": "disabled"}),
            {"id": "text"},
            dict(model, id="vision-2", name="Vision Two"),
        ]
    responses = {
        "connect": {"protocolVersion": {"old": 2, "v4": 4}.get(mode, 3)},
        "auth.getStatus": {
            "isAuthenticated": mode != "signed-out",
            "login": "example_user",
            "statusMessage": "private detail",
        },
        "models.list": {"models": [] if mode == "missing-model" else available},
        "session.create": {"sessionId": "s", "modelState": {"modelId": "other" if mode == "switch" else "vision"}},
        "session.tools.initializeAndValidate": {},
        "session.tools.getCurrentMetadata": {"tools": ["shell"] if mode == "tools" else []},
    }
    source = sys.stdin.buffer
    while header := source.readline():
        size = int(header.split(b":")[1])
        assert source.readline() == b"\r\n"
        req = json.loads(source.read(size))
        with open(log, "a", encoding="utf-8") as out:
            print(json.dumps(req), file=out)
        if mode == "catalog-error" and req["method"] == "models.list":
            write(id=req["id"], error={"message": "private detail"})
            continue
        if req["method"] != "session.send":
            write(id=req["id"], result=responses[req["method"]])
            continue
        if mode == "permission":
            event("permission.requested")
        elif mode == "tool":
            event("tool.execution_start")
        elif mode == "error":
            write(id=req["id"], error={"message": "private detail"})
        elif mode == "malformed":
            print("Content-Length: invalid\r\n\r\n", end="", flush=True)
        elif mode == "request":
            write(id=42, method="userInput.request", params={})
        event("assistant.reasoning_delta", deltaContent="private detail")
        event("assistant.message_delta", messageId="a", deltaContent="open ")
        if mode == "hang":
            time.sleep(30)
        write(id=req["id"], result={"messageId": "u"})
        event("assistant.message_delta", messageId="a", deltaContent='"Safari"\n')
        if mode == "split":  # GPT models: the rest of the reply as another message
            event("assistant.message_delta", messageId="b", deltaContent="done")
        if mode == "repeat":  # GPT models: the same reply again, streamed and whole
            event("assistant.message_delta", messageId="b", deltaContent='open "Safari"\n')
        event("assistant.message", messageId="a", content='open "Safari"\n')
        if mode == "split":
            event("assistant.message", messageId="b", content="done\n")
        if mode == "repeat":
            event("assistant.message", messageId="b", content='open "Safari"\n')
        event("session.idle")


if __name__ == "__main__":
    main(*sys.argv[1:])
