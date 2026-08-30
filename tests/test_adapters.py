"""Adapters: exec runner, Claude Code hooks, MCP server, CLI."""

import io
import json

import pytest

from painmemory.embedder import NgramEmbedder
from painmemory.types import Observation

NPM_SEED = "npm run build fails: npm ERR! missing script build stale cache"


# --------------------------------------------------------------------- #
# exec runner
# --------------------------------------------------------------------- #


def test_exec_propagates_exit_code(store, monkeypatch):
    monkeypatch.setenv("PAIN_MEMORY_EMBED_BACKEND", "ngram")
    from painmemory.adapters.exec_runner import run_command

    code = run_command(["python", "-c", "import sys; sys.exit(3)"])
    assert code == 3


def test_exec_success_code_zero(store, monkeypatch):
    monkeypatch.setenv("PAIN_MEMORY_EMBED_BACKEND", "ngram")
    from painmemory.adapters.exec_runner import run_command

    assert run_command(["python", "-c", "print('ok')"]) == 0


def test_exec_injects_matching_memory(engine, capsys, monkeypatch):
    monkeypatch.setenv("PAIN_MEMORY_EMBED_BACKEND", "ngram")
    from painmemory.adapters.exec_runner import run_command

    engine.add_verified_chain(NPM_SEED, "clear cache")
    monkeypatch.setattr("painmemory.adapters.exec_runner.open_engine", lambda: engine)

    code = run_command(["python", "-c", "import sys; sys.stderr.write('npm ERR! missing script'); sys.exit(1)"])
    captured = capsys.readouterr()
    assert code == 1
    assert "Past pain" in captured.err, "injection must go to stderr, not stdout"
    assert captured.out.strip() == ""


# --------------------------------------------------------------------- #
# Claude Code adapter
# --------------------------------------------------------------------- #


def test_observation_from_hook_parsing():
    from painmemory.adapters.claude_code import observation_from_hook

    payload = {
        "tool_name": "Bash",
        "tool_input": {"command": "npm run build", "description": "build"},
        "tool_response": {"exitCode": 1, "stdout": "", "stderr": "npm ERR! missing script"},
    }
    obs = observation_from_hook(payload)
    assert obs.tool == "Bash"
    assert obs.command == "npm run build"
    assert obs.exit_code == 1
    assert "npm ERR!" in obs.stderr


def test_hook_posttooluse_injects(engine, capsys, monkeypatch):
    from painmemory.adapters import claude_code as cc

    engine.add_verified_chain(NPM_SEED, "clear cache")
    monkeypatch.setattr("painmemory.adapters.claude_code.open_engine", lambda: engine)

    payload = json.dumps({
        "tool_name": "Bash",
        "tool_input": {"command": "npm run build"},
        "tool_response": {"exitCode": 1, "stderr": "npm ERR! missing script"},
    })
    monkeypatch.setattr("sys.stdin", io.StringIO(payload))
    cc.hook_posttooluse()
    out = capsys.readouterr().out
    envelope = json.loads(out)  # Claude Code 2.x contract
    ctx = envelope["hookSpecificOutput"]["additionalContext"]
    assert "Past pain" in ctx
    assert envelope["hookSpecificOutput"]["hookEventName"] == "PostToolUse"


def test_hook_skips_noise_tools(engine, capsys, monkeypatch):
    from painmemory.adapters import claude_code as cc

    engine.add_verified_chain(NPM_SEED, "clear cache")
    monkeypatch.setattr("painmemory.adapters.claude_code.open_engine", lambda: engine)

    payload = json.dumps({
        "tool_name": "Grep",
        "tool_input": {"pattern": "npm"},
        "tool_response": {"stdout": "npm ERR!"},
    })
    monkeypatch.setattr("sys.stdin", io.StringIO(payload))
    cc.hook_posttooluse()
    assert capsys.readouterr().out == ""


# --------------------------------------------------------------------- #
# MCP server
# --------------------------------------------------------------------- #


@pytest.fixture()
def server(engine, monkeypatch):
    monkeypatch.setenv("PAIN_MEMORY_EMBED_BACKEND", "ngram")
    from painmemory.adapters.mcp_server import PainMemoryServer

    s = PainMemoryServer()
    monkeypatch.setattr(s, "engine_for", lambda cwd=None: engine)
    return s


def test_mcp_initialize(server):
    reply = server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                           "params": {"protocolVersion": "2024-11-05"}})
    assert reply["result"]["serverInfo"]["name"] == "pain-memory"
    assert "tools" in reply["result"]["capabilities"]


def test_mcp_tools_list(server):
    reply = server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = [t["name"] for t in reply["result"]["tools"]]
    assert {"pain_check", "pain_retrieve", "pain_report", "pain_stats"} <= set(names)


def test_mcp_call_roundtrip(server, capsys):
    engine = server.engine_for(None)
    engine.embedder = NgramEmbedder()
    engine.add_verified_chain(NPM_SEED, "clear cache")

    call = {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {"name": "pain_check", "arguments": {
                "tool": "Bash", "command": "npm run build",
                "output": "", "exit_code": 1, "stderr": "npm ERR! missing script"}}}
    reply = server.handle(call)
    text = reply["result"]["content"][0]["text"]
    assert "Past pain" in text

    # stats / add / list / forget
    reply = server.handle({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                           "params": {"name": "pain_add", "arguments": {
                               "summary": "s", "workaround": "w"}}})
    assert "Added" in reply["result"]["content"][0]["text"]

    reply = server.handle({"jsonrpc": "2.0", "id": 5, "method": "tools/call",
                           "params": {"name": "pain_list", "arguments": {}}})
    assert "chain_" in reply["result"]["content"][0]["text"]

    reply = server.handle({"jsonrpc": "2.0", "id": 6, "method": "tools/call",
                           "params": {"name": "pain_forget", "arguments": {"chain_id": "chain_101"}}})
    assert "Forgot" in reply["result"]["content"][0]["text"]


def test_mcp_unknown_method(server):
    reply = server.handle({"jsonrpc": "2.0", "id": 9, "method": "resources/list"})
    assert reply["error"]["code"] == -32601


def test_mcp_notification_gets_no_reply(server):
    assert server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None


# --------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------- #


def test_cli_init_list_stats(engine, capsys, monkeypatch):
    from painmemory.cli import main

    engine.add_verified_chain(NPM_SEED, "clear cache")
    monkeypatch.setattr("painmemory.cli.open_engine", lambda: engine)

    assert main(["list"]) == 0
    assert "chain_" in capsys.readouterr().out

    assert main(["stats"]) == 0
    out = capsys.readouterr().out
    assert json.loads(out)["chains"] == 1


def test_cli_add_and_forget(engine, capsys, monkeypatch):
    from painmemory.cli import main

    monkeypatch.setattr("painmemory.cli.open_engine", lambda: engine)
    assert main(["add", "cache makes build fail", "clear cache", "--tags", "npm"]) == 0
    assert "Added" in capsys.readouterr().out
    assert main(["forget", "chain_100"]) == 0
    assert "Forgot" in capsys.readouterr().out
    assert main(["forget", "chain_100"]) == 1


def test_cli_forget_unknown_is_error(engine, capsys, monkeypatch):
    from painmemory.cli import main

    monkeypatch.setattr("painmemory.cli.open_engine", lambda: engine)
    assert main(["forget", "nope"]) == 1
