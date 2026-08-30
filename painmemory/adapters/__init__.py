"""Host adapters: Claude Code hooks, universal exec wrapper, MCP server.

Submodules are imported lazily by the CLI/entry points — keeping this
package light avoids the runpy double-import warning for
``python -m painmemory.adapters.claude_code`` and unnecessary imports in
hook hot paths.
"""
