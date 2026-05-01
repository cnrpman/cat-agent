# cat-agent

A tiny terminal UI agent that talks directly to the OpenAI Responses API and exposes three local function tools:

- `fs_browse`: list, read, and stat files under a workspace root.
- `fs_write`: write or append UTF-8 files under the workspace root.
- `shell_exec`: run a timed shell command inside the workspace root.

The implementation uses only the Go standard library. Tool calls follow the Responses API loop: send tool schemas, receive `function_call` items, execute local code, append `function_call_output`, and replay returned assistant items for stateless conversation state.

## Run

```sh
cp .env.example .env
# edit .env and set OPENAI_API_KEY
go run . -root /path/to/workspace
```

The agent loads `.env` automatically before reading `OPENAI_*` settings. Existing process environment variables win over `.env`, so `OPENAI_MODEL=... go run .` still works. Use `-env other.env` to load a different file.

The app opens in a full-screen TUI and keeps one multi-turn conversation in memory. Tool calls are shown inline in the transcript before the final assistant message. The status bar shows the latest reported context tokens, model context window, and session token total; after truncation, context tokens are marked with `~` because they are estimated until the next API response reports exact usage. Extra positional text is treated as an editable draft in the input box, not executed as a one-shot command.

Controls:

- `Enter`: send the current message.
- `Ctrl+C` or `Ctrl+D`: quit.
- `Left` / `Right`: move inside the input.
- `Up` / `Down` / `PageUp` / `PageDown`: scroll the transcript.
- `Ctrl+U` / `Ctrl+K`: clear before or after the cursor.

Draft mode:

```sh
go run . -root . "inspect this repo and run tests"
```

Useful options:

```sh
go run . \
  -env .env \
  -model gpt-5.5 \
  -reasoning low \
  -verbosity low \
  -max-steps 100 \
  -context-window 200000 \
  -compact-at 0.8 \
  -shell-timeout 30s \
  -max-tool-bytes 24000
```

Defaults are intentionally small except for agent loop budget: `gpt-5.4-mini`, `reasoning=low`, `verbosity=low`, `store=false`, `max-steps=100`, and a 30s shell timeout. Context windows are inferred for common GPT-5.x models, with `gpt-5.5` capped locally at 200K by default; all can be overridden with `OPENAI_CONTEXT_WINDOW` or `-context-window`.

When the latest API-reported input tokens cross `compact-at * context-window`, the agent truncates the oldest complete conversation turns while keeping recent turns intact. This is intentionally simple truncation for now, not summarization.

## Safety model

- File tools are scoped to `-root`.
- Path traversal and symlink escapes outside `-root` are rejected.
- Shell commands run with the selected working directory under `-root`.
- Shell output is capped and commands are killed on timeout.
- No dependencies, no plugin runtime, no server state.

## Test

```sh
go test ./...
```
