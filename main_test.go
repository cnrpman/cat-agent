package main

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
)

func TestParseDotenvLine(t *testing.T) {
	tests := []struct {
		name      string
		line      string
		wantKey   string
		wantValue string
		wantOK    bool
	}{
		{name: "blank", line: "  ", wantOK: false},
		{name: "comment", line: "# nope", wantOK: false},
		{name: "plain", line: "OPENAI_MODEL=gpt-5.5", wantKey: "OPENAI_MODEL", wantValue: "gpt-5.5", wantOK: true},
		{name: "export", line: "export OPENAI_REASONING_EFFORT=low", wantKey: "OPENAI_REASONING_EFFORT", wantValue: "low", wantOK: true},
		{name: "quoted", line: `OPENAI_API_KEY="sk-test value"`, wantKey: "OPENAI_API_KEY", wantValue: "sk-test value", wantOK: true},
		{name: "inline comment", line: "OPENAI_TEXT_VERBOSITY=low # local default", wantKey: "OPENAI_TEXT_VERBOSITY", wantValue: "low", wantOK: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			key, value, ok, err := parseDotenvLine(tt.line)
			if err != nil {
				t.Fatal(err)
			}
			if ok != tt.wantOK || key != tt.wantKey || value != tt.wantValue {
				t.Fatalf("parseDotenvLine() = (%q, %q, %v), want (%q, %q, %v)", key, value, ok, tt.wantKey, tt.wantValue, tt.wantOK)
			}
		})
	}
}

func TestLoadDotenvDoesNotOverrideExistingEnv(t *testing.T) {
	path := filepath.Join(t.TempDir(), ".env")
	if err := os.WriteFile(path, []byte("CAT_AGENT_TEST_KEEP=file\nCAT_AGENT_TEST_NEW=loaded\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("CAT_AGENT_TEST_KEEP", "process")
	t.Setenv("CAT_AGENT_TEST_NEW", "")
	if err := os.Unsetenv("CAT_AGENT_TEST_NEW"); err != nil {
		t.Fatal(err)
	}

	if err := loadDotenv(path, false); err != nil {
		t.Fatal(err)
	}
	if got := os.Getenv("CAT_AGENT_TEST_KEEP"); got != "process" {
		t.Fatalf("expected process env to win, got %q", got)
	}
	if got := os.Getenv("CAT_AGENT_TEST_NEW"); got != "loaded" {
		t.Fatalf("expected env file value, got %q", got)
	}
}

func TestEnvPathFromArgs(t *testing.T) {
	path, explicit, err := envPathFromArgs([]string{"-root", ".", "-env", "local.env", "task"})
	if err != nil {
		t.Fatal(err)
	}
	if path != "local.env" || !explicit {
		t.Fatalf("expected explicit local.env, got path=%q explicit=%v", path, explicit)
	}

	path, explicit, err = envPathFromArgs([]string{"task"})
	if err != nil {
		t.Fatal(err)
	}
	if path != ".env" || explicit {
		t.Fatalf("expected implicit .env, got path=%q explicit=%v", path, explicit)
	}
}

func TestDecodeKeys(t *testing.T) {
	keys, rest := decodeKeys([]byte("hi\r\x1b[A\x1b[D\x7f"))
	if len(rest) != 0 {
		t.Fatalf("unexpected pending bytes: %q", rest)
	}
	want := []keyKind{keyRune, keyRune, keyEnter, keyUp, keyLeft, keyBackspace}
	if len(keys) != len(want) {
		t.Fatalf("got %d keys, want %d: %#v", len(keys), len(want), keys)
	}
	for i, key := range keys {
		if key.kind != want[i] {
			t.Fatalf("key %d = %v, want %v", i, key.kind, want[i])
		}
	}
}

func TestWrapBlockKeepsPrefix(t *testing.T) {
	lines := wrapBlock("Agent: ", "hello world from a tiny terminal ui", 18)
	if len(lines) < 2 {
		t.Fatalf("expected wrapped lines, got %#v", lines)
	}
	if !strings.HasPrefix(lines[0], "Agent: ") {
		t.Fatalf("missing first prefix: %#v", lines)
	}
	if !strings.HasPrefix(lines[1], "       ") {
		t.Fatalf("missing continuation indent: %#v", lines)
	}
}

func TestTUIToolEventAlwaysDisplays(t *testing.T) {
	app := newTUI(&agent{}, "")
	err := app.handleEvent(context.Background(), tuiEvent{
		kind:     tuiEventTool,
		toolName: "fs_browse",
		toolArgs: `{"action":"list","path":"."}`,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(app.messages) != 1 {
		t.Fatalf("expected one tool message, got %d", len(app.messages))
	}
	if app.messages[0].role != "Tool" || !strings.Contains(app.messages[0].content, "fs_browse") {
		t.Fatalf("unexpected tool message: %#v", app.messages[0])
	}
}

func TestModelContextWindow(t *testing.T) {
	tests := map[string]int{
		"gpt-5.5":       200_000,
		"gpt-5.5-pro":   1_050_000,
		"gpt-5.4":       1_050_000,
		"gpt-5.4-mini":  400_000,
		"gpt-5-codex":   400_000,
		"unknown-model": 0,
	}
	for model, want := range tests {
		if got := modelContextWindow(model); got != want {
			t.Fatalf("modelContextWindow(%q) = %d, want %d", model, got, want)
		}
	}
}

func TestCompactHistoryDropsOldCompleteTurns(t *testing.T) {
	a := &agent{
		cfg: config{
			contextWindow:   100,
			compactAt:       0.80,
			compactTarget:   0.55,
			compactMinTurns: 2,
		},
		history: []any{
			testUser("u1"), testAssistant("a1"),
			testUser("u2"), testAssistant("a2"),
			testUser("u3"), testAssistant("a3"),
			testUser("u4"), testAssistant("a4"),
		},
	}

	info := a.compactHistory(90)
	if info == nil {
		t.Fatal("expected compaction")
	}
	if info.RemovedTurns == 0 || len(a.history) >= 8 {
		t.Fatalf("expected old turns removed, info=%+v len=%d", info, len(a.history))
	}
	if !isUserMessage(a.history[0]) {
		t.Fatalf("compacted history must start at a user turn, got %#v", a.history[0])
	}
	if userTurnCount(a.history) < 2 {
		t.Fatalf("expected at least two recent turns kept, got %#v", a.history)
	}
}

func TestToolboxRejectsPathTraversal(t *testing.T) {
	tb := newTestToolbox(t)

	result := tb.call(context.Background(), "fs_browse", `{"action":"read","path":"../outside.txt","max_bytes":100,"max_entries":10}`)
	if !strings.Contains(result, `"ok":false`) {
		t.Fatalf("expected path traversal to fail, got %s", result)
	}
}

func TestToolboxWriteBrowseRead(t *testing.T) {
	tb := newTestToolbox(t)

	write := tb.call(context.Background(), "fs_write", `{"path":"notes/hello.txt","content":"hello\n","append":false,"mkdirs":true}`)
	assertOK(t, write)

	appendResult := tb.call(context.Background(), "fs_write", `{"path":"notes/hello.txt","content":"world\n","append":true,"mkdirs":false}`)
	assertOK(t, appendResult)

	read := tb.call(context.Background(), "fs_browse", `{"action":"read","path":"notes/hello.txt","max_bytes":1000,"max_entries":10}`)
	assertOK(t, read)
	if !strings.Contains(read, "hello\\nworld\\n") {
		t.Fatalf("expected appended content, got %s", read)
	}

	list := tb.call(context.Background(), "fs_browse", `{"action":"list","path":"notes","max_bytes":1000,"max_entries":10}`)
	assertOK(t, list)
	if !strings.Contains(list, "hello.txt") {
		t.Fatalf("expected listed file, got %s", list)
	}
}

func TestShellExecCapturesOutputAndExitCode(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("shell command is POSIX-specific")
	}
	tb := newTestToolbox(t)

	result := tb.call(context.Background(), "shell_exec", `{"command":"printf hi && exit 7","workdir":".","timeout_ms":5000,"max_bytes":100}`)
	assertOK(t, result)
	if !strings.Contains(result, `"exit_code":7`) || !strings.Contains(result, `"output":"hi"`) {
		t.Fatalf("expected exit code and output, got %s", result)
	}
}

func TestShellExecTimeout(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("shell command is POSIX-specific")
	}
	tb := newTestToolbox(t)
	tb.shellTimeout = 100 * time.Millisecond

	result := tb.call(context.Background(), "shell_exec", `{"command":"sleep 2","workdir":".","timeout_ms":5000,"max_bytes":100}`)
	assertOK(t, result)
	if !strings.Contains(result, `"timed_out":true`) {
		t.Fatalf("expected timeout, got %s", result)
	}
}

func TestToolboxRejectsSymlinkEscape(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("symlink permissions vary on Windows")
	}
	tb := newTestToolbox(t)
	outside := t.TempDir()
	if err := os.WriteFile(filepath.Join(outside, "secret.txt"), []byte("secret"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(tb.root, "outside")); err != nil {
		t.Fatal(err)
	}

	result := tb.call(context.Background(), "fs_browse", `{"action":"read","path":"outside/secret.txt","max_bytes":100,"max_entries":10}`)
	if !strings.Contains(result, `"ok":false`) {
		t.Fatalf("expected symlink escape to fail, got %s", result)
	}
}

func newTestToolbox(t *testing.T) *toolbox {
	t.Helper()
	tb, err := newToolbox(t.TempDir(), 4096, time.Second)
	if err != nil {
		t.Fatal(err)
	}
	return tb
}

func assertOK(t *testing.T, raw string) {
	t.Helper()
	var parsed struct {
		OK bool `json:"ok"`
	}
	if err := json.Unmarshal([]byte(raw), &parsed); err != nil {
		t.Fatalf("invalid JSON %s: %v", raw, err)
	}
	if !parsed.OK {
		t.Fatalf("expected ok result, got %s", raw)
	}
}

func testUser(content string) map[string]any {
	return map[string]any{"role": "user", "content": content}
}

func testAssistant(content string) map[string]any {
	return map[string]any{
		"type": "message",
		"role": "assistant",
		"content": []any{
			map[string]any{"type": "output_text", "text": content},
		},
	}
}

func userTurnCount(history []any) int {
	return len(userTurnStarts(history))
}
