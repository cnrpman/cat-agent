package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
	"time"
	"unicode/utf8"
)

type tuiApp struct {
	agent  *agent
	draft  []rune
	cursor int

	messages []chatMessage
	status   string
	busy     bool
	spinner  int
	scroll   int
	stats    tokenStats

	events chan tuiEvent
	in     *os.File
	out    *os.File
}

type chatMessage struct {
	role    string
	content string
}

type tuiEvent struct {
	kind tuiEventKind
	key  keyEvent

	text   string
	err    error
	result turnResult

	toolName string
	toolArgs string
}

type tuiEventKind int

const (
	tuiEventKey tuiEventKind = iota
	tuiEventResult
	tuiEventTool
	tuiEventTick
	tuiEventReadError
)

type keyEvent struct {
	kind keyKind
	r    rune
}

type keyKind int

const (
	keyRune keyKind = iota
	keyEnter
	keyBackspace
	keyDelete
	keyLeft
	keyRight
	keyUp
	keyDown
	keyPageUp
	keyPageDown
	keyHome
	keyEnd
	keyCtrlC
	keyCtrlD
	keyCtrlL
	keyCtrlU
	keyCtrlK
)

func newTUI(a *agent, draft string) *tuiApp {
	return &tuiApp{
		agent:  a,
		draft:  []rune(draft),
		cursor: len([]rune(draft)),
		status: "ready",
		stats:  a.stats,
		events: make(chan tuiEvent, 128),
		in:     os.Stdin,
		out:    os.Stdout,
	}
}

func (t *tuiApp) run(parent context.Context) error {
	raw, err := enableRaw(t.in)
	if err != nil {
		return err
	}
	defer raw.restore()

	ctx, cancel := context.WithCancel(parent)
	defer cancel()

	oldToolLog := t.agent.toolLog
	t.agent.toolLog = func(name, args string) {
		t.sendEvent(tuiEvent{kind: tuiEventTool, toolName: name, toolArgs: args})
	}
	defer func() { t.agent.toolLog = oldToolLog }()

	if _, err := io.WriteString(t.out, "\x1b[?1049h\x1b[?25l\x1b[?7l"); err != nil {
		return err
	}
	defer io.WriteString(t.out, "\x1b[?7h\x1b[?25h\x1b[?1049l")

	go t.readInput(ctx)
	ticker := time.NewTicker(750 * time.Millisecond)
	defer ticker.Stop()

	if err := t.render(); err != nil {
		return err
	}

	for {
		select {
		case event := <-t.events:
			if err := t.handleEvent(ctx, event); err != nil {
				return err
			}
			if err := t.render(); err != nil {
				return err
			}
		case <-ticker.C:
			t.spinner++
			if err := t.render(); err != nil {
				return err
			}
		case <-ctx.Done():
			return ctx.Err()
		}
	}
}

func (t *tuiApp) readInput(ctx context.Context) {
	var pending []byte
	buf := make([]byte, 128)
	for {
		n, err := t.in.Read(buf)
		if n > 0 {
			keys, rest := decodeKeys(append(pending, buf[:n]...))
			pending = rest
			for _, key := range keys {
				t.sendEvent(tuiEvent{kind: tuiEventKey, key: key})
			}
		}
		if err != nil {
			if !errors.Is(err, os.ErrClosed) && ctx.Err() == nil {
				t.sendEvent(tuiEvent{kind: tuiEventReadError, err: err})
			}
			return
		}
	}
}

func (t *tuiApp) sendEvent(event tuiEvent) {
	select {
	case t.events <- event:
	default:
	}
}

func (t *tuiApp) handleEvent(ctx context.Context, event tuiEvent) error {
	switch event.kind {
	case tuiEventKey:
		return t.handleKey(ctx, event.key)
	case tuiEventResult:
		t.busy = false
		t.stats = event.result.Stats
		if event.err != nil {
			t.status = "error"
			t.messages = append(t.messages, chatMessage{role: "Error", content: event.err.Error()})
		} else {
			t.status = "ready"
			if event.result.Compaction != nil {
				t.messages = append(t.messages, chatMessage{role: "Context", content: formatCompaction(*event.result.Compaction)})
			}
			t.messages = append(t.messages, chatMessage{role: "Agent", content: event.result.Text})
		}
		t.scroll = 0
	case tuiEventTool:
		t.messages = append(t.messages, chatMessage{
			role:    "Tool",
			content: fmt.Sprintf("%s %s", event.toolName, compact(event.toolArgs, 600)),
		})
		t.scroll = 0
	case tuiEventReadError:
		return event.err
	case tuiEventTick:
		t.spinner++
	}
	return nil
}

func (t *tuiApp) handleKey(ctx context.Context, key keyEvent) error {
	switch key.kind {
	case keyCtrlC, keyCtrlD:
		return io.EOF
	case keyCtrlL:
		return nil
	case keyEnter:
		return t.submit(ctx)
	case keyBackspace:
		if t.cursor > 0 {
			t.draft = append(t.draft[:t.cursor-1], t.draft[t.cursor:]...)
			t.cursor--
		}
	case keyDelete:
		if t.cursor < len(t.draft) {
			t.draft = append(t.draft[:t.cursor], t.draft[t.cursor+1:]...)
		}
	case keyLeft:
		if t.cursor > 0 {
			t.cursor--
		}
	case keyRight:
		if t.cursor < len(t.draft) {
			t.cursor++
		}
	case keyHome:
		t.cursor = 0
	case keyEnd:
		t.cursor = len(t.draft)
	case keyCtrlU:
		t.draft = t.draft[t.cursor:]
		t.cursor = 0
	case keyCtrlK:
		t.draft = t.draft[:t.cursor]
	case keyUp:
		t.scroll += 3
	case keyDown:
		t.scroll -= 3
		if t.scroll < 0 {
			t.scroll = 0
		}
	case keyPageUp:
		t.scroll += 12
	case keyPageDown:
		t.scroll -= 12
		if t.scroll < 0 {
			t.scroll = 0
		}
	case keyRune:
		if key.r == '\t' {
			t.insertRunes([]rune("    "))
		} else if key.r >= 32 {
			t.insertRunes([]rune{key.r})
		}
	}
	return nil
}

func (t *tuiApp) submit(ctx context.Context) error {
	prompt := strings.TrimSpace(string(t.draft))
	if prompt == "" || t.busy {
		return nil
	}
	if prompt == "/exit" || prompt == "/quit" {
		return io.EOF
	}
	t.messages = append(t.messages, chatMessage{role: "You", content: prompt})
	t.draft = nil
	t.cursor = 0
	t.busy = true
	t.status = "thinking"
	t.scroll = 0

	go func() {
		result, err := t.agent.runTurn(ctx, prompt)
		t.sendEvent(tuiEvent{kind: tuiEventResult, result: result, err: err})
	}()
	return nil
}

func (t *tuiApp) insertRunes(runes []rune) {
	if len(runes) == 0 {
		return
	}
	next := make([]rune, 0, len(t.draft)+len(runes))
	next = append(next, t.draft[:t.cursor]...)
	next = append(next, runes...)
	next = append(next, t.draft[t.cursor:]...)
	t.draft = next
	t.cursor += len(runes)
}

func (t *tuiApp) render() error {
	width, height := terminalSize(t.out)
	if width < 40 {
		width = 40
	}
	if height < 10 {
		height = 10
	}

	header := t.header(width)
	transcriptHeight := height - 3
	lines := t.transcriptLines(width)
	if t.scroll > len(lines) {
		t.scroll = len(lines)
	}
	start := len(lines) - transcriptHeight - t.scroll
	if start < 0 {
		start = 0
	}
	end := start + transcriptHeight
	if end > len(lines) {
		end = len(lines)
	}

	var b strings.Builder
	b.Grow(width * height)
	b.WriteString("\x1b[?25l\x1b[H")
	b.WriteString("\x1b[7m")
	b.WriteString(fit(header, width))
	b.WriteString("\x1b[0m")

	for row := 0; row < transcriptHeight; row++ {
		b.WriteString("\r\n\x1b[2K")
		idx := start + row
		if idx >= 0 && idx < end {
			b.WriteString(fit(lines[idx], width))
		}
	}

	inputText, cursorCol := t.inputView(width - 2)
	b.WriteString("\r\n\x1b[2K")
	b.WriteString("> ")
	b.WriteString(inputText)

	footer := "Enter send  Ctrl+C/Ctrl+D quit  Up/Down scroll  Left/Right edit"
	if t.busy {
		footer = "Waiting for model response; you can keep editing the next draft"
	}
	b.WriteString("\r\n\x1b[2K")
	b.WriteString("\x1b[2m")
	b.WriteString(fit(footer, width))
	b.WriteString("\x1b[0m")

	cursorRow := height - 1
	cursorColumn := 3 + cursorCol
	if cursorColumn > width {
		cursorColumn = width
	}
	b.WriteString(fmt.Sprintf("\x1b[%d;%dH\x1b[?25h", cursorRow, cursorColumn))

	_, err := io.WriteString(t.out, b.String())
	return err
}

func (t *tuiApp) header(width int) string {
	state := t.status
	if t.busy {
		state = "thinking " + string([]rune{'-', '\\', '|', '/'}[t.spinner%4])
	}
	if t.scroll > 0 {
		state = fmt.Sprintf("%s  scroll=%d", state, t.scroll)
	}
	return fmt.Sprintf(
		" cat-agent  model=%s  ctx=%s  total=%s  root=%s  %s",
		t.agent.cfg.model,
		formatContextTokens(t.stats),
		formatTokenCount(t.stats.SessionTokens),
		compact(t.agent.tools.root, width/3),
		state,
	)
}

func (t *tuiApp) transcriptLines(width int) []string {
	if len(t.messages) == 0 {
		return wrapBlock("System: ", "Ready. Type a message and press Enter.", width)
	}
	var lines []string
	for _, msg := range t.messages {
		prefix := msg.role + ": "
		lines = append(lines, wrapBlock(prefix, safeTerminalText(msg.content), width)...)
		lines = append(lines, "")
	}
	if len(lines) > 0 {
		lines = lines[:len(lines)-1]
	}
	return lines
}

func (t *tuiApp) inputView(width int) (string, int) {
	if width < 1 {
		return "", 0
	}
	start := t.cursor
	beforeWidth := 0
	for start > 0 {
		w := runeWidth(t.draft[start-1])
		if beforeWidth+w > width-1 {
			break
		}
		beforeWidth += w
		start--
	}

	end := t.cursor
	totalWidth := beforeWidth
	for end < len(t.draft) {
		w := runeWidth(t.draft[end])
		if totalWidth+w > width {
			break
		}
		totalWidth += w
		end++
	}
	view := string(t.draft[start:end])
	view = safeTerminalText(view)
	return fit(view, width), displayWidth(string(t.draft[start:t.cursor]))
}

func decodeKeys(data []byte) ([]keyEvent, []byte) {
	var keys []keyEvent
	for len(data) > 0 {
		switch data[0] {
		case 0x03:
			keys = append(keys, keyEvent{kind: keyCtrlC})
			data = data[1:]
		case 0x04:
			keys = append(keys, keyEvent{kind: keyCtrlD})
			data = data[1:]
		case 0x0c:
			keys = append(keys, keyEvent{kind: keyCtrlL})
			data = data[1:]
		case 0x15:
			keys = append(keys, keyEvent{kind: keyCtrlU})
			data = data[1:]
		case 0x0b:
			keys = append(keys, keyEvent{kind: keyCtrlK})
			data = data[1:]
		case '\r', '\n':
			keys = append(keys, keyEvent{kind: keyEnter})
			data = data[1:]
		case 0x7f, 0x08:
			keys = append(keys, keyEvent{kind: keyBackspace})
			data = data[1:]
		case 0x1b:
			key, used, ok := decodeEscapeKey(data)
			if !ok {
				return keys, data
			}
			if used > 0 {
				keys = append(keys, key)
				data = data[used:]
			} else {
				data = data[1:]
			}
		default:
			r, size := utf8.DecodeRune(data)
			if r == utf8.RuneError && size == 1 && !utf8.FullRune(data) {
				return keys, data
			}
			keys = append(keys, keyEvent{kind: keyRune, r: r})
			data = data[size:]
		}
	}
	return keys, nil
}

func decodeEscapeKey(data []byte) (keyEvent, int, bool) {
	if len(data) < 3 {
		return keyEvent{}, 0, false
	}
	if data[1] != '[' {
		return keyEvent{}, 1, true
	}
	switch data[2] {
	case 'A':
		return keyEvent{kind: keyUp}, 3, true
	case 'B':
		return keyEvent{kind: keyDown}, 3, true
	case 'C':
		return keyEvent{kind: keyRight}, 3, true
	case 'D':
		return keyEvent{kind: keyLeft}, 3, true
	case 'H':
		return keyEvent{kind: keyHome}, 3, true
	case 'F':
		return keyEvent{kind: keyEnd}, 3, true
	}
	end := 2
	for end < len(data) && data[end] != '~' {
		end++
	}
	if end >= len(data) {
		return keyEvent{}, 0, false
	}
	code := string(data[2:end])
	switch code {
	case "1", "7":
		return keyEvent{kind: keyHome}, end + 1, true
	case "3":
		return keyEvent{kind: keyDelete}, end + 1, true
	case "4", "8":
		return keyEvent{kind: keyEnd}, end + 1, true
	case "5":
		return keyEvent{kind: keyPageUp}, end + 1, true
	case "6":
		return keyEvent{kind: keyPageDown}, end + 1, true
	default:
		return keyEvent{}, end + 1, true
	}
}

func wrapBlock(prefix, text string, width int) []string {
	if width < 10 {
		width = 10
	}
	indent := strings.Repeat(" ", displayWidth(prefix))
	var out []string
	for _, para := range strings.Split(text, "\n") {
		if para == "" {
			out = append(out, prefix)
			continue
		}
		currentPrefix := prefix
		for len(para) > 0 {
			line, rest := takeDisplayWidth(para, width-displayWidth(currentPrefix))
			out = append(out, currentPrefix+line)
			para = strings.TrimLeft(rest, " ")
			currentPrefix = indent
		}
	}
	return out
}

func takeDisplayWidth(text string, width int) (string, string) {
	if width < 1 {
		width = 1
	}
	used := 0
	lastSpace := -1
	for idx, r := range text {
		w := runeWidth(r)
		if used+w > width {
			if lastSpace > 0 {
				return text[:lastSpace], text[lastSpace+1:]
			}
			if idx == 0 {
				_, size := utf8.DecodeRuneInString(text)
				return text[:size], text[size:]
			}
			return text[:idx], text[idx:]
		}
		used += w
		if r == ' ' {
			lastSpace = idx
		}
	}
	return text, ""
}

func fit(text string, width int) string {
	if width < 1 {
		return ""
	}
	if displayWidth(text) <= width {
		return text + strings.Repeat(" ", width-displayWidth(text))
	}
	line, _ := takeDisplayWidth(text, width)
	return line
}

func displayWidth(text string) int {
	width := 0
	for _, r := range text {
		width += runeWidth(r)
	}
	return width
}

func runeWidth(r rune) int {
	switch {
	case r == '\t':
		return 4
	case r < 32 || r == 0x7f:
		return 0
	case r >= 0x1100 && (r <= 0x115f ||
		r == 0x2329 || r == 0x232a ||
		r >= 0x2e80 && r <= 0xa4cf ||
		r >= 0xac00 && r <= 0xd7a3 ||
		r >= 0xf900 && r <= 0xfaff ||
		r >= 0xfe10 && r <= 0xfe19 ||
		r >= 0xfe30 && r <= 0xfe6f ||
		r >= 0xff00 && r <= 0xff60 ||
		r >= 0xffe0 && r <= 0xffe6):
		return 2
	default:
		return 1
	}
}

func safeTerminalText(text string) string {
	var b strings.Builder
	for _, r := range text {
		switch {
		case r == '\n':
			b.WriteRune('\n')
		case r == '\t':
			b.WriteString("    ")
		case r == '\x1b':
			b.WriteString("^[")
		case r < 32 || r == 0x7f:
			b.WriteRune('?')
		default:
			b.WriteRune(r)
		}
	}
	return b.String()
}

func compact(text string, max int) string {
	text = safeTerminalText(strings.ReplaceAll(text, "\n", " "))
	if max < 4 || displayWidth(text) <= max {
		return text
	}
	line, _ := takeDisplayWidth(text, max-3)
	return line + "..."
}

func formatContextTokens(stats tokenStats) string {
	prefix := ""
	if stats.ContextEstimated {
		prefix = "~"
	}
	if stats.ContextWindow <= 0 {
		if stats.ContextTokens <= 0 {
			return "?/?"
		}
		return prefix + formatTokenCount(stats.ContextTokens) + "/?"
	}
	if stats.ContextTokens <= 0 {
		return "?/" + formatTokenCount(stats.ContextWindow)
	}
	percent := float64(stats.ContextTokens) / float64(stats.ContextWindow) * 100
	return fmt.Sprintf("%s%s/%s %.1f%%", prefix, formatTokenCount(stats.ContextTokens), formatTokenCount(stats.ContextWindow), percent)
}

func formatTokenCount(tokens int) string {
	switch {
	case tokens >= 1_000_000:
		return fmt.Sprintf("%.2fM", float64(tokens)/1_000_000)
	case tokens >= 10_000:
		return fmt.Sprintf("%.1fk", float64(tokens)/1_000)
	case tokens >= 1_000:
		return fmt.Sprintf("%.2fk", float64(tokens)/1_000)
	case tokens > 0:
		return fmt.Sprintf("%d", tokens)
	default:
		return "0"
	}
}

func formatCompaction(info compactionInfo) string {
	return fmt.Sprintf(
		"truncated %d old turns (%d items); context was %s tokens, retained approx %s tokens across %d recent turns",
		info.RemovedTurns,
		info.RemovedItems,
		formatTokenCount(info.BeforeTokens),
		formatTokenCount(info.AfterTokens),
		info.KeptTurns,
	)
}
