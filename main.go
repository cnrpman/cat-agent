package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"
)

const (
	defaultBaseURL      = "https://api.openai.com/v1"
	defaultModel        = "gpt-5.4-mini"
	defaultMaxToolBytes = 24_000
	defaultMaxEntries   = 200
	defaultMaxSteps     = 100
	defaultHTTPTimeout  = 90 * time.Second
	defaultShellTimeout = 30 * time.Second
	maxShellTimeout     = 2 * time.Minute

	defaultCompactAt       = 0.80
	defaultCompactTarget   = 0.55
	defaultCompactMinTurns = 4
)

const defaultInstructions = `You are a lightweight local agent with three tools: browse files, write files, and execute shell commands.
Work only inside the configured workspace root. Inspect before editing. Use shell_exec for verification when it materially proves the result.
Keep answers concise: say what you did, what you verified, and any remaining risk.`

type config struct {
	apiKey          string
	baseURL         string
	model           string
	reasoning       string
	verbosity       string
	envPath         string
	root            string
	maxSteps        int
	maxToolBytes    int
	contextWindow   int
	compactAt       float64
	compactTarget   float64
	compactMinTurns int
	shellTimeout    time.Duration
	httpTimeout     time.Duration
	instructions    string
	verboseTools    bool
	parallelTools   bool
}

type agent struct {
	cfg     config
	client  *openAIClient
	tools   *toolbox
	history []any
	toolLog func(name, args string)
	stats   tokenStats
}

type openAIClient struct {
	endpoint   string
	apiKey     string
	httpClient *http.Client
}

type responseRequest struct {
	Model             string           `json:"model"`
	Instructions      string           `json:"instructions,omitempty"`
	Input             []any            `json:"input"`
	Tools             []toolDefinition `json:"tools,omitempty"`
	Store             bool             `json:"store"`
	ParallelToolCalls bool             `json:"parallel_tool_calls"`
	Reasoning         *reasoningConfig `json:"reasoning,omitempty"`
	Text              *textConfig      `json:"text,omitempty"`
}

type reasoningConfig struct {
	Effort string `json:"effort,omitempty"`
}

type textConfig struct {
	Verbosity string `json:"verbosity,omitempty"`
}

type responsePayload struct {
	ID     string            `json:"id"`
	Status string            `json:"status"`
	Output []json.RawMessage `json:"output"`
	Usage  *responseUsage    `json:"usage,omitempty"`
	Error  *apiError         `json:"error,omitempty"`
}

type responseUsage struct {
	InputTokens         int                 `json:"input_tokens"`
	OutputTokens        int                 `json:"output_tokens"`
	TotalTokens         int                 `json:"total_tokens"`
	InputTokensDetails  *inputTokenDetails  `json:"input_tokens_details,omitempty"`
	OutputTokensDetails *outputTokenDetails `json:"output_tokens_details,omitempty"`
}

type inputTokenDetails struct {
	CachedTokens int `json:"cached_tokens,omitempty"`
}

type outputTokenDetails struct {
	ReasoningTokens int `json:"reasoning_tokens,omitempty"`
}

type tokenStats struct {
	ContextTokens    int
	OutputTokens     int
	LastTotalTokens  int
	TurnTokens       int
	SessionTokens    int
	ContextEstimated bool
	CachedTokens     int
	ReasoningTokens  int
	ContextWindow    int
	Compactions      int
}

type compactionInfo struct {
	BeforeTokens int
	AfterTokens  int
	RemovedItems int
	RemovedTurns int
	KeptTurns    int
	Reason       string
}

type turnResult struct {
	Text       string
	Stats      tokenStats
	Compaction *compactionInfo
}

type apiErrorEnvelope struct {
	Error apiError `json:"error"`
}

type apiError struct {
	Message string `json:"message"`
	Type    string `json:"type,omitempty"`
	Code    any    `json:"code,omitempty"`
}

type toolDefinition struct {
	Type        string         `json:"type"`
	Name        string         `json:"name"`
	Description string         `json:"description"`
	Parameters  map[string]any `json:"parameters"`
	Strict      bool           `json:"strict"`
}

type functionCall struct {
	CallID    string
	Name      string
	Arguments string
}

func main() {
	cfg, prompt, err := parseConfig(os.Args[1:])
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}

	if cfg.apiKey == "" {
		fmt.Fprintln(os.Stderr, "OPENAI_API_KEY is required")
		os.Exit(2)
	}

	a, err := newAgent(cfg)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}

	ctx := context.Background()
	if err := newTUI(a, prompt).run(ctx); err != nil && !errors.Is(err, io.EOF) {
		exitOnErr(err)
	}
}

func parseConfig(args []string) (config, string, error) {
	envPath, envExplicit, err := envPathFromArgs(args)
	if err != nil {
		return config{}, "", err
	}
	if err := loadDotenv(envPath, false); err != nil {
		if envExplicit || !errors.Is(err, os.ErrNotExist) {
			return config{}, "", err
		}
	}

	cfg := config{
		apiKey:        os.Getenv("OPENAI_API_KEY"),
		baseURL:       getenv("OPENAI_BASE_URL", defaultBaseURL),
		model:         getenv("OPENAI_MODEL", defaultModel),
		reasoning:     getenv("OPENAI_REASONING_EFFORT", "low"),
		verbosity:     getenv("OPENAI_TEXT_VERBOSITY", "low"),
		envPath:       envPath,
		maxSteps:      defaultMaxSteps,
		maxToolBytes:  defaultMaxToolBytes,
		contextWindow: getenvInt("OPENAI_CONTEXT_WINDOW", modelContextWindow(getenv("OPENAI_MODEL", defaultModel))),
		compactAt:     getenvFloat("CAT_AGENT_COMPACT_AT", defaultCompactAt),
		compactTarget: getenvFloat("CAT_AGENT_COMPACT_TARGET", defaultCompactTarget),
		compactMinTurns: getenvInt(
			"CAT_AGENT_COMPACT_MIN_TURNS",
			defaultCompactMinTurns,
		),
		shellTimeout:  defaultShellTimeout,
		httpTimeout:   defaultHTTPTimeout,
		instructions:  defaultInstructions,
		parallelTools: true,
	}

	fs := flag.NewFlagSet("cat-agent", flag.ContinueOnError)
	fs.StringVar(&cfg.baseURL, "base-url", cfg.baseURL, "OpenAI API base URL")
	fs.StringVar(&cfg.model, "model", cfg.model, "Responses API model")
	fs.StringVar(&cfg.reasoning, "reasoning", cfg.reasoning, "reasoning effort: empty, none, low, medium, high, xhigh")
	fs.StringVar(&cfg.verbosity, "verbosity", cfg.verbosity, "text verbosity: empty, low, medium, high")
	fs.StringVar(&cfg.envPath, "env", cfg.envPath, ".env file to load before reading OPENAI_* settings")
	fs.StringVar(&cfg.root, "root", ".", "workspace root for local tools")
	fs.IntVar(&cfg.maxSteps, "max-steps", cfg.maxSteps, "maximum tool-call rounds per user turn")
	fs.IntVar(&cfg.maxToolBytes, "max-tool-bytes", cfg.maxToolBytes, "maximum bytes returned by each local tool")
	fs.IntVar(&cfg.contextWindow, "context-window", cfg.contextWindow, "model context window in tokens; 0 means unknown")
	fs.Float64Var(&cfg.compactAt, "compact-at", cfg.compactAt, "truncate old turns after reported context tokens reach this fraction of context-window")
	fs.Float64Var(&cfg.compactTarget, "compact-target", cfg.compactTarget, "post-truncation target fraction of the current estimated history")
	fs.IntVar(&cfg.compactMinTurns, "compact-min-turns", cfg.compactMinTurns, "minimum recent user turns to keep when truncating context")
	fs.DurationVar(&cfg.shellTimeout, "shell-timeout", cfg.shellTimeout, "maximum shell command duration")
	fs.DurationVar(&cfg.httpTimeout, "http-timeout", cfg.httpTimeout, "OpenAI request timeout")
	fs.StringVar(&cfg.instructions, "instructions", cfg.instructions, "developer instructions sent with every response")
	fs.BoolVar(&cfg.verboseTools, "v", false, "log tool calls to stderr when no TUI hook is installed")
	fs.BoolVar(&cfg.parallelTools, "parallel-tools", true, "allow the model to request parallel tool calls")

	if err := fs.Parse(args); err != nil {
		return config{}, "", err
	}
	if !flagWasPassed(fs, "context-window") {
		if _, ok := os.LookupEnv("OPENAI_CONTEXT_WINDOW"); !ok {
			cfg.contextWindow = modelContextWindow(cfg.model)
		}
	}
	if cfg.maxSteps < 1 {
		return config{}, "", errors.New("-max-steps must be at least 1")
	}
	if cfg.maxToolBytes < 1 {
		return config{}, "", errors.New("-max-tool-bytes must be at least 1")
	}
	if cfg.contextWindow < 0 {
		return config{}, "", errors.New("-context-window must be non-negative")
	}
	if cfg.compactAt <= 0 || cfg.compactAt > 1 {
		return config{}, "", errors.New("-compact-at must be > 0 and <= 1")
	}
	if cfg.compactTarget <= 0 || cfg.compactTarget >= cfg.compactAt {
		return config{}, "", errors.New("-compact-target must be > 0 and less than -compact-at")
	}
	if cfg.compactMinTurns < 1 {
		return config{}, "", errors.New("-compact-min-turns must be at least 1")
	}
	if cfg.shellTimeout < time.Second {
		return config{}, "", errors.New("-shell-timeout must be at least 1s")
	}
	if cfg.shellTimeout > maxShellTimeout {
		cfg.shellTimeout = maxShellTimeout
	}
	return cfg, strings.Join(fs.Args(), " "), nil
}

func newAgent(cfg config) (*agent, error) {
	tb, err := newToolbox(cfg.root, cfg.maxToolBytes, cfg.shellTimeout)
	if err != nil {
		return nil, err
	}
	a := &agent{
		cfg:   cfg,
		tools: tb,
		client: &openAIClient{
			endpoint:   responsesEndpoint(cfg.baseURL),
			apiKey:     cfg.apiKey,
			httpClient: &http.Client{Timeout: cfg.httpTimeout},
		},
	}
	a.stats.ContextWindow = cfg.contextWindow
	return a, nil
}

func (a *agent) runTurn(ctx context.Context, prompt string) (turnResult, error) {
	a.history = append(a.history, map[string]any{
		"role":    "user",
		"content": prompt,
	})

	var turnTokens int
	var lastUsage *responseUsage

	for step := 0; step < a.cfg.maxSteps; step++ {
		resp, err := a.client.createResponse(ctx, a.request())
		if err != nil {
			return turnResult{Stats: a.stats}, err
		}
		if resp.Error != nil && resp.Error.Message != "" {
			return turnResult{Stats: a.stats}, fmt.Errorf("openai response error: %s", resp.Error.Message)
		}
		if resp.Usage != nil {
			lastUsage = resp.Usage
			turnTokens += resp.Usage.TotalTokens
			a.applyUsage(resp.Usage, turnTokens)
		}

		items, err := outputItems(resp.Output)
		if err != nil {
			return turnResult{Stats: a.stats}, err
		}
		a.history = append(a.history, items...)

		calls, err := functionCalls(resp.Output)
		if err != nil {
			return turnResult{Stats: a.stats}, err
		}
		if len(calls) == 0 {
			text := strings.TrimSpace(outputText(resp.Output))
			if text == "" {
				return turnResult{Stats: a.stats}, errors.New("model returned no final text and no function calls")
			}
			compaction := a.maybeCompact(lastUsage)
			return turnResult{
				Text:       text,
				Stats:      a.stats,
				Compaction: compaction,
			}, nil
		}

		for _, call := range calls {
			if a.toolLog != nil {
				a.toolLog(call.Name, call.Arguments)
			} else if a.cfg.verboseTools {
				fmt.Fprintf(os.Stderr, "tool %s %s\n", call.Name, call.Arguments)
			}
			result := a.tools.call(ctx, call.Name, call.Arguments)
			a.history = append(a.history, map[string]any{
				"type":    "function_call_output",
				"call_id": call.CallID,
				"output":  result,
			})
		}
	}

	return turnResult{Stats: a.stats}, fmt.Errorf("stopped after %d tool-call rounds", a.cfg.maxSteps)
}

func (a *agent) applyUsage(usage *responseUsage, turnTokens int) {
	a.stats.ContextTokens = usage.InputTokens
	a.stats.ContextEstimated = false
	a.stats.OutputTokens = usage.OutputTokens
	a.stats.LastTotalTokens = usage.TotalTokens
	a.stats.TurnTokens = turnTokens
	a.stats.SessionTokens += usage.TotalTokens
	if usage.InputTokensDetails != nil {
		a.stats.CachedTokens += usage.InputTokensDetails.CachedTokens
	}
	if usage.OutputTokensDetails != nil {
		a.stats.ReasoningTokens += usage.OutputTokensDetails.ReasoningTokens
	}
	a.stats.ContextWindow = a.cfg.contextWindow
}

func (a *agent) maybeCompact(lastUsage *responseUsage) *compactionInfo {
	if lastUsage == nil || a.cfg.contextWindow <= 0 {
		return nil
	}
	threshold := int(float64(a.cfg.contextWindow) * a.cfg.compactAt)
	if threshold <= 0 || lastUsage.InputTokens < threshold {
		return nil
	}
	info := a.compactHistory(lastUsage.InputTokens)
	if info != nil {
		a.stats.Compactions++
		a.stats.ContextTokens = info.AfterTokens
		a.stats.ContextEstimated = true
	}
	return info
}

func (a *agent) compactHistory(triggerTokens int) *compactionInfo {
	userStarts := userTurnStarts(a.history)
	if len(userStarts) <= a.cfg.compactMinTurns {
		return nil
	}

	beforeEstimate := estimateHistoryTokens(a.history)
	targetEstimate := int(float64(beforeEstimate) * a.cfg.compactTarget)
	if targetEstimate < 1 {
		targetEstimate = 1
	}

	bestStart := 0
	droppedTurns := 0
	for drop := 1; drop <= len(userStarts)-a.cfg.compactMinTurns; drop++ {
		start := userStarts[drop]
		afterEstimate := estimateHistoryTokens(a.history[start:])
		bestStart = start
		droppedTurns = drop
		if afterEstimate <= targetEstimate {
			break
		}
	}
	if bestStart == 0 {
		return nil
	}

	removedItems := bestStart
	a.history = append([]any(nil), a.history[bestStart:]...)
	afterEstimate := estimateHistoryTokens(a.history)
	return &compactionInfo{
		BeforeTokens: triggerTokens,
		AfterTokens:  afterEstimate,
		RemovedItems: removedItems,
		RemovedTurns: droppedTurns,
		KeptTurns:    len(userStarts) - droppedTurns,
		Reason:       "context input tokens crossed compact threshold",
	}
}

func (a *agent) request() responseRequest {
	req := responseRequest{
		Model:             a.cfg.model,
		Instructions:      a.cfg.instructions,
		Input:             a.history,
		Tools:             toolDefinitions(),
		Store:             false,
		ParallelToolCalls: a.cfg.parallelTools,
	}
	if a.cfg.reasoning != "" {
		req.Reasoning = &reasoningConfig{Effort: a.cfg.reasoning}
	}
	if a.cfg.verbosity != "" {
		req.Text = &textConfig{Verbosity: a.cfg.verbosity}
	}
	return req
}

func (c *openAIClient) createResponse(ctx context.Context, req responseRequest) (*responsePayload, error) {
	body, err := json.Marshal(req)
	if err != nil {
		return nil, err
	}
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, c.endpoint, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	httpReq.Header.Set("Authorization", "Bearer "+c.apiKey)
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("User-Agent", "cat-agent/0.1")

	httpResp, err := c.httpClient.Do(httpReq)
	if err != nil {
		return nil, err
	}
	defer httpResp.Body.Close()

	respBody, err := io.ReadAll(io.LimitReader(httpResp.Body, 4*1024*1024))
	if err != nil {
		return nil, err
	}
	if httpResp.StatusCode < 200 || httpResp.StatusCode >= 300 {
		var envelope apiErrorEnvelope
		if json.Unmarshal(respBody, &envelope) == nil && envelope.Error.Message != "" {
			return nil, fmt.Errorf("openai api %s: %s", httpResp.Status, envelope.Error.Message)
		}
		return nil, fmt.Errorf("openai api %s: %s", httpResp.Status, string(respBody))
	}

	var payload responsePayload
	if err := json.Unmarshal(respBody, &payload); err != nil {
		return nil, err
	}
	return &payload, nil
}

func outputItems(raw []json.RawMessage) ([]any, error) {
	items := make([]any, 0, len(raw))
	for _, item := range raw {
		var decoded map[string]any
		if err := json.Unmarshal(item, &decoded); err != nil {
			return nil, err
		}
		items = append(items, decoded)
	}
	return items, nil
}

func functionCalls(raw []json.RawMessage) ([]functionCall, error) {
	var calls []functionCall
	for _, item := range raw {
		var probe struct {
			Type      string `json:"type"`
			CallID    string `json:"call_id"`
			Name      string `json:"name"`
			Arguments string `json:"arguments"`
		}
		if err := json.Unmarshal(item, &probe); err != nil {
			return nil, err
		}
		if probe.Type != "function_call" {
			continue
		}
		if probe.CallID == "" || probe.Name == "" {
			return nil, fmt.Errorf("malformed function_call item: %s", string(item))
		}
		calls = append(calls, functionCall{
			CallID:    probe.CallID,
			Name:      probe.Name,
			Arguments: probe.Arguments,
		})
	}
	return calls, nil
}

func outputText(raw []json.RawMessage) string {
	var parts []string
	for _, item := range raw {
		var msg struct {
			Type    string `json:"type"`
			Content []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content"`
		}
		if json.Unmarshal(item, &msg) != nil || msg.Type != "message" {
			continue
		}
		for _, content := range msg.Content {
			if content.Type == "output_text" || content.Type == "text" {
				parts = append(parts, content.Text)
			}
		}
	}
	return strings.Join(parts, "\n")
}

func toolDefinitions() []toolDefinition {
	return []toolDefinition{
		{
			Type:        "function",
			Name:        "fs_browse",
			Description: "Browse the local workspace. Use action=list for directories, read for file contents, or stat for metadata. Paths are relative to the configured workspace root unless already absolute under that root.",
			Parameters: objectSchema(
				map[string]any{
					"action": map[string]any{
						"type":        "string",
						"enum":        []string{"list", "read", "stat"},
						"description": "Operation to perform.",
					},
					"path": map[string]any{
						"type":        "string",
						"description": "File or directory path inside the workspace root. Use '.' for the root.",
					},
					"max_bytes": map[string]any{
						"type":        "integer",
						"minimum":     1,
						"maximum":     200000,
						"description": "Maximum file bytes to return for read; use 24000 unless more is needed.",
					},
					"max_entries": map[string]any{
						"type":        "integer",
						"minimum":     1,
						"maximum":     1000,
						"description": "Maximum directory entries to return for list; use 200 unless more is needed.",
					},
				},
				[]string{"action", "path", "max_bytes", "max_entries"},
			),
			Strict: true,
		},
		{
			Type:        "function",
			Name:        "fs_write",
			Description: "Write UTF-8 text to a file inside the workspace root. Set append=false to replace the file. Set mkdirs=true when parent directories may not exist.",
			Parameters: objectSchema(
				map[string]any{
					"path": map[string]any{
						"type":        "string",
						"description": "Destination file path inside the workspace root.",
					},
					"content": map[string]any{
						"type":        "string",
						"description": "Complete UTF-8 text content to write or append.",
					},
					"append": map[string]any{
						"type":        "boolean",
						"description": "Append when true; replace when false.",
					},
					"mkdirs": map[string]any{
						"type":        "boolean",
						"description": "Create missing parent directories before writing.",
					},
				},
				[]string{"path", "content", "append", "mkdirs"},
			),
			Strict: true,
		},
		{
			Type:        "function",
			Name:        "shell_exec",
			Description: "Execute a shell command inside the workspace root. Use for builds, tests, formatting, and quick inspection. Commands are run with a timeout and output cap.",
			Parameters: objectSchema(
				map[string]any{
					"command": map[string]any{
						"type":        "string",
						"description": "Shell command to execute.",
					},
					"workdir": map[string]any{
						"type":        "string",
						"description": "Working directory inside the workspace root. Use '.'.",
					},
					"timeout_ms": map[string]any{
						"type":        "integer",
						"minimum":     1000,
						"maximum":     int(maxShellTimeout / time.Millisecond),
						"description": "Timeout in milliseconds. Use 30000 for normal commands.",
					},
					"max_bytes": map[string]any{
						"type":        "integer",
						"minimum":     1,
						"maximum":     200000,
						"description": "Maximum combined stdout/stderr bytes to return. Use 24000 normally.",
					},
				},
				[]string{"command", "workdir", "timeout_ms", "max_bytes"},
			),
			Strict: true,
		},
	}
}

func objectSchema(properties map[string]any, required []string) map[string]any {
	return map[string]any{
		"type":                 "object",
		"properties":           properties,
		"required":             required,
		"additionalProperties": false,
	}
}

type toolbox struct {
	root         string
	rootReal     string
	maxToolBytes int
	shellTimeout time.Duration
}

type toolResult struct {
	OK    bool `json:"ok"`
	Data  any  `json:"data,omitempty"`
	Error any  `json:"error,omitempty"`
}

type fsBrowseArgs struct {
	Action     string `json:"action"`
	Path       string `json:"path"`
	MaxBytes   int    `json:"max_bytes"`
	MaxEntries int    `json:"max_entries"`
}

type fsWriteArgs struct {
	Path    string `json:"path"`
	Content string `json:"content"`
	Append  bool   `json:"append"`
	Mkdirs  bool   `json:"mkdirs"`
}

type shellExecArgs struct {
	Command   string `json:"command"`
	Workdir   string `json:"workdir"`
	TimeoutMS int    `json:"timeout_ms"`
	MaxBytes  int    `json:"max_bytes"`
}

func newToolbox(root string, maxToolBytes int, shellTimeout time.Duration) (*toolbox, error) {
	abs, err := filepath.Abs(root)
	if err != nil {
		return nil, err
	}
	realRoot, err := filepath.EvalSymlinks(abs)
	if err != nil {
		return nil, err
	}
	return &toolbox{
		root:         realRoot,
		rootReal:     realRoot,
		maxToolBytes: maxToolBytes,
		shellTimeout: shellTimeout,
	}, nil
}

func (t *toolbox) call(ctx context.Context, name, args string) string {
	var data any
	var err error
	switch name {
	case "fs_browse":
		var parsed fsBrowseArgs
		if err = decodeArgs(args, &parsed); err == nil {
			data, err = t.fsBrowse(parsed)
		}
	case "fs_write":
		var parsed fsWriteArgs
		if err = decodeArgs(args, &parsed); err == nil {
			data, err = t.fsWrite(parsed)
		}
	case "shell_exec":
		var parsed shellExecArgs
		if err = decodeArgs(args, &parsed); err == nil {
			data, err = t.shellExec(ctx, parsed)
		}
	default:
		err = fmt.Errorf("unknown tool %q", name)
	}
	if err != nil {
		return mustJSON(toolResult{OK: false, Error: err.Error()})
	}
	return mustJSON(toolResult{OK: true, Data: data})
}

func (t *toolbox) fsBrowse(args fsBrowseArgs) (any, error) {
	args.MaxBytes = t.clampBytes(args.MaxBytes)
	args.MaxEntries = clamp(args.MaxEntries, 1, defaultMaxEntries, 1000)

	path, err := t.resolveExisting(args.Path)
	if err != nil {
		return nil, err
	}

	switch args.Action {
	case "list":
		return t.listDir(path, args.MaxEntries)
	case "read":
		return t.readFile(path, args.MaxBytes)
	case "stat":
		return t.statPath(path)
	default:
		return nil, fmt.Errorf("unsupported fs_browse action %q", args.Action)
	}
}

func (t *toolbox) fsWrite(args fsWriteArgs) (any, error) {
	if args.Path == "" {
		return nil, errors.New("path is required")
	}
	path, err := t.resolveWrite(args.Path, args.Mkdirs)
	if err != nil {
		return nil, err
	}
	content := []byte(args.Content)
	if args.Append {
		f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
		if err != nil {
			return nil, err
		}
		if _, err := f.Write(content); err != nil {
			_ = f.Close()
			return nil, err
		}
		if err := f.Close(); err != nil {
			return nil, err
		}
	} else {
		if err := os.WriteFile(path, content, 0o644); err != nil {
			return nil, err
		}
	}
	return map[string]any{
		"path":   t.rel(path),
		"bytes":  len(content),
		"append": args.Append,
	}, nil
}

func (t *toolbox) shellExec(ctx context.Context, args shellExecArgs) (any, error) {
	if strings.TrimSpace(args.Command) == "" {
		return nil, errors.New("command is required")
	}
	workdir := args.Workdir
	if strings.TrimSpace(workdir) == "" {
		workdir = "."
	}
	dir, err := t.resolveExisting(workdir)
	if err != nil {
		return nil, err
	}
	info, err := os.Stat(dir)
	if err != nil {
		return nil, err
	}
	if !info.IsDir() {
		return nil, fmt.Errorf("workdir %q is not a directory", workdir)
	}

	timeout := time.Duration(args.TimeoutMS) * time.Millisecond
	if timeout <= 0 {
		timeout = t.shellTimeout
	}
	if timeout > t.shellTimeout {
		timeout = t.shellTimeout
	}
	if timeout > maxShellTimeout {
		timeout = maxShellTimeout
	}

	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	cmd := commandForPlatform(ctx, args.Command)
	cmd.Dir = dir
	var output limitedBuffer
	output.limit = t.clampBytes(args.MaxBytes)
	cmd.Stdout = &output
	cmd.Stderr = &output

	start := time.Now()
	err = cmd.Run()
	duration := time.Since(start)

	exitCode := 0
	timedOut := errors.Is(ctx.Err(), context.DeadlineExceeded)
	if err != nil {
		exitCode = -1
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) {
			exitCode = exitErr.ExitCode()
		}
	}

	data := map[string]any{
		"command":     args.Command,
		"workdir":     t.rel(dir),
		"exit_code":   exitCode,
		"duration_ms": duration.Milliseconds(),
		"timed_out":   timedOut,
		"truncated":   output.truncated,
		"output":      output.String(),
	}
	if err != nil {
		data["error"] = err.Error()
	}
	return data, nil
}

func (t *toolbox) listDir(path string, maxEntries int) (any, error) {
	info, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if !info.IsDir() {
		return nil, fmt.Errorf("%q is not a directory", t.rel(path))
	}
	entries, err := os.ReadDir(path)
	if err != nil {
		return nil, err
	}

	limit := maxEntries
	if limit > len(entries) {
		limit = len(entries)
	}
	out := make([]map[string]any, 0, limit)
	for _, entry := range entries[:limit] {
		entryInfo, err := entry.Info()
		if err != nil {
			out = append(out, map[string]any{
				"name":  entry.Name(),
				"error": err.Error(),
			})
			continue
		}
		out = append(out, map[string]any{
			"name":     entry.Name(),
			"type":     fileType(entryInfo),
			"size":     entryInfo.Size(),
			"mode":     entryInfo.Mode().String(),
			"modified": entryInfo.ModTime().Format(time.RFC3339),
		})
	}
	return map[string]any{
		"path":      t.rel(path),
		"entries":   out,
		"truncated": len(entries) > limit,
	}, nil
}

func (t *toolbox) readFile(path string, maxBytes int) (any, error) {
	info, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if info.IsDir() {
		return nil, fmt.Errorf("%q is a directory", t.rel(path))
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	raw, err := io.ReadAll(io.LimitReader(f, int64(maxBytes+1)))
	if err != nil {
		return nil, err
	}
	truncated := len(raw) > maxBytes
	if truncated {
		raw = raw[:maxBytes]
	}

	data := map[string]any{
		"path":      t.rel(path),
		"size":      info.Size(),
		"truncated": truncated,
	}
	if utf8.Valid(raw) {
		data["encoding"] = "utf-8"
		data["content"] = string(raw)
	} else {
		data["encoding"] = "base64"
		data["content"] = base64.StdEncoding.EncodeToString(raw)
	}
	return data, nil
}

func (t *toolbox) statPath(path string) (any, error) {
	info, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	return map[string]any{
		"path":     t.rel(path),
		"type":     fileType(info),
		"size":     info.Size(),
		"mode":     info.Mode().String(),
		"modified": info.ModTime().Format(time.RFC3339),
	}, nil
}

func (t *toolbox) resolveLogical(p string) (string, error) {
	if strings.TrimSpace(p) == "" {
		p = "."
	}
	var abs string
	if filepath.IsAbs(p) {
		abs = filepath.Clean(p)
	} else {
		abs = filepath.Join(t.rootReal, filepath.Clean(p))
	}
	abs, err := filepath.Abs(abs)
	if err != nil {
		return "", err
	}
	if !inside(t.rootReal, abs) {
		return "", fmt.Errorf("path %q is outside workspace root %q", p, t.rootReal)
	}
	return abs, nil
}

func (t *toolbox) resolveExisting(p string) (string, error) {
	abs, err := t.resolveLogical(p)
	if err != nil {
		return "", err
	}
	realPath, err := filepath.EvalSymlinks(abs)
	if err != nil {
		return "", err
	}
	if !inside(t.rootReal, realPath) {
		return "", fmt.Errorf("path %q resolves outside workspace root %q", p, t.rootReal)
	}
	return realPath, nil
}

func (t *toolbox) resolveWrite(p string, mkdirs bool) (string, error) {
	abs, err := t.resolveLogical(p)
	if err != nil {
		return "", err
	}
	parent := filepath.Dir(abs)
	if mkdirs {
		if err := os.MkdirAll(parent, 0o755); err != nil {
			return "", err
		}
	}
	parentReal, err := filepath.EvalSymlinks(parent)
	if err != nil {
		return "", err
	}
	if !inside(t.rootReal, parentReal) {
		return "", fmt.Errorf("parent of %q resolves outside workspace root %q", p, t.rootReal)
	}
	info, err := os.Lstat(abs)
	if err == nil {
		if info.IsDir() {
			return "", fmt.Errorf("%q is a directory", p)
		}
		if info.Mode()&os.ModeSymlink != 0 {
			realPath, err := filepath.EvalSymlinks(abs)
			if err != nil {
				return "", err
			}
			if !inside(t.rootReal, realPath) {
				return "", fmt.Errorf("path %q resolves outside workspace root %q", p, t.rootReal)
			}
			return realPath, nil
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return "", err
	}
	return abs, nil
}

func (t *toolbox) rel(path string) string {
	rel, err := filepath.Rel(t.rootReal, path)
	if err != nil || rel == "." {
		return "."
	}
	return filepath.ToSlash(rel)
}

func (t *toolbox) clampBytes(value int) int {
	return clamp(value, 1, t.maxToolBytes, 200000)
}

func decodeArgs[T any](raw string, dst *T) error {
	dec := json.NewDecoder(strings.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(dst); err != nil {
		return err
	}
	var extra struct{}
	if err := dec.Decode(&extra); !errors.Is(err, io.EOF) {
		return errors.New("unexpected extra JSON data")
	}
	return nil
}

type limitedBuffer struct {
	limit     int
	buf       bytes.Buffer
	truncated bool
}

func (b *limitedBuffer) Write(p []byte) (int, error) {
	if b.limit <= 0 {
		b.truncated = true
		return len(p), nil
	}
	remaining := b.limit - b.buf.Len()
	if remaining <= 0 {
		b.truncated = true
		return len(p), nil
	}
	if len(p) > remaining {
		b.truncated = true
		_, _ = b.buf.Write(p[:remaining])
		return len(p), nil
	}
	_, _ = b.buf.Write(p)
	return len(p), nil
}

func (b *limitedBuffer) String() string {
	return b.buf.String()
}

func commandForPlatform(ctx context.Context, command string) *exec.Cmd {
	if runtime.GOOS == "windows" {
		return exec.CommandContext(ctx, "cmd", "/C", command)
	}
	shell := os.Getenv("SHELL")
	if shell == "" {
		shell = "/bin/sh"
	}
	return exec.CommandContext(ctx, shell, "-lc", command)
}

func fileType(info os.FileInfo) string {
	mode := info.Mode()
	switch {
	case mode.IsDir():
		return "dir"
	case mode.IsRegular():
		return "file"
	case mode&os.ModeSymlink != 0:
		return "symlink"
	default:
		return "other"
	}
}

func inside(root, path string) bool {
	root = filepath.Clean(root)
	path = filepath.Clean(path)
	if path == root {
		return true
	}
	rel, err := filepath.Rel(root, path)
	if err != nil {
		return false
	}
	return rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator))
}

func clamp(value, minValue, defaultValue, maxValue int) int {
	if value <= 0 {
		return defaultValue
	}
	if value < minValue {
		return minValue
	}
	if value > maxValue {
		return maxValue
	}
	return value
}

func responsesEndpoint(baseURL string) string {
	base := strings.TrimRight(baseURL, "/")
	if strings.HasSuffix(base, "/responses") {
		return base
	}
	return base + "/responses"
}

func getenv(key, fallback string) string {
	if value := os.Getenv(key); value != "" {
		return value
	}
	return fallback
}

func getenvInt(key string, fallback int) int {
	value := strings.TrimSpace(os.Getenv(key))
	if value == "" {
		return fallback
	}
	parsed, err := strconv.Atoi(value)
	if err != nil {
		return fallback
	}
	return parsed
}

func getenvFloat(key string, fallback float64) float64 {
	value := strings.TrimSpace(os.Getenv(key))
	if value == "" {
		return fallback
	}
	parsed, err := strconv.ParseFloat(value, 64)
	if err != nil {
		return fallback
	}
	return parsed
}

func flagWasPassed(fs *flag.FlagSet, name string) bool {
	found := false
	fs.Visit(func(f *flag.Flag) {
		if f.Name == name {
			found = true
		}
	})
	return found
}

func modelContextWindow(model string) int {
	name := strings.ToLower(strings.TrimSpace(model))
	name = strings.TrimSuffix(name, "/")
	name = strings.TrimPrefix(name, "models/")
	switch {
	case strings.HasPrefix(name, "gpt-5.5-pro"):
		return 1_050_000
	case strings.HasPrefix(name, "gpt-5.5"):
		return 200_000
	case strings.HasPrefix(name, "gpt-5.4-mini"):
		return 400_000
	case strings.HasPrefix(name, "gpt-5.4-nano"):
		return 400_000
	case strings.HasPrefix(name, "gpt-5.4"):
		return 1_050_000
	case strings.HasPrefix(name, "gpt-5-codex"):
		return 400_000
	case strings.HasPrefix(name, "gpt-5-mini"):
		return 400_000
	case strings.HasPrefix(name, "gpt-5-nano"):
		return 400_000
	case strings.HasPrefix(name, "gpt-5-chat"):
		return 128_000
	case strings.HasPrefix(name, "gpt-5"):
		return 400_000
	default:
		return 0
	}
}

func userTurnStarts(history []any) []int {
	var starts []int
	for idx, item := range history {
		if isUserMessage(item) {
			starts = append(starts, idx)
		}
	}
	return starts
}

func isUserMessage(item any) bool {
	m, ok := item.(map[string]any)
	if !ok {
		return false
	}
	role, ok := m["role"].(string)
	return ok && role == "user"
}

func estimateHistoryTokens(history []any) int {
	totalBytes := 0
	for _, item := range history {
		raw, err := json.Marshal(item)
		if err != nil {
			continue
		}
		totalBytes += len(raw)
	}
	if totalBytes == 0 {
		return 0
	}
	estimate := totalBytes / 4
	if estimate < 1 {
		return 1
	}
	return estimate
}

func envPathFromArgs(args []string) (string, bool, error) {
	envPath := ".env"
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if arg == "--" {
			break
		}
		if arg == "-env" || arg == "--env" {
			if i+1 >= len(args) {
				return "", true, errors.New("-env requires a path")
			}
			return args[i+1], true, nil
		}
		if value, ok := strings.CutPrefix(arg, "-env="); ok {
			return value, true, nil
		}
		if value, ok := strings.CutPrefix(arg, "--env="); ok {
			return value, true, nil
		}
	}
	return envPath, false, nil
}

func loadDotenv(path string, override bool) error {
	if strings.TrimSpace(path) == "" {
		return nil
	}
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()

	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 0, 16*1024), 1024*1024)
	lineNo := 0
	for scanner.Scan() {
		lineNo++
		key, value, ok, err := parseDotenvLine(scanner.Text())
		if err != nil {
			return fmt.Errorf("%s:%d: %w", path, lineNo, err)
		}
		if !ok {
			continue
		}
		if !override {
			if _, exists := os.LookupEnv(key); exists {
				continue
			}
		}
		if err := os.Setenv(key, value); err != nil {
			return fmt.Errorf("%s:%d: %w", path, lineNo, err)
		}
	}
	return scanner.Err()
}

func parseDotenvLine(line string) (string, string, bool, error) {
	line = strings.TrimSpace(line)
	if line == "" || strings.HasPrefix(line, "#") {
		return "", "", false, nil
	}
	if strings.HasPrefix(line, "export ") {
		line = strings.TrimSpace(strings.TrimPrefix(line, "export "))
	}

	key, value, ok := strings.Cut(line, "=")
	if !ok {
		return "", "", false, errors.New("expected KEY=value")
	}
	key = strings.TrimSpace(key)
	if !validEnvKey(key) {
		return "", "", false, fmt.Errorf("invalid env key %q", key)
	}

	value = strings.TrimSpace(value)
	if value == "" {
		return key, "", true, nil
	}
	if value[0] == '\'' || value[0] == '"' {
		parsed, err := strconv.Unquote(value)
		if err != nil {
			return "", "", false, err
		}
		return key, parsed, true, nil
	}
	if idx := strings.Index(value, " #"); idx >= 0 {
		value = value[:idx]
	}
	return key, strings.TrimSpace(value), true, nil
}

func validEnvKey(key string) bool {
	if key == "" {
		return false
	}
	for i, r := range key {
		if r == '_' || r >= 'A' && r <= 'Z' || r >= 'a' && r <= 'z' || i > 0 && r >= '0' && r <= '9' {
			continue
		}
		return false
	}
	first := key[0]
	return first == '_' || first >= 'A' && first <= 'Z' || first >= 'a' && first <= 'z'
}

func mustJSON(value any) string {
	raw, err := json.Marshal(value)
	if err != nil {
		return fmt.Sprintf(`{"ok":false,"error":%q}`, err.Error())
	}
	return string(raw)
}

func exitOnErr(err error) {
	if err == nil {
		return
	}
	fmt.Fprintln(os.Stderr, err)
	os.Exit(1)
}
