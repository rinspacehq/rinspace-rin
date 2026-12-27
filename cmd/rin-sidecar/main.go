package main

import (
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"io"
	"log"
	"net/http"
	"net/url"
	"os"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	rin "github.com/rinspacehq/rinspace-rin"
)

const maxRequestBytes = 128 << 10

type provider interface {
	Complete(context.Context, rin.CompletionRequest) (rin.Completion, error)
	ReadReceipt(context.Context, string) (rin.OperationReceipt, error)
	AbortReceipt(context.Context, string) (rin.OperationReceipt, error)
	CompleteAgent(context.Context, rin.AgentCompletionRequest) (rin.AgentCompletion, error)
	ReadAgentReceipt(context.Context, string) (rin.AgentOperationReceipt, error)
	AbortAgentReceipt(context.Context, string) (rin.AgentOperationReceipt, error)
}

type sidecar struct {
	token       string
	provider    provider
	model       string
	maxTokens   int
	streamAgent bool
	localConfig func() localModels
	localClient *http.Client
	localSlots  chan struct{}
}

func reply(w http.ResponseWriter, status int, value any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(value)
}

func problem(w http.ResponseWriter, status int, code string) {
	reply(w, status, struct {
		Code string `json:"code"`
	}{Code: code})
}

func readJSON(w http.ResponseWriter, r *http.Request, out any) error {
	return readJSONLimit(w, r, out, maxRequestBytes)
}

func readJSONLimit(w http.ResponseWriter, r *http.Request, out any, limit int64) error {
	if r.Header.Get("Content-Type") != "application/json" || r.ContentLength > limit {
		return errors.New("invalid content type or length")
	}
	decoder := json.NewDecoder(http.MaxBytesReader(w, r.Body, limit))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(out); err != nil {
		return err
	}
	if err := decoder.Decode(new(any)); err != io.EOF {
		return errors.New("trailing JSON content")
	}
	return nil
}

func (s sidecar) authorized(r *http.Request) bool {
	value := r.Header.Get("Authorization")
	if !strings.HasPrefix(value, "Bearer ") {
		return false
	}
	provided := strings.TrimPrefix(value, "Bearer ")
	return len(provided) == len(s.token) && subtle.ConstantTimeCompare([]byte(provided), []byte(s.token)) == 1
}

func (s sidecar) handler() http.Handler {
	mux := http.NewServeMux()
	if s.localConfig != nil && s.localClient != nil {
		mux.HandleFunc("POST /v1/private/catalog", s.localText)
		mux.HandleFunc("POST /v1/private/complete", s.localText)
	}
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) {
		reply(w, http.StatusOK, map[string]string{"status": "ok"})
	})
	mux.HandleFunc("POST /v1/prepare", func(w http.ResponseWriter, r *http.Request) {
		if !s.authorized(r) {
			problem(w, http.StatusUnauthorized, "UNAUTHENTICATED")
			return
		}
		var input rin.ChatInput
		if readJSON(w, r, &input) != nil || input.OperationID != "" || len(input.History) == 0 {
			problem(w, http.StatusBadRequest, "INVALID_REQUEST")
			return
		}
		prepared := rin.CompletionRequest{Model: s.model, Messages: rin.BuildMessages(input), MaxTokens: s.maxTokens}
		reply(w, http.StatusOK, prepared)
	})
	mux.HandleFunc("POST /v1/complete", func(w http.ResponseWriter, r *http.Request) {
		if !s.authorized(r) {
			problem(w, http.StatusUnauthorized, "UNAUTHENTICATED")
			return
		}
		var input struct {
			OperationID string          `json:"operation_id"`
			Frozen      json.RawMessage `json:"frozen"`
		}
		if readJSON(w, r, &input) != nil || input.OperationID == "" || len(input.Frozen) == 0 {
			problem(w, http.StatusBadRequest, "INVALID_REQUEST")
			return
		}
		var frozen rin.CompletionRequest
		if json.Unmarshal(input.Frozen, &frozen) != nil || frozen.OperationID != "" ||
			frozen.Model != rin.DefaultModel || frozen.MaxTokens < 1 || frozen.MaxTokens > rin.MaxAgentOutputTokens || len(frozen.Messages) < 2 {
			problem(w, http.StatusBadRequest, "INVALID_REQUEST")
			return
		}
		frozen.OperationID = input.OperationID
		completion, err := s.provider.Complete(r.Context(), frozen)
		if err != nil {
			problem(w, http.StatusBadGateway, "GATEWAY_UNAVAILABLE")
			return
		}
		completion.Text = rin.CleanReply(completion.Text)
		if utf8.RuneCountInString(completion.Text) < 2 {
			problem(w, http.StatusBadGateway, "GATEWAY_UNAVAILABLE")
			return
		}
		reply(w, http.StatusOK, completion)
	})
	mux.HandleFunc("POST /v1/agent/completions", func(w http.ResponseWriter, r *http.Request) {
		s.agentCompletion(w, r, "")
	})
	mux.HandleFunc("POST /v1/learning/completions", func(w http.ResponseWriter, r *http.Request) {
		s.agentCompletion(w, r, rin.ReaderLearningBudgetV1)
	})
	mux.HandleFunc("GET /v1/operations/{id}", func(w http.ResponseWriter, r *http.Request) {
		s.receipt(w, r, false)
	})
	mux.HandleFunc("POST /v1/operations/{id}/abort", func(w http.ResponseWriter, r *http.Request) {
		s.receipt(w, r, true)
	})
	mux.HandleFunc("GET /v1/agent/operations/{id}", func(w http.ResponseWriter, r *http.Request) {
		s.agentReceipt(w, r, false)
	})
	mux.HandleFunc("POST /v1/agent/operations/{id}/abort", func(w http.ResponseWriter, r *http.Request) {
		s.agentReceipt(w, r, true)
	})
	mux.HandleFunc("GET /v1/learning/operations/{id}", func(w http.ResponseWriter, r *http.Request) {
		s.agentReceiptWithBudget(w, r, false, rin.ReaderLearningBudgetV1)
	})
	mux.HandleFunc("POST /v1/learning/operations/{id}/abort", func(w http.ResponseWriter, r *http.Request) {
		s.agentReceiptWithBudget(w, r, true, rin.ReaderLearningBudgetV1)
	})
	mux.HandleFunc("DELETE /v1/learning/operations/{id}/content", s.purgeLearningReceipt)
	return mux
}

func (s sidecar) purgeLearningReceipt(w http.ResponseWriter, r *http.Request) {
	if !s.authorized(r) {
		problem(w, http.StatusUnauthorized, "UNAUTHENTICATED")
		return
	}
	if r.ContentLength != 0 || len(r.TransferEncoding) != 0 || r.URL.RawQuery != "" {
		problem(w, http.StatusBadRequest, "INVALID_REQUEST")
		return
	}
	cleanup, ok := s.provider.(interface {
		PurgeLearningReceipt(context.Context, string) error
	})
	if !ok {
		problem(w, http.StatusServiceUnavailable, "GATEWAY_UNAVAILABLE")
		return
	}
	err := cleanup.PurgeLearningReceipt(r.Context(), r.PathValue("id"))
	switch {
	case errors.Is(err, rin.ErrReceiptPending):
		problem(w, http.StatusConflict, "RECEIPT_PENDING")
	case errors.Is(err, rin.ErrReceiptNotFound):
		problem(w, http.StatusNotFound, "NOT_FOUND")
	case err != nil:
		problem(w, http.StatusBadGateway, "GATEWAY_UNAVAILABLE")
	default:
		w.Header().Set("Cache-Control", "no-store")
		w.WriteHeader(http.StatusNoContent)
	}
}

func (s sidecar) agentCompletion(w http.ResponseWriter, r *http.Request, profile string) {
	if !s.authorized(r) {
		problem(w, http.StatusUnauthorized, "UNAUTHENTICATED")
		return
	}
	var input struct {
		OperationID     string                    `json:"operation_id"`
		Messages        []rin.AgentMessage        `json:"messages"`
		Tools           []rin.AgentToolDefinition `json:"tools"`
		MaxOutputTokens int                       `json:"max_output_tokens"`
	}
	if readJSONLimit(w, r, &input, rin.MaxAgentRequestBytes) != nil {
		problem(w, http.StatusBadRequest, "INVALID_REQUEST")
		return
	}
	request := rin.AgentCompletionRequest{OperationID: input.OperationID, Model: s.model, Messages: input.Messages, Tools: input.Tools, MaxTokens: input.MaxOutputTokens, BudgetProfile: profile}
	if rin.ValidateAgentRequest(request) != nil {
		problem(w, http.StatusBadRequest, "INVALID_REQUEST")
		return
	}
	if stream, ok := s.provider.(interface {
		CompleteAgentStream(context.Context, rin.AgentCompletionRequest, func(string)) (rin.AgentCompletion, error)
	}); ok && s.streamAgent && profile == "" && r.Header.Get("Accept") == "application/x-ndjson" {
		w.Header().Set("Content-Type", "application/x-ndjson")
		w.Header().Set("Cache-Control", "no-store")
		w.Header().Set("X-Accel-Buffering", "no")
		sequence := 0
		write := func(fields map[string]any) {
			sequence++
			fields["seq"] = sequence
			_ = json.NewEncoder(w).Encode(fields)
			_ = http.NewResponseController(w).Flush()
		}
		w.Header().Add("Trailer", "X-Rin-Upstream-Ms, X-Rin-Gateway-Ms")
		ctx := rin.WithAgentTiming(r.Context(), func(gateway int64, upstream *int64) {
			w.Header().Set("X-Rin-Gateway-Ms", strconv.FormatInt(gateway, 10))
			if upstream != nil {
				w.Header().Set("X-Rin-Upstream-Ms", strconv.FormatInt(*upstream, 10))
			}
		})
		completion, err := stream.CompleteAgentStream(ctx, request, func(text string) { write(map[string]any{"text": text}) })
		if err != nil || rin.ValidateAgentCompletion(completion, request) != nil {
			write(map[string]any{"error": "GATEWAY_UNAVAILABLE"})
			return
		}
		write(map[string]any{"result": completion})
		return
	}
	completion, err := s.provider.CompleteAgent(r.Context(), request)
	if err != nil || rin.ValidateAgentCompletion(completion, request) != nil {
		problem(w, http.StatusBadGateway, "GATEWAY_UNAVAILABLE")
		return
	}
	reply(w, http.StatusOK, completion)
}

func (s sidecar) agentReceipt(w http.ResponseWriter, r *http.Request, abort bool) {
	s.agentReceiptWithBudget(w, r, abort, "")
}

func (s sidecar) agentReceiptWithBudget(w http.ResponseWriter, r *http.Request, abort bool, profile string) {
	if !s.authorized(r) {
		problem(w, http.StatusUnauthorized, "UNAUTHENTICATED")
		return
	}
	if r.ContentLength > 0 {
		problem(w, http.StatusBadRequest, "INVALID_REQUEST")
		return
	}
	id := r.PathValue("id")
	var result rin.AgentOperationReceipt
	var err error
	if profile == rin.ReaderLearningBudgetV1 {
		provider, ok := s.provider.(interface {
			ReadLearningReceipt(context.Context, string) (rin.AgentOperationReceipt, error)
			AbortLearningReceipt(context.Context, string) (rin.AgentOperationReceipt, error)
		})
		if !ok {
			problem(w, http.StatusServiceUnavailable, "GATEWAY_UNAVAILABLE")
			return
		}
		if abort {
			result, err = provider.AbortLearningReceipt(r.Context(), id)
		} else {
			result, err = provider.ReadLearningReceipt(r.Context(), id)
		}
	} else if abort {
		result, err = s.provider.AbortAgentReceipt(r.Context(), id)
	} else {
		result, err = s.provider.ReadAgentReceipt(r.Context(), id)
	}
	if errors.Is(err, rin.ErrReceiptNotFound) {
		problem(w, http.StatusNotFound, "NOT_FOUND")
		return
	}
	if err != nil {
		problem(w, http.StatusBadGateway, "GATEWAY_UNAVAILABLE")
		return
	}
	status := http.StatusOK
	switch result.Status {
	case rin.ReceiptUnknown:
		status = http.StatusAccepted
	case rin.ReceiptExpired:
		status = http.StatusGone
	case rin.ReceiptCompleted, rin.ReceiptFailed:
	default:
		problem(w, http.StatusBadGateway, "GATEWAY_UNAVAILABLE")
		return
	}
	reply(w, status, result)
}

func (s sidecar) receipt(w http.ResponseWriter, r *http.Request, abort bool) {
	if !s.authorized(r) {
		problem(w, http.StatusUnauthorized, "UNAUTHENTICATED")
		return
	}
	if r.ContentLength > 0 {
		problem(w, http.StatusBadRequest, "INVALID_REQUEST")
		return
	}
	id := r.PathValue("id")
	var result rin.OperationReceipt
	var err error
	if abort {
		result, err = s.provider.AbortReceipt(r.Context(), id)
	} else {
		result, err = s.provider.ReadReceipt(r.Context(), id)
	}
	if errors.Is(err, rin.ErrReceiptNotFound) {
		problem(w, http.StatusNotFound, "NOT_FOUND")
		return
	}
	if err != nil {
		problem(w, http.StatusBadGateway, "GATEWAY_UNAVAILABLE")
		return
	}
	status := http.StatusOK
	switch result.Status {
	case rin.ReceiptUnknown:
		status = http.StatusAccepted
	case rin.ReceiptExpired:
		status = http.StatusGone
	case rin.ReceiptCompleted:
		result.Completion.Text = rin.CleanReply(result.Completion.Text)
		if utf8.RuneCountInString(result.Completion.Text) < 2 {
			problem(w, http.StatusBadGateway, "GATEWAY_UNAVAILABLE")
			return
		}
	case rin.ReceiptFailed:
	default:
		problem(w, http.StatusBadGateway, "GATEWAY_UNAVAILABLE")
		return
	}
	reply(w, status, result)
}

func main() {
	token := os.Getenv("RIN_SIDECAR_TOKEN")
	endpoint := os.Getenv("RIN_GATEWAY_ENDPOINT")
	key := os.Getenv("RIN_GATEWAY_API_KEY")
	address := os.Getenv("RIN_SIDECAR_ADDR")
	if address == "" {
		address = ":8098"
	}
	maxTokens := 1200
	if raw := os.Getenv("RIN_MAX_TOKENS"); raw != "" {
		parsed, err := strconv.Atoi(raw)
		if err != nil || parsed < 1 || parsed > rin.MaxAgentOutputTokens {
			log.Fatal("Rin maximum output tokens is invalid")
		}
		maxTokens = parsed
	}
	if len(token) < 32 || strings.TrimSpace(endpoint) == "" || strings.TrimSpace(key) == "" {
		log.Fatal("Rin sidecar credential or gateway configuration is missing")
	}
	parsedEndpoint, err := url.Parse(endpoint)
	if err != nil || parsedEndpoint.Host == "" || (parsedEndpoint.Scheme != "http" && parsedEndpoint.Scheme != "https") ||
		parsedEndpoint.User != nil || parsedEndpoint.Fragment != "" || parsedEndpoint.RawQuery != "" || parsedEndpoint.Path != "/v1/chat/completions" {
		log.Fatal("Rin gateway endpoint must be a chat completions URL without credentials or query")
	}
	client := &http.Client{Timeout: 15 * time.Minute, CheckRedirect: func(*http.Request, []*http.Request) error {
		return errors.New("gateway redirects are disabled")
	}}
	service := sidecar{token: token, provider: rin.OpenAIProvider{Endpoint: endpoint, APIKey: key, Client: client},
		model: rin.DefaultModel, maxTokens: maxTokens, streamAgent: os.Getenv("RIN_AGENT_STREAMING") == "1"}
	if os.Getenv("RIN_PRIVATE_INFERENCE") == "1" {
		service.localConfig = privateSettings
		service.localClient = privateClient()
		service.localSlots = make(chan struct{}, 2)
	}
	server := &http.Server{Addr: address, Handler: service.handler(), ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout: 10 * time.Second, WriteTimeout: 15*time.Minute + 10*time.Second, IdleTimeout: 60 * time.Second,
		MaxHeaderBytes: 8 << 10}
	log.Printf("Rin sidecar listening on %s", address)
	log.Fatal(server.ListenAndServe())
}
