package main

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"os"
	"regexp"
	"sort"
	"strings"
	"time"
	"unicode/utf8"
)

// Optional, stateless, zero-price private inference. It cannot dispatch an
// Agent operation, read projects, inherit tools, or change a paid route.
type localProfile struct {
	Name     string `json:"name"`
	Purpose  string `json:"purpose"`
	MaxBytes int    `json:"maxBytes"`
	Private  bool   `json:"private"`
	Price    int    `json:"price"`
}
type localPermit struct {
	Principal string   `json:"principal"`
	Names     []string `json:"names"`
	Lock      string   `json:"lock"`
	Purpose   string   `json:"purpose"`
	Images    bool     `json:"images"`
	MaxPrice  int      `json:"maxPrice"`
	Text      string   `json:"text"`
}
type localModels struct {
	Secret string                    `json:"secret"`
	Allow  map[string][]localProfile `json:"allow"`
}

var principalPattern = regexp.MustCompile("^[0-9a-f]{64}$")
var privateName = regexp.MustCompile("^[a-z][a-z0-9._-]{1,48}$")

func (m localModels) catalog(principal string) []localProfile {
	if !principalPattern.MatchString(principal) || len(m.Secret) < 32 {
		return nil
	}
	list := m.Allow[principal]
	if len(list) > 12 {
		return nil
	}
	seen := map[string]bool{}
	for _, p := range list {
		if seen[p.Name] || !privateName.MatchString(p.Name) || !p.Private || p.Price != 0 || p.MaxBytes < 256 || p.MaxBytes > 65536 || p.Purpose != "check" && p.Purpose != "write" {
			return nil
		}
		seen[p.Name] = true
	}
	return list
}
func (m localModels) choose(x localPermit) (localProfile, bool) {
	var empty localProfile
	if x.Images || len(x.Names) == 0 || len(x.Names) > 12 || x.MaxPrice != 0 || strings.TrimSpace(x.Text) == "" ||
		!utf8.ValidString(x.Text) || x.Purpose != "check" && x.Purpose != "write" {
		return empty, false
	}
	allowed := map[string]bool{}
	for _, n := range x.Names {
		allowed[n] = true
	}
	var candidates []localProfile
	for _, p := range m.catalog(x.Principal) {
		if !allowed[p.Name] || x.Lock != "" && p.Name != x.Lock || len(x.Text) > p.MaxBytes || x.Purpose == "write" && p.Purpose != "write" {
			continue
		}
		candidates = append(candidates, p)
	}
	if len(candidates) == 0 {
		return empty, false
	}
	sort.SliceStable(candidates, func(i, j int) bool {
		a, b := candidates[i], candidates[j]
		if a.Purpose != b.Purpose {
			return a.Purpose == x.Purpose
		}
		if a.MaxBytes != b.MaxBytes {
			return a.MaxBytes < b.MaxBytes
		}
		return a.Name < b.Name
	})
	return candidates[0], true
}
func privateSettings() localModels {
	f, err := os.Open("/run/secrets/rin_private_inference")
	if err != nil {
		return localModels{}
	}
	defer f.Close()
	raw, err := io.ReadAll(io.LimitReader(f, 1<<20+1))
	if err != nil || len(raw) > 1<<20 {
		return localModels{}
	}
	var models localModels
	d := json.NewDecoder(bytes.NewReader(raw))
	d.DisallowUnknownFields()
	if d.Decode(&models) != nil || d.Decode(new(any)) != io.EOF {
		return localModels{}
	}
	return models
}
func privateClient() *http.Client {
	return &http.Client{Timeout: 50 * time.Second, Transport: &http.Transport{MaxConnsPerHost: 2, IdleConnTimeout: 10 * time.Second},
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
}
func (s sidecar) localText(w http.ResponseWriter, r *http.Request) {
	if !s.authorized(r) {
		problem(w, 401, "UNAUTHENTICATED")
		return
	}
	var x localPermit
	if readJSON(w, r, &x) != nil {
		problem(w, 400, "INVALID")
		return
	}
	registry := s.localConfig()
	if r.URL.Path == "/v1/private/catalog" {
		items := registry.catalog(x.Principal)
		if len(items) == 0 {
			problem(w, 404, "UNAVAILABLE")
			return
		}
		reply(w, 200, map[string]any{"items": items})
		return
	}
	choice, ok := registry.choose(x)
	if !ok || strings.Contains(x.Text, registry.Secret) {
		problem(w, 400, "UNSUPPORTED")
		return
	}
	select {
	case s.localSlots <- struct{}{}:
		defer func() { <-s.localSlots }()
	default:
		problem(w, 429, "BUSY")
		return
	}
	text, ok := localCompletion(r.Context(), s.localClient, registry.Secret, choice, x.Text)
	if !ok {
		problem(w, 503, "UNAVAILABLE")
		return
	}
	reason := "matching"
	if x.Lock != "" {
		reason = "locked"
	} else if choice.Purpose != x.Purpose {
		reason = "capacity"
	}
	reply(w, 200, map[string]any{"model": choice.Name, "reason": reason, "text": text})
}
func localCompletion(ctx context.Context, client *http.Client, secret string, p localProfile, text string) (string, bool) {
	n := 3072
	if p.Purpose == "check" {
		n = 768
	}
	payload, _ := json.Marshal(map[string]any{"model": p.Name, "max_tokens": n, "stream": false, "messages": []map[string]string{{"role": "user", "content": text}}})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://rin-private-inference/v1/chat/completions", bytes.NewReader(payload))
	if err != nil {
		return "", false
	}
	req.Header.Set("Authorization", "Bearer "+secret)
	req.Header.Set("Content-Type", "application/json")
	res, err := client.Do(req)
	if err != nil {
		return "", false
	}
	defer res.Body.Close()
	if res.StatusCode != 200 {
		return "", false
	}
	raw, err := io.ReadAll(io.LimitReader(res.Body, 131073))
	var item struct {
		Model   string `json:"model"`
		Choices []struct {
			Reason  string `json:"finish_reason"`
			Message struct {
				Role    string          `json:"role"`
				Content string          `json:"content"`
				Calls   json.RawMessage `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err != nil || len(raw) > 131072 || json.Unmarshal(raw, &item) != nil || item.Model != p.Name || len(item.Choices) != 1 {
		return "", false
	}
	answer := item.Choices[0]
	body := answer.Message.Content
	if answer.Reason != "stop" || answer.Message.Role != "assistant" || len(answer.Message.Calls) != 0 || strings.TrimSpace(body) == "" || len(body) > 48000 || strings.Contains(body, secret) {
		return "", false
	}
	return body, true
}
