package main

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

type privateTransport func(*http.Request) (*http.Response, error)

func (f privateTransport) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }
func TestPrivateInference(t *testing.T) {
	key := strings.Repeat("a", 64)
	cfg := localModels{Secret: strings.Repeat("s", 32), Allow: map[string][]localProfile{key: {{"small", "check", 500, true, 0}, {"prose", "write", 5000, true, 0}}}}
	input := localPermit{Principal: key, Names: []string{"prose", "small"}, Text: "sample", Purpose: "check"}
	if p, ok := cfg.choose(input); !ok || p.Name != "small" {
		t.Fatal("poor match")
	}
	alt := input
	alt.Lock = "prose"
	if p, ok := cfg.choose(alt); !ok || p.Name != "prose" {
		t.Fatal("lock ignored")
	}
	for _, kind := range []string{"image", "forbidden", "lock", "unknown", "private", "price", "long"} {
		alt = input
		switch kind {
		case "image":
			alt.Images = true
		case "forbidden":
			alt.Principal = strings.Repeat("b", 64)
		case "lock":
			alt.Purpose = "write"
			alt.Lock = "small"
		case "unknown":
			alt.Lock = "other"
		case "private":
			alt.Names = nil
		case "price":
			alt.MaxPrice = 100
		case "long":
			alt.Text = strings.Repeat("y", 6000)
		}
		if _, ok := cfg.choose(alt); ok {
			t.Fatalf("accepted %s", kind)
		}
	}
	calls := 0
	client := &http.Client{Transport: privateTransport(func(r *http.Request) (*http.Response, error) {
		calls++
		raw, _ := io.ReadAll(r.Body)
		if r.URL.Host != "rin-private-inference" || r.Header.Get("Authorization") != "Bearer "+cfg.Secret || strings.Contains(string(raw), key) || strings.Contains(string(raw), cfg.Secret) {
			t.Fatal("unsafe upstream")
		}
		return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(`{"model":"small","choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"response"}}]}`))}, nil
	})}
	s := sidecar{token: strings.Repeat("k", 32), localClient: client, localConfig: func() localModels { return cfg }, localSlots: make(chan struct{}, 1)}
	for _, op := range []string{"catalog", "complete", "revoked"} {
		if op == "revoked" {
			delete(cfg.Allow, key)
			op = "complete"
		}
		raw, _ := json.Marshal(input)
		r := httptest.NewRequest("POST", "/v1/private/"+op, strings.NewReader(string(raw)))
		r.Header.Set("Authorization", "Bearer "+s.token)
		r.Header.Set("Content-Type", "application/json")
		w := httptest.NewRecorder()
		s.handler().ServeHTTP(w, r)
		if len(cfg.Allow) > 0 && w.Code != 200 || len(cfg.Allow) == 0 && w.Code == 200 || strings.Contains(w.Body.String(), cfg.Secret) {
			t.Fatal("invalid authorization")
		}
	}
	if calls != 1 {
		t.Fatal("unexpected provider call")
	}
}
