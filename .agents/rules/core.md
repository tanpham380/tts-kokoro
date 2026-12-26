---
trigger: model_decision
description: "Always-on session bootstrap for tts/: rule loading map and universal gates. Keep it tiny; detailed rules live in docs/rules and load on demand."
---

# Core session rules

Write plain language. Define each term the first time you use it. Lead with the conclusion, then evidence, then details.

`.agents/rules/` contains ONLY this file so Antigravity does not pull detailed rules into every context. Detailed rules live in `docs/rules/` and load on demand.

## How to load repo guidance

1. The project `AGENTS.md` is always loaded. It holds hard constraints and the pointer table.
2. This file carries the universal gates.
3. Before you edit code, read every rule named for your area in `AGENTS.md` "Where to find things". The agent profile (`.agents/agents/tts.md`) names its own rules.
4. `.agents/README.md` indexes rules, skills, and profiles.

## Universal gates (every task)

- Native output contract: the decoder's audio reaches the client unfiltered. No crossfade, gain or peak filter may reappear without a decision recorded in `docs/rules/native-output.md`.
- The text frontend prepares input; it never touches output. Do not move normalization after G2P.
- Chunk grouping is the performance lever: first sentence alone, later sentences grouped to the phoneme target.
- One owner of the decode path: the engine's gate serializes decodes; the cache serves repeats.
- Backpressure: bounded queue, `503` + `Retry-After` when full. Never park unbounded work.
- Tables are data: normalization tables live in `internal/text/data/`, never hardcoded logic.
- Inference behind an interface; tests run with the fake, never with ONNX or cgo.
- One dependency so far (`golang.org/x/text` for NFC); a new one must earn its place in `go.mod`.
- Verify before done: `go build ./...`, `go vet ./...`, `go test ./...` in this module.
- Keep `.agents/` lean: one home per fact, compact after done, no stale status.
- Third-party references: read the logic and rewrite independently; never paste verbatim.
