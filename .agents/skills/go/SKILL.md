---
name: go
description: >
  Idiomatic Go for writing, reviewing, debugging, and refactoring Go code in this
  repo (cmd/server, internal/api, audio, cache, config, engine, inference, text,
  voices). Adds to the project rules (docs/rules/go-standards.md, tts.md), which win
  on conflict. Current through Go 1.27. Source: github.com/spf13/go-skills, adapted.
  Write responses in plain language.
---

# Idiomatic Go: The Go Way (tts-kokoro edition)

Idiomatic Go patterns and best practices for robust, efficient, maintainable code. Adapted from [spf13/go-skills](https://github.com/spf13/go-skills) (see source credit at the bottom).

## Project precedence: read this first

This skill is **general Go guidance**. This repo has its own rules that **win on conflict**. Load and follow them together:

- `docs/rules/go-standards.md`: the repo's Go standards (layout, errors, context, logging, concurrency, tests, verification).
- `docs/rules/tts.md`: domain rules (frontend, chunk grouping, engine, cache, API surface).
- `docs/rules/native-output.md`: the output contract. The decoder's samples reach the client byte-for-byte.

**Specific conflicts where the project rules win, not this skill:**

1. **Module layout.** This is a single-module repo (`module github.com/tanpham380/tts-kokoro`, no `go.work`). Everything lives under `internal/`; nothing is a library for others yet. The "Package Organization: Flat by Default" advice below is generic; the existing layout wins.
2. **Logging.** The repo logs with `log/slog` and structured fields. Wherever this skill mentions stdlib `log`, use `slog`. See `go-standards.md`.
3. **Dependencies.** One dependency so far: `golang.org/x/text` for NFC. There is no `golang.org/x/sync`, so no `errgroup`. Bounded concurrency is the engine's semaphore gate (`chan struct{}` in `internal/engine/`). A new dependency must earn its place in `go.mod`.
4. **Model boundary.** `internal/inference.Decoder` and `Phonemizer` are the only model boundary. The ONNX session runner lives behind the `onnx` build tag (`cmd/server/onnx_runtime.go`); the backend core (`inference/onnx.go`) compiles without a tag. Tests run with the fake. Never add a second decode path.
5. **Sibling skills.** This skill mentions other spf13 skills (`cobra-viper`, `go-release`, `wails`). They are **not installed here**. Ignore those cross-references.

**What this skill adds that the repo rules do not cover deeply** (the reason it is installed):

- **Version gating**: check the `go.mod` floor before using a new stdlib symbol; the `stdversion` vet check (Go 1.27).
- **`goroutineleak` profile** (Go 1.27): prove the engine's waiters and SSE streams do not leak goroutines.
- **`errors.AsType[T]`** (Go 1.26+) and **`new(expr)`** (Go 1.26+): modern, safer forms.
- **The Necessity Ladder**: a sharper rung-by-rung form of the repo's minimalism rule.

## When to activate

- Writing new Go code
- Reviewing or auditing existing Go code
- Refactoring Go code
- Designing packages, modules, or APIs
- Choosing between stdlib and third-party libraries
- Any question about Go project structure, error handling, concurrency, or testing

## Version gating: check the module's floor first

Every version-gated feature is a floor: the module's packages must compile on the release that introduced it.

1. Read the `go` directive in `go.mod`. This repo's floor is `go 1.27`, so any Go <= 1.27 stdlib symbol is available; do not raise the directive merely for a convenience helper.
2. Check the file's build constraints. A file behind `//go:build onnx` may use newer features even when the rest of the module targets the floor.
3. If the floor is unknown, read `go.mod` or ask. Never guess.

### Enforcement: `stdversion`

Since Go 1.27, `go test` runs the `stdversion` vet check by default. It reports stdlib symbols too new for the `go` directive in force in the referring file.

- Run `go vet ./...` before calling version-gated code correct. This repo requires `go build ./...` + `go vet ./...` green.
- Treat a `stdversion` finding as a version-gating error, not a false positive.
- It covers stdlib symbols only. Language features you must gate by hand.

## Core principles

### 1. Clear is better than clever

Go favors readability over abstraction. Code should be obvious. If you read a function three times to understand its control flow, rewrite it.

```go
// Idiomatic: direct, linear control flow. No "Get" prefix; Go omits it.
func LookupVoice(id string) (*Voice, error) {
    v, err := registry.Find(id)
    if err != nil {
        return nil, fmt.Errorf("finding voice %s: %w", id, err)
    }
    return v, nil
}
```

### 2. Make the zero value useful

Design types so their zero value works without initialization. `sync.Mutex` and `bytes.Buffer` are the gold standard.

### 3. Return early, keep the happy path left

Handle errors and edge cases immediately and return. Do not use `else` blocks for the main logic.

## Write less: the Necessity Ladder

Before writing code, stop at the first rung that holds. Climb after you understand the problem: read the code the change touches and trace the real flow first. If two rungs work, take the earlier one.

1. **Does this need to exist?** "We'll want it later" is not a need. Skip it, and say so in one line.
2. **Does the codebase already have it?** Search before you write. The helper, type, or pattern may already live a package over: `internal/text/` for normalization, `internal/cache/` for repeats, `internal/audio/` for encoding.
3. **Does the standard library do it?** `net/http` over a router, `slices`/`maps`/`cmp` over hand-rolled loops, `errors.Join` over `multierr`, `math/rand/v2` over an RNG helper. (Logging: `log/slog`, not `fmt.Println`.)
4. **Does the toolchain or platform already do it?** `//go:embed` over an asset pipeline (the normalization tables in `internal/text/data/` are embedded TSVs), `sync.OnceValue` over a lazy-init helper, build tags over a shell wrapper.
5. **Is it already in `go.mod`?** Use the dependency you already pay for: `golang.org/x/text` for NFC. There is no `x/sync`; do not import it without a decision.
6. **Can it be one line?** Write the one line.
7. **Only then:** the minimum that works. An interface with one implementation, a factory for one product, and a config field for a value that never changes are all rung-7 failures. (Repo rule of three: define an interface only when two or more implementations exist or you need a test double. `inference.Decoder` and `Phonemizer` qualify: fake and ONNX.)

**Never cut:** validation at a trust boundary (the API layer), error handling that prevents data loss, cleanup, and anything explicitly requested. The error is still checked and wrapped; the mutex that makes the cache safe stays; a non-trivial branch or parser still leaves one runnable test behind.

**Fix the root cause, not the reported path.** A bug report names a symptom. Grep every caller of the function before touching it.

**Name the ceiling you accepted.** When the minimal version has a known limit, record it where the limit lives: `// yagni: whole-table lock; per-key locks if write throughput matters`.

## Interface design

### 1. Interfaces are discovered, not designed upfront

Write concrete types first. Define an interface when multiple types must be used interchangeably by a consumer.

### 2. Define interfaces where they are used

Interfaces belong in the package that consumes them, not the one that implements them. (`internal/inference` is the deliberate exception: the model boundary is shared by the engine and the tests.)

### 3. Accept interfaces, return structs

Require the smallest interface possible as input (`io.Reader` instead of `*os.File`), but return a concrete struct so callers are not forced into type assertions.

## Concurrency patterns

**Anti-pattern:** heavy, static worker pools. Go's scheduler is efficient. (The engine's gate is not a pool: it serializes decodes through one semaphore, which the native-output and backpressure rules require. Keep it.)

### 1. Share memory by communicating

Don't use mutexes to protect shared data if you can pass that data over a channel instead. Channels orchestrate execution; mutexes serialize execution. (The cache is mutex-guarded by design: it is shared state, not a queue.)

### 2. Bounded concurrency

The engine gates decodes with a semaphore and sheds work with `503` + `Retry-After` when the queue is full. Backpressure, not slowdown. Never park unbounded work. If you need bounded fan-out and `x/sync` were a dependency, `errgroup.SetLimit` would be the form; today the gate pattern is the repo's answer.

### 3. Never start a goroutine without knowing how it stops

Every `go func()` must have a clear exit condition, usually a `context.Context` or a closed channel. Every inference call takes one; shutdown cancels it.

Since Go 1.27 the `goroutineleak` profile is generally available in `runtime/pprof`. Use it to prove the engine's waiters and SSE streams do not leak:

```go
import (
    "os"
    "runtime/pprof"
)

if p := pprof.Lookup("goroutineleak"); p != nil {
    _ = p.WriteTo(os.Stderr, 1)
}
```

A clean profile is evidence, not proof: it is reachability-based and cannot see leaks blocked on primitives reachable through globals.

### 4. Loop variables

Loop variables are per-iteration since Go 1.22. On this repo's `go 1.27` floor, never emit the old `v := v` capture line. When you do not need error propagation, `sync.WaitGroup.Go` (Go 1.25) removes the Add/Done boilerplate.

## Configuration and struct design

### Functional options for complex initialization

When a struct has many optional configuration parameters, avoid massive constructors. Use functional options. (Config here comes from `config.FromEnv()`; add options only when a second construction path appears.)

### Optional pointer fields with `new(expr)` (Go 1.26)

A pointer field distinguishes "absent" from "present but zero". Since Go 1.26, `new` takes an expression:

```go
type Settings struct {
    Name string
    Age  *int // nil means "not recorded"
}

p := Settings{Name: name, Age: new(yearsSince(born))}
```

This repo's floor is Go 1.27, so `new(expr)` is available.

## Error handling

### 1. Errors are values

Errors are values to be handled, not exceptions to be caught. Check them explicitly. Never `_ = err`, never an empty `if err != nil {}`.

### 2. Wrap for context, not for stack traces

```go
data, err := os.ReadFile(path)
if err != nil {
    return fmt.Errorf("loading config file %s: %w", path, err)
}
```

### 3. Sentinel errors: `errors.Is` and `errors.As`

Declare sentinels once at package level, return or wrap that same value (`%w`), and match with `errors.Is`. Never `==` on a returned error, never string comparison. The repo's sentinels are `ErrBusy`, `ErrVoice`, `ErrEncode`; the API layer maps them to the OpenAI envelope.

```go
var ErrNotFound = errors.New("not found")

if _, err := store.Find(id); errors.Is(err, ErrNotFound) {
    return fmt.Errorf("loading user %s: %w", id, err)
}
```

Returning `errors.New("not found")` at the call site destroys identity: the caller can no longer match it.

### 4. `errors.AsType[T]` over `errors.As` (Go 1.26)

This repo's floor is Go 1.27, so use `errors.AsType[T](err)`: generic, type-safe, faster, no pre-declared target:

```go
if pathErr, ok := errors.AsType[*fs.PathError](err); ok {
    use(pathErr.Path)
}
```

## Hot paths: the decode pipeline and SSE

On the engine's decode path, the chunk grouping, and the SSE stream (thousands of small writes per request):

- **Pre-allocate** slices in the hot loop: `make([]T, 0, batchSize)` instead of a nil slice grown by `append`. This avoids per-chunk GC garbage in the decode and encoding paths.
- **Chunk grouping is the performance lever.** The first sentence decodes alone; later sentences group up to `ChunkTargetPhonemes` (200) phonemes per decoder launch. Change the target only with a measurement.
- **One owner of the decode path.** The engine's gate serializes decodes; the cache serves repeats. No second code path touches the model.
- **Pure Go, no CGo in the response path.** The ONNX session runner sits behind the `onnx` build tag; the backend core and the `inference` interface do not. Tests run with the fake, never with ONNX or cgo.
- **The native output contract.** The response is the model's own audio: plain concatenation of decoded chunks. No crossfade, no gain, no peak filter. A response-format change must keep it: prove it with a test that asserts the decoder's samples reach the client byte-for-byte.

## Verification

Before finishing, run:

```bash
go build ./... && go vet ./... && go test ./...
go test -race ./...   # before finishing engine or API changes
```

Report the results. A failed check is a failure, not a success.

---

Source: [spf13/go-skills](https://github.com/spf13/go-skills) (`go/SKILL.md`), current through Go 1.27. The upstream skill also links `references/version-index.md` (a stdlib-symbol version table) and sibling skills not installed here. Adapted for the tts-kokoro module: project rules take precedence; conflicts listed under "Project precedence".