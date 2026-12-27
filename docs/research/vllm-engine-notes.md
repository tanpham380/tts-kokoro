# vLLM engine notes: what to borrow for the VieNeu scheduler

Research read of vLLM v0.35.0, taken 2026-12-27. Sources, all under
`vllm/v1/core/`:

- `sched/scheduler.py` (4127 lines): the step loop.
- `sched/request_queue.py` (264 lines): waiting-queue policies.
- `kv_cache_manager.py` + `kv_cache_utils.py`: block allocation and prefix caching.

Goal: map each vLLM mechanism onto `app/engine.py` and rank the algorithm
improvements it buys us. Nothing here is copied verbatim; the engine here owns
text chunks and a 48 kHz decoder, not token blocks.

## 1. How vLLM schedules a step

`Scheduler.schedule()` (`scheduler.py:735`) has no prefill phase and no decode
phase. Every request carries `num_computed_tokens`; each step the scheduler
assigns tokens so that count catches up to `num_tokens_with_spec`. Chunked
prefill, prefix caching and speculative decoding all fall out of that one loop.

Order inside one step:

1. **Running requests first** (`scheduler.py:813-1025`). Each gets
   `num_new_tokens = min(remaining, token_budget, input_budget)`. A long prefill
   is cut at `long_prefill_token_threshold` (`:850-851`) so one long prompt
   cannot eat the whole budget.
2. **Adaptive threshold** (`:796-811`): the threshold only applies when more
   than one request is eligible; a lone long request gets the full budget. When
   adaptive mode is on, the threshold never drops below a fair share,
   `input_budget // num_eligible_reqs`.
3. **Allocation with preemption** (`:917-1015`): if KV blocks do not fit, the
   lowest-priority running request (FCFS: the last one) is preempted and pushed
   back to the waiting queue; its budget is returned to the step (`:972-974`).
4. **Waiting requests second** (`:1072-1234`): KV-holding requests drain first;
   a request that does not fit is *skipped and deferred*, not a head-of-line
   block (`skip_request`, `:1083-1094`; the `continue`-not-`break` comment at
   `:911-913`). On admission a prefix-cache lookup decides how many tokens are
   already computed (`:1163-1181`), and the waiting queue is reordered by cached
   prefix when cache-aware ordering is on (`:1074-1075`).

Queues: `request_queue.py` offers FCFS and PRIORITY (heapq by
`(priority, arrival_time)`) plus `prepend_request`, which is how preempted and
resumed requests jump the queue.

Cache: `kv_cache_utils.py` hashes token blocks; a hit skips recompute and the
LRU evicts cold blocks. Prefix caching is therefore a property of the block
hash, not of the request.

## 2. What the engine here already has

- One admission cap over running plus waiting requests
  (`MAX_INFLIGHT_REQUESTS`, default 256); full queue sheds `503` + `Retry-After`.
- Chunk grouping: first sentence alone for TTFA, later sentences grouped to
  `CHUNK_TARGET_PHONEMES` (200 runes), hard split past 510 at clause breaks.
- Chunk-0 priority for a newly admitted job, then round-robin against starvation.
- A 20 ms micro-batch window for offline GPU decodes.
- Exact-key audio cache over `(text, voice, speed, format, rate)`.
- Decode retries and a circuit breaker for failing decoders.

## 3. Mappings that hold

| vLLM mechanism | Here | Status |
|---|---|---|
| Waiting/running queues under one budget | gate + inflight cap | done |
| Continuous batching across requests | SDK `max_streams`, micro-batcher | done |
| Chunk-0 priority, round-robin | scheduler order | done |
| Long prefill cut so it cannot starve others | fair-share cap under contention | done (A) |
| Adaptive threshold with fair-share floor | `max(100, 510 // inflight)` when contended | done (A) |
| Budget feedback from queue depth | queue deeper than 16 shrinks target to 100 | done (B, shrink only) |
| Prefix caching over block hashes | exact-key audio cache | partial: whole-request only |
| Skip-and-defer instead of head-of-line block | FIFO queue | missing |
| Preemption and swap | none | not portable (see 5) |
| Paged KV, CUDA graphs | SDK-internal | not ours to borrow |

## 4. Ranked improvements

**A. Contention-aware long-chunk cap. Done.** Mirror `scheduler.py:796-811`:
when more than one job is in the system, `_chunks_for` caps a chunk at
`max(100, 510 // inflight)` instead of the flat 510; when a job is alone, keep
510. Effect: a 510-rune chunk stops blocking the slot for its whole decode
while the queue is busy; TTFA for new jobs drops under load. Cost: one branch
in the grouping step, no new state. Tests:
`test_contention_shrinks_the_long_chunk_cap`,
`test_lonely_job_keeps_the_full_chunk_cap`.

**B. Queue-depth feedback on the chunk target. Done, shrink only.** Mirror the
budget-pressure idea: a queue deeper than 16 shrinks the group target to 100
runes so more jobs interleave and waits stay short. The growth half was
dropped: vLLM keeps its budget fixed, and growing the target when idle would
fight the explicit `chunk_target_phonemes` knob. The feedback signal is the
gate's own `_queued` count, read under the gate lock.

**C. Sentence-level audio cache.** The native output contract is plain
concatenation, so cached sentence audio composes. Cache each sentence's decoded
array under its own key; a new request whose text opens with cached sentences
reuses them and decodes only the remainder. Effect: repeats and appended text
skip re-decoding the prefix; this is prefix caching at the audio layer instead
of the KV layer. Cost: cache key per sentence, eviction already exists.

**D. Work-conserving admission.** Mirror `skip_request`: when the head job's
next chunk is too large for the slot budget freed this step, admit the next job
whose first chunk fits, and defer the head. Effect: no head-of-line stall when
a big job queues behind small ones. Cost: queue becomes a priority structure
over (chunk size, arrival), which the gate can hold without a new lock.

## 5. What does not port

- **Preemption and swap.** A preempted vLLM request resumes from its KV blocks.
  A preempted job here would lose its in-flight chunk unless the SDK exposed KV
  per call; it does not. Preemption stays out until the SDK does.
- **KV-level prefix caching.** The reference-prompt KV for cloned voices lives
  inside the SDK engine per call. Improvement C reuses the same idea one layer
  up, at audio.
- **Paged KV and CUDA graphs.** SDK-internal; nothing for `app/` to do.

## 6. Suggested order

A and B are in `app/engine.py` with tests. C next: biggest TTFA win for repeat
traffic, still inside the native-output contract. D last: it changes queue
ordering, so it needs the most tests.
