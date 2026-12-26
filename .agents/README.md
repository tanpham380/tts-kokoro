# `.agents/`: bootstrap, profiles, and skill index for tts/

`.agents/` holds only what must be always-on or discovered as tool metadata. Detailed rules live in `docs/rules/` so neither tool auto-loads them.

- **Antigravity** auto-discovers `.agents/rules/*.md` and `.agents/agents/*.md`. It loads every file in `.agents/rules/`, so that directory contains ONLY `core.md`.
- **OpenCode** auto-loads the project `AGENTS.md`, `.agents/rules/core.md`, and discovers `.agents/skills/`.

The root `AGENTS.md` stays the always-on entry point: hard constraints plus pointers. **Do not repeat rule content in `AGENTS.md`.** One fact, one home.

Write plain language: short sentences, active voice, define each term on first use.

## Structure

```
.agents/
├── README.md                      # this file (index; not auto-loaded)
├── agents/
│   └── tts.md                     # TTS server specialist profile
├── rules/
│   └── core.md                    # ONLY always-on rule: bootstrap + universal gates
└── skills/
    └── native-output/             # the native output contract + how to verify it
        └── SKILL.md
```

## Detailed rules (`docs/rules/`, read on demand)

| File | Purpose |
|------|---------|
| native-output.md | the contract: decoder audio reaches the client; how to prove it |
| tts.md | frontend, chunk grouping, engine, cache, API surface |
| go-standards.md | Go conventions for this module |
