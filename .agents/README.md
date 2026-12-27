# `.agents/`: bootstrap, role profiles, and skill index

`.agents/` follows the Antigravity Customization System (`agy-customizations`) and bridges cleanly to OpenCode as a single source of truth (SSOT).

- **Antigravity** discovers `.agents/rules/*.md`, `.agents/agents/*.md`, and `.agents/skills/*/SKILL.md` automatically. Per-file cap is 24 KB; keep `.agents/rules/` to `core.md` only.
- **OpenCode** reads root `AGENTS.md` and `.agents/skills/` natively, loads `.agents/rules/core.md` via `opencode.json` (`instructions`), and discovers `.agents/agents/*.md` through the `.opencode/agents -> ../.agents/agents` symlink (default agent: `tts-architect`).
- Root `AGENTS.md` stays the compact entry point (hard constraints + pointers). One fact, one home.

Write plain language per `AGENTS.md`: short sentences, active voice, present tense, define each term on first use.

## Structure

```text
.agents/
├── README.md                              # this index
├── agents/
│   ├── tts-architect.md                   # principal TTS systems architect & algorithm researcher
│   └── python-coder.md                    # senior Python TTS implementation engineer
├── rules/
│   └── core.md                            # ONLY always-on rule: universal gates
└── skills/
    ├── engine-review/                     # read-only review of VieNeu-TTS v3 serving & training diffs
    │   └── SKILL.md
    ├── g2p-frontend/                      # G2P-first sea-g2p + vig2p phonology (no regex normalizer)
    │   └── SKILL.md
    ├── native-output/                     # native output contract + verification
    │   └── SKILL.md
    ├── python-pro/                        # Python 3.11+, asyncio serving, VieNeu v3 GPU hot path
    │   ├── SKILL.md
    │   └── references/
    │       └── pytorch-tts-serving.md
    ├── tts-architect/                     # architecture specs, serving research, hard TTS runbook
    │   └── SKILL.md
    └── validate/                          # ruff + pytest validation gate
        └── SKILL.md
```

## Detailed rules (`docs/rules/`, read on demand)

Neither tool auto-loads `docs/rules/`. Read the rule named for your area in root `AGENTS.md` before editing.

| File | Purpose |
|------|---------|
| `deploy.md` | Docker images, CI, GPUStack backend YAML, local runs, smoke test |
| `native-output.md` | Native 48 kHz audio contract & opt-in seam smoothing decision |
| `python-standards.md` | Python >= 3.11 conventions, `uv`, target `app/` layout, `ruff` & `pytest` |
| `tts.md` | G2P-first frontend, chunk grouping, scheduler, cache, voices, API, WS, `/v1/config` |

## Design & research notes (`docs/`, read on demand)

| File | Purpose |
|------|---------|
| `specs/vieneu-v3-engine.md` | Full VieNeu-TTS v3 Turbo backend + LoRA voice training spec |
| `research/python-rebuild-spec.md` | Simplified architecture, algorithms & dynamic-config summary |
| `research/vietnamese-tts-comparison.md` | Model comparison leading to VieNeu-TTS v3 Turbo |
| `research/production-cpu-gpu.md` | Production CPU/GPU benchmark & WER notes |

## Agent profiles

- **`tts-architect`** (`.agents/agents/tts-architect.md`, `mode: primary`): designs VieNeu-TTS v3 Turbo serving architecture, studies vLLM/SGLang/VieNeu-TTS/Speaches/CosyVoice/Riva, owns `docs/specs/`, `docs/research/`, `docs/rules/`, reviews diffs, and hands specs to `python-coder`.
- **`python-coder`** (`.agents/agents/python-coder.md`, `mode: all`): implements `app/`, `tests/`, `scripts/`, `Dockerfile`, `Dockerfile.cpu`, `deploy/gpustack-backend.yaml`, and `pyproject.toml` using `python-pro`, `g2p-frontend`, `native-output`, and `validate`.

## Loading priority (Antigravity)

1. Workspace project (`AGENTS.md`, `.agents/rules/`, `.agents/skills/`, `.agents/agents/`).
2. Declared configs (`skills.json`, `plugins.json`).
3. Global discovery (`~/.gemini/config/`).
4. Built-in customizations.

## Single-source rules (SSOT)

- Each fact lives in exactly one file; link to it instead of copying.
- **This file is the only index of `.agents/` and `docs/rules/`.** Every listed file must exist on disk.
- Do not add detailed rules to `.agents/rules/`; put them in `docs/rules/`.
- Skills use YAML frontmatter (`name`, third-person `description`) and move bulky deep-dives into `references/`.
- Detailed rules in `docs/rules/` carry no frontmatter.
