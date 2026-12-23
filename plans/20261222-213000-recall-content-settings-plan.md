# Plan: settings for the content of the recall block

**Branch:** feat/recall-block-settings
**Risk:** HIGH (recall isolation)
**Autonomy:** L2 (approved by the owner on 2026-12-22)
**Test gate:** targeted. CI runs the full suite.

## Objective

An operator can choose what the recall block and the live-sessions block show. Every setting keeps the current output as its default.

## Settings

Each key also has an environment variable. A stored value wins over the environment.

| Key | Default | Effect when it changes |
|---|---|---|
| `memoryRecallRawTurnsEnabled` | `false` | The block keeps raw turns for a user who has a full summarizer setup |
| `memoryRenderDirectiveRulesEnabled` | `false` | Typed rules move to their own first section, and the header says that recalled facts win over assumptions |
| `memoryRenderCurrencyEnabled` | `false` | The newest line of each section with two or more rows gets the marker `(most recent)` |
| `memoryInjectionMaxRows` | `0` (no cap, at most 200) | The block holds at most this many rows, plus rows that a time window or a session vote added |
| `memoryAgentReportedRecallEnabled` | `false` | Agent reports of the user take part in the recall block and its hops, in their own last section |
| `memoryAgentReportedRecallWeight` | `1.0` (0 to 1) | Multiplies the score of an agent report |
| `memoryAgentReportedMinScore` | `0.0` (0 to 1) | An agent report below this relevance stays out |
| `memoryLiveSessionsSameProject` | `false` | The live-sessions block lists only activity in the project of the request |
| `memoryLiveSessionsShortPath` | `false` | The block shows the last part of a workspace path |

One change is a fix and has no setting. When the request has a session id, a subagent with its own recall gets its own ledger key. Before, a caller that sent a shared key other than the session id let a subagent reset the ledger of its parent.

## Isolation rules

- Agent reports need the setting and the agent-memory consent of the user. A read error means no agent reports.
- Shared recall never shows an agent report of a teammate.
- A hop resolves the setting and the consent again. It does not trust the caller.
- A project that is switched off stays off, in the block, in hops and in live sessions.
- The same-project filter only removes sessions. Consent, the project switch and the unattributed rule still run first.
- A scope that the request carries only narrows the stored project switches in live sessions.
- The cache of the live-sessions block holds the project, the project links, both scopes and both new options in its key.

## Phases

1. **Make room.** Move code out of four large files, one commit for each move, with no behavior change. Risk: MEDIUM.
2. **Render, raw turns, live sessions and the ledger key.** Risk: HIGH.
3. **Agent reports in recall.** Risk: HIGH.
4. **Golden sessions.** Compare placement, ledger replay, subagent recall, the mechanism note, the search tag and request classes with fixed files. Tests only. Risk: LOW.
5. **Documentation and changelog.** Risk: LOW.

## Files

- `memory/memtrunk_memory/injection/`: `injection.py`, `directive_section.py` (new), `live_sessions.py`, `recall_injection.py`, `share_scope.py` (new), `loop_reading.py`, `loop_context.py`, `pack_density.py`, `principal_gate.py`
- `memory/memtrunk_memory/retrieval/`: `recall.py`, `age_rules.py` (new), `agent_recall.py` (new)
- `memory/memtrunk_memory/shared/`: `agent_memory.py`, `knob_defaults.py` with one module for each topic (new), `knob_registry.py`, `knob_spec.py` (new), `settings.py`, `memory_service_wire.py`, `principal.py`
- `memory/memtrunk_memory/repositories/session_memory.py`, `repositories/principals.py`, `repositories/agent_report.py`
- `memory/memtrunk_memory/admin/settings_view.py`
- `memory/.env.example`, `docs/`, `CHANGELOG.md`, tests

## Acceptance criteria

- With the default settings, every existing golden and every existing test passes without an edit of its expected text.
- With the settings on, the block equals the fixed files byte for byte.
- Each setting has a test for off and on.
- Each isolation rule has a test, and the test fails when the rule is removed.
- `recall_injection.py`, `recall.py`, `session_memory.py`, `knob_registry.py` and `knob_defaults.py` do not grow.
- `ruff` and `mypy` pass.
