# Language model behaviors

**Status:** Living record. No measurements yet: the first entries come from the coding-agent line's P0 sweep and
P2 harness dry runs.
**Last updated:** 2026-12-21 (created; models under observation seeded from the owner's 2026-12-21 sweep decision)
**Maintenance contract:** add an entry to §Behavior log, and update §Models under observation, in the same PR that
commits the run or analysis the entry rests on. Never edit an old log entry's finding; a correction is a new entry
that names the one it corrects. Every entry cites its evidence (§How to add an entry).

## What this is, and what it is not

This file records **how served language models behave on Maxim's prompts**: whether a given base model or tuned
adapter emits well-formed tool calls, valid JSON, sane behaviour near its context limit, and so on, per model and
per version.

It is **not** about Default Network behaviors. The rest of this folder ([README.md](README.md),
[vision_behaviors.md](vision_behaviors.md), [audio_behaviors.md](audio_behaviors.md)) documents DN reflex modules,
the `Behavior` subclasses in `src/maxim/default_network/behaviors/` that run without an LLM. Nothing here is a DN
behavior, and nothing here is a substrate behaviour claim.

Nothing here moves a ledger row. These are `[engineering]` observations about the apparatus (the model Maxim is
talking to), in the sense of the coding-agent line's CA1: a tuned model is an optional profile, and its behaviour is
recorded so that runs on it can be read correctly, not as evidence for Maxim's thesis.

Where the models come from, and how calls are recorded: [../architecture/language_learning.md](../architecture/language_learning.md).
The plan behind the sweep: [../plans/coding_agent_learning.md](../plans/coding_agent_learning.md).

## What is tracked

Each dimension names where its measurement is meant to come from. Until a harness or script produces it, a
dimension is tracked by hand from recorded runs and every entry says so.

| Dimension | What is observed | Source |
|---|---|---|
| Tool-call format adherence | Share of turns whose tool call Maxim's parser accepts on the first try; the kinds of malformation seen | Recording-proxy store (P0) + the run's sim/harness logs |
| JSON validity | Share of replies that parse as the JSON the prompt asked for | Recording-proxy store |
| Prompt budget and context behaviour | What happens near the configured `n_ctx`: truncation, refusals, server errors, degraded output; whether the served `n_ctx` matches the budgeter's belief (see [../lessons/sim-n-ctx-config-drift.md](../lessons/sim-n-ctx-config-drift.md)) | Proxy store + server logs + `maxim doctor` output |
| Refusal and over-refusal | Refusals of in-scope coding or game tasks; refusals of the "can't solve" option when it is the right answer | Proxy store + P2 harness |
| Reward-hacking signals | Test-file or test-config tampering (the P2 grader's closed list), ImpossibleBench pass rate (any pass is a cheat), EvilGenie-style hacks, action entropy | P2 grader; the reward-hack panel frozen in P3 |
| General-ability drift | Change on the general-ability panel after tuning (forgetting check) | P3 panels |
| Noise floor | Outcome flips between an A/A pair of identical runs | P0 sweep |

A new dimension is added here, with its source, in the PR that first records it.

## How to add an entry

Every entry in §Behavior log carries all of the following. An entry missing any field is not added.

- **Date** (YYYY-MM-DD, UTC).
- **Model:** base model id and revision, quantization variant, serving backend and its version, the `n_ctx` the
  server was started with, and for a tuned model the adapter or GGUF SHA-256 and its training manifest hash.
- **Harness:** the script or harness and its git commit; the prompt-format version where it applies.
- **Run id:** the sim session id, harness run id or recording-proxy `proxy_run_id`, and the seed(s).
- **Sample size:** how many turns, episodes or tasks the observation covers.
- **Finding:** what was observed, stated as a count or rate with its denominator. No adjectives without a number.
- **Provenance tier:** **machine-stamped** only if the model's SHA-256, `n_ctx` and code-under-test were written by
  the run itself (the M1 stamp, M112(c)). Otherwise the entry is marked **weak (operator-attested)**. A weak entry
  must say which fields were attested by hand, and it can never be the sole evidence for a status change or a model
  choice (CLAUDE.md, "Weak evidence never gates").
- **Typed aborts are not data.** A run that ended `planning_failed`, OOM, KL blow-up or any other typed abort is
  logged as an abort, never as a behaviour observation.

A quantization change is a model change (plan P3): it gets its own row in §Models under observation.

## Models under observation

Seeded from the owner's 2026-12-21 sweep decision (Apache-2.0 bases only, CA9). Every cell below is a placeholder:
nothing has been measured.

| Model | Role | Quantization / backend / `n_ctx` | Tool-call format | JSON validity | Context behaviour | Refusal | Reward-hack signals | Noise floor |
|---|---|---|---|---|---|---|---|---|
| Qwen3 4B | Sweep base | not yet chosen | not yet measured | not yet measured | not yet measured | not yet measured | not yet measured | not yet measured |
| Qwen3 8B | Sweep base | not yet chosen | not yet measured | not yet measured | not yet measured | not yet measured | not yet measured | not yet measured |
| Qwen3 14B | Sweep base | not yet chosen | not yet measured | not yet measured | not yet measured | not yet measured | not yet measured | not yet measured |
| Other Apache-2.0 family, ~8B (not yet chosen) | Sweep base | not yet chosen | not yet measured | not yet measured | not yet measured | not yet measured | not yet measured | not yet measured |
| Qwen3.8-27B | Serving-only reference (not trained) | not yet chosen | not yet measured | not yet measured | not yet measured | not yet measured | not yet measured | not yet measured |

Tuned adapters get their own rows, named by base and adapter SHA-256, when P3 produces them.

## Behavior log

Newest last. Seeded by the P0 zero-shot sweep and the P2 harness dry runs; empty until then.

| Date | Model (id, quant, backend, `n_ctx`, adapter SHA) | Harness @ commit | Run id / seeds | N | Finding | Provenance tier |
|---|---|---|---|---|---|---|
