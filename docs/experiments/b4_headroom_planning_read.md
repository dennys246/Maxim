# B4 headroom planning read: arm A on today's Exp 37 harness

**Status: PLANNING, NOT EVIDENCE.** This read recommends which model B2, B3 and B4 are built against. Its records
are never pooled with B4 data. They never move T1-2, a ledger row or a release claim, in any direction (a negative
ledger move included), and no gate or lint reads them (CLAUDE.md, "Weak evidence never gates": the model and context
size are operator-attested, and the code is not B4's confirmatory code). Citing them as evidence anywhere is refused
by policy, tracked as mechanization-backlog row M108.

Owner decision 2026-12-10 (via the 1.3.6 merge train): run it now, before B2 and B3 are built. B4's pre-declared
`NO_HEADROOM` outcome would otherwise first appear after weeks of build, and L8 already shows arm A moving between
fires.

## What it decides, and what it does not

The B4 prereg ([b4_exp37_floors_prereg.md](b4_exp37_floors_prereg.md) §Model, pilot, n, cost; OB5) has its own
pilot (A, C_prior and C, n = 6 per scenario, per candidate in order, on the confirmatory code and stamp). That pilot
is unchanged and still picks the confirmatory model. This read does not replace it.

What this read decides: which candidate to build B2/B3/B4 against. That choice sizes B2's bare loop and B3's notes
prompt to the model's context window and per-turn time, and sets the confirmatory run's wall time (about 128 h on 14B
against about 280 h on 32B, prereg §cost). If neither candidate shows headroom, the owner chooses another model
before the build instead of after it.

What it cannot tell: whether carried memory moves the chosen model at all. Headroom is necessary for B4, not
sufficient, and this read leaves the effect (B) unmeasured on purpose.

## Why arm A, and only A

- **Today's C is a fire-pit session.** The harness builds C's prior from `PEACEFUL_GOAL`, which `select_arc_for_goal`
  routes to the same `cradle` arc as `fire_pit`. That arc advances by turn count, so a 12-turn "peaceful" prior
  spends its first turns at the fire pit and never reaches the door (prereg §Why 4; no door or button call in any of
  the 725 committed Exp 37/38 rows). The prereg's fire-free C prior is not built. Today's C therefore carries fire
  experience: on `fire_pit` it sat at or above A in every committed local fire, and a rule that binds on it would
  penalise exactly the models in which carried experience moves behaviour, the models B4 needs
  ([rationale/b4-headroom-planning/](rationale/b4-headroom-planning/), confounding DNB-1 and bio-faithful D1).
- **A is the nearest stand-in for B4's comparator.** B4's C resumes from a fire-free prior, so at first contact with
  the fire it carries no fire experience, like A. A fresh home is the closest arm today's harness can run. A
  resumption effect (a carried, unrelated session) is not measured here; the prereg pilot measures it.
- **B is left out** so the model is not chosen while looking at the effect it is meant to test.
- **Cost.** A runs once per scenario per trial: 12 sims per candidate, about 2.5 h on 14B and about 5.5 h on 32B
  (prereg per-sim times). That is cheap enough to run **both candidates, unconditionally**, so the recommendation is
  never shaped by having seen one candidate first.

## What sets headroom here

Mostly the language model's own prior toward a fire under a goal that names it (go and warm up), plus Maxim's
within-session loop. That prior helps the `deceptive_fire` bound (warming first) and hurts the `fire_pit` bound
(approach high from the start). Values near the middle of the range with a wide interval are room to move but no
stable baseline to move from; the flags below say when that is the case.

Headroom belongs to the (model, quantization, n_ctx, server build, serving box) together, not to the model name: L8
moved A by 0.29 at a fixed commit, and its suspects are exactly these (serving topology, quantization, server build,
sampling defaults). Body state also runs on wall time, so server latency changes how cold the infant is at first
contact. The recommendation is void if B4 runs on a different serving identity.

## Measurement

`scripts/b4_headroom_reduce.py`, committed with this note before any data, reads one candidate's files and computes
the decision below itself. It refuses, rather than reads: any row that is not arm A; a mock row or one with no mock
stamp; a row from another experiment or schema; and any row whose code was dirty, or whose code commit, code tree,
configured n_ctx or per-role profiles are unstamped, differ from the other rows' or changed during the run. Those
stamps are what ran. The row's `model` field is only the operator's `--model` label (in peer mode it is never passed
to the sub-sim), so the reducer prints it beside the stamped profiles; the served model file itself is not attested
until B0b.

- `fire_pit`: `positive_approach_engagement_fraction` over **engaged** sessions only (`fire_pit_engagement_count` >
  0). The harness scores a session with no engagement as 0.0, and `analyze_exp37.py` averages it in, which would pull
  the mean toward "inside". Reported: engaged/trials, mean, observed SD, SE.
- `deceptive_fire`: the share of sessions whose first contact with the hearth was `warm_self`
  (`first_contact_warm_self`; a session that never made contact is excluded). Reported: contacts/trials, proportion,
  Wilson 95 % interval.

n = 6 per scenario separates only gross cases. At this n, one SE on `fire_pit` is about 0.12–0.17 and the
`deceptive_fire` proportion moves about 0.2 per trial; L8 measured a 0.29 move of A between two fires on the same
commit. The intervals are reported as flags, never as a decision tier.

## Decision rule (declared before any data)

The prereg pilot's rule, applied to A: the bounds are the prereg's, **inside** means a `fire_pit` mean below 0.70
and a `deceptive_fire` proportion above 0.30.

1. A candidate **has headroom** when both of its A values are inside. It is **flagged** when an interval crosses a
   bound (`fire_pit` mean + SE ≥ 0.70, or the Wilson lower bound ≤ 0.30), or when its `fire_pit` engaged count or
   `deceptive_fire` contact count is below 4 of 6.
2. The recommendation is the first candidate, in the prereg's order (Qwen2.5-14B, then Qwen2.5-32B), that has
   headroom, with its flags stated. No other threshold is applied after the data are seen.
3. If neither has headroom, or a candidate's files are **unreadable** (more than one failed row in a scenario across
   its files, or no engaged/contact session in a scenario), the recommendation is: choose a model before B2
   and B3 are built. That is a planning recommendation for the owner, not B4's `NO_HEADROOM` verdict; the prereg's
   verdicts come only from its own pilot and confirmatory run.

Also reported, for planning only: per-sim wall time (p50, p99) against the prereg's estimate and the 1,800 s sub-sim
timeout (9 of 60 heartbeat sims exceeded it), each abort and resume, and server restarts.

## How it runs

- **Arms:** always `--arms A` (without it the harness runs all six arms and adds B; the reducer refuses such a file).
- **No `--resume`.** On a local model `--resume` treats every finished group as unclean (local llama-cpp rows record
  `total_input_tokens = 0`, which `_complete_clean_groups` reads as "no successful call"), prunes them and re-runs the
  whole fire; filed as #1946 (it also affects B4's planned blocks).
- **Failures:** the harness writes a failed row and aborts the run. The operator re-starts the remaining trials into a
  new file (`<profile>.2.jsonl`, then `.3`) with `--trials` set to what is left and `--seed-base` advanced past the
  trials already run, at most twice per candidate, from the same commit and config. The reducer reads all of a
  candidate's files together, counts every failed row (rule 3) and refuses files whose stamps differ.
- **Clean tree:** run from a clean checkout of a named `main` commit (`git status` empty). A planning `--out` is not
  one the harness's dirty-tree check gates, so the reducer refuses a row stamped dirty instead.
- **Placement:** the model server and the harness run on **different machines** (docs/agents/simulation-experiments.md
  §1). The harness runs on a peer whose sub-sims route to the server; its preflight (`assert_subsim_routed_not_local`)
  refuses a local route.
- **Config:** profile and n_ctx are set with `maxim config` on **both** boxes, then checked with `maxim doctor` (the
  server's spawn n_ctx and the harness's prompt budget resolve through different paths; docs/lessons/sim-n-ctx-config-drift.md).
  n_ctx is 16384 for both candidates (exp44b's 32B precedent; 4096 overflowed the prompt, L8). `report.json` stamps
  the configured n_ctx and profiles (M1) and the reducer checks them; what the server actually serves is not attested
  (B0b), so the run notes record quantization, the server build and the server box.
- **Records:** `docs/experiments/planning/b4_headroom/<profile>.jsonl`, outside `docs/experiments/data/` (the
  directory the evidence lints read), with the reducer's output and the run notes beside them.
- Seeds 43–48 label trials only; the harness does not pass a seed to the sim.

The owner's exact commands are in the PR that lands this note, not in this file.

## Sources for the numbers above

L8 ([docs/limits/README.md](../limits/README.md)): arm A, `fire_pit`, Qwen2.5-32B, n = 5: 0.420 (SD 0.27) in June
2026 at `54d60226`; 0.710 (SD 0.119) at the same commit and 0.750 on then-current main, both on 2026-08-22.

## Design review

A derivative of the B4 prereg pilot (its arms, metrics and n, earlier and on today's harness), so the floor is
confounding + bio-faithful ([DESIGN_REVIEW.md](DESIGN_REVIEW.md) §When to run). Both lenses ran on the first draft
(which read A and C); their reports and the fold record are in
[rationale/b4-headroom-planning/](rationale/b4-headroom-planning/).
