# B4 §Row integrity rewrite (722a97561): confounding lens

Scope: `git diff origin/main...HEAD -- docs/experiments/b4_exp37_floors_prereg.md`, read against the whole prereg,
`docs/plans/b4_harness_fence_approach.md` and `scripts/_b4_fence.py`.

## DO-NOT-BUILD

**D1. The notes carry is unbound, and that biases G3 toward the claim.** Text: "Resume chain (B and C)" and, for bare
arms, "Their intended checks are the spec, endpoint and code checks, plus the bare loop's own stamps". `PRIOR_ARM`
and the resume chain cover only B and C. G3 = `(B − C) − (llm_notes − llm_notes_C)`. If a notes row loads empty,
stale or wrong-trial notes, `llm_notes − llm_notes_C` shrinks toward 0. G3 then gets easier, while the Maxim side is
held to a whole-chain proof. Layer 1 ("the carry proof, for resumed arms") does not say which layer binds the notes
to their prior. Bare arms fail closed today, so nothing is wrong yet. But prereq 1 would be built to the spec as
written. Fix: state that `llm_notes` ← `bare_llm` and `llm_notes_C` ← `bare_C_prior` take the same resume chain:
a unique prior, `inherited_from` binding, a notes-file digest equal at the prior's end and the row's boot, and the
prior passing the fence. State also that `bare_llm` and `bare_C_prior` must be `fresh` (no notes loaded), mirroring
"A, the C priors and `maxim_all_off` must be `fresh`".

## SHOULD-FIX

**S1. A re-run trial cannot pass the fence; how it would be made to pass is an unstated selection step.** Text: "The
trial is re-run once, mechanically, with every attempt recorded". `find_prior` takes rows with the same `(scenario,
trial_pair_id, arm)` and `status == "ok"`, and fails on anything other than exactly one. A fence failure is
analyzer-side, so the failed attempt's A row is still `ok`. The re-run's B then sees two A priors and fails. The
interrupted-trial attempts under OB9 (a) do the same. So either every re-run is lost, which inflates `INCOMPLETE`,
or someone filters attempts by hand, after seeing the data. Fix: pre-register an attempt key, for example
`(scenario, trial, attempt)`, binding the chain within one attempt. A trial is scored from its last attempt only,
chosen mechanically. The re-run keeps its trial index.

**S2. The code commit can drift between blocks and between the pilot and the confirmatory run.** Text: "Every row's
code commit descends from `c56fb0e03…` and is on `origin/main`". The §Pins table binds the venv, the config and the
served identity, but no commit. Blocks run as fresh harness runs over about 128–280 h can therefore pool rows
from different `main` commits. L8 is the reason B4 exists (the baseline moved). Fix: pin one commit per fire (the
pilot candidate's, then the confirmatory's) in `b4_pins.json`, and fence on equality. A change of commit is
then a pins change (S3).

**S3. A pins change mid-run has no rule, so it invites optional stopping.** Text: "A venv rebuild or any other pins
change means a new hash … Rows under different pins are never pooled in one gate." Nothing says what happens to the
rows already collected: restart, discard or `INCOMPLETE`. Choosing after seeing the first partition is a selection
effect. **Owner decision:** (a, strict) any pins change after the first confirmatory row ends that fire as
`INCOMPLETE`, all its rows are reported, and a re-fire starts at trial 1; (b) the earlier rows are void and the fire
restarts under the new pins, with the earlier rows reported.

**S4. The pilot has no failure rule.** Text: "Pilot rows … are gated the same way". With n = 6, one failed trial is
17 %, above the 10 % bound, and a pilot `INCOMPLETE` has no defined outcome. Re-running until 6 pass selects the
headroom estimate on survivable conditions, and that estimate picks the model. Fix: state the pilot's re-run count,
its failure bound and the verdict when the bound is exceeded (strict: the pilot for that candidate is
`INCOMPLETE`, which is not `NO_HEADROOM`).

**S5. OB9 has an interaction the text does not state.** "Until `run_evidence` stamps those pids, every B4 row halts".
Under OB9 (a), a block started before that would burn each trial's one re-run. Fix: list "`run_evidence` stamps
server pids" as a start condition next to "#1632 and prereq 4". On OB9 itself (**owner decision, not resolved
here**): (a), the strict option, bounds trial-level selection. (b) does not bound it, and halts are arm-correlated
(the resumed-home copy, B and C timeouts), as the prereg says. Under either option, pre-register a per-arm,
per-scenario table of failure and stop causes. G1 is a cross-scenario interaction, so a failure rate that differs
by scenario selects too, even inside 10 %.

**S6. The pins' box conflicts with the pilot's second candidate.** Text: "The pins bind one venv on one box: the Linux
leader, per owner D6". §Model runs "Qwen2.5-32B on [second box; name redacted]". If 32B is chosen, its confirmatory run either
breaks D6 or moves to a box where the pilot did not measure headroom. **Owner decision:** (a, strict) every
candidate's pilot runs on the box its confirmatory run would use, and the box is stated per candidate; (b) amend D6
to allow the per-candidate box.

## NIT

**N1.** "The confirmatory pins are the chosen candidate's." Say "byte-identical: `PINS_SHA256 (confirmatory)` equals
that candidate's pilot hash". Otherwise re-pilot.

**N2.** "Rows that a halted block wrote for COMPLETED trials are judged like any other." Each block keeps arm order
randomized within a trial (v2). State that this holds for a fresh block that starts mid-sequence.

## Verified, no finding

Failure is trial-level, so a trial keeps all its arms or none, and arms within a surviving trial stay balanced.
Pilot rows face the same fence. Rows under different pins are never pooled. The block halt is treated as not a row
result.
