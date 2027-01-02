## Coding-agent lens: design review of the 1.4.0 evaluation plan (T4b)

Read from `origin/main` at c8662d704. My recommendation: no measured coding row in 1.4.0; carry one explicit "not yet measured" row instead.

### 1. What exists today

- **Plans only, two of them.** `docs/plans/coding_world.md` (PROPOSED 2026-09-27; Exp W / Exp K / Exp 55) and `docs/plans/coding_agent_learning.md` (PROPOSED 2026-12-19; Q1 RL critic, Q2 memory across sessions, Q3 = Exp K). Both are parallel lines, and the second says it "moves no ledger row, and changes no 1.4.0 gate".
- **Built:** `scripts/recording_proxy.py`, `scripts/coding_agent_p0_feasibility.py` (hardware measurement only) and their unit tests. The host tools exist: `src/maxim/tools/filesystem.py`, `code_tools.py`, `git_tools.py`, `sandbox.py`.
- **Not built:** the P2 task harness, seeded repos, hidden-test grader, containment probe, committed sweep table, any coding prereg, and the coding mode (P1).
- **Fence:** P1 is `src/` and waits for the 1.4.0 cut (CA7; DECISIONS.md 2026-12-19). `coding_world.md` owner decision 1 says earlier coding `src/` "enters 1.4.0's T4 walk and can hold the release". `roadmap_1_4.md` §What is NOT in 1.4 lists both lines' claims.
- **`scenarios/long_horizon_coding.yaml`** is a contradiction-under-compaction scenario, not a scored task.

### 2. Findings

**F1. DO-NOT-BUILD: a measured coding row as a required T4b dimension.**
- It needs P2 (harness, grader, containment probe, owner-reviewed seeded repos), then a four-lens review and a prereg (`coding_agent_learning.md` §Order).
- The plan itself flags floor risk: base solve rates of about 10–20% at 4–9B (P5 "Floor risk"). T4 blocks on NO_HEADROOM or incomplete, so a required coding dimension could hold the release.
- It contradicts the recorded fence (CA7, coding_world decision 1).
- Change: T4b names its required dimensions explicitly and states that coding is not one of them.

**F2. SHOULD-FIX: the table needs a "not yet measured" coding row.**
- The README table will be read as "Maxim vs a notes agent". Coding is where the notes-file baseline is the industry default, so a silent omission overstates coverage.
- Change: one row reading "Coding tasks: not measured in 1.4.0; planned as Q2, `coding_agent_learning.md` P5". This costs one table line, no code, and needs no record edit to the fence.

**F3. SHOULD-FIX: the ~256-token notes cap does not port to coding.**
- The cap is B4 v7's NA3 (prereg draft line 185), sized for that task.
- In coding a competent notes arm is a file the agent reads and searches with its own tools, far larger than 256 tokens.
- `baseline_floors.md` §controls ("Prompt effort: no sandbagging"; "Information") would be violated by reusing it.
- Change: T4b says the notes-arm spec is per-prereg, not global. The size of a coding notes arm is an owner decision.
- Related: the recall dimension's "fact loads above notebook capacity" is capacity-by-construction. Its row takeaway should say so, and the result must not be generalised to coding.

**F4. SHOULD-FIX: two state-leak traps in P5 as written, for its future prereg.**
- P2 specifies "a fresh `~/.maxim` per episode" with no host mounts, while P5 needs a carried home in memory-on arms. No carry mechanism is specified.
- P5 resets the repo to a snapshot hash ("the agent's own edits are not memory"). That also forbids a notes arm from leaving an AGENTS.md-style file in the repo, so the notes must live in the agent home (B3: `atomic_write_json` in the home).
- If `full` can write files that persist and `llm_notes` cannot, or the reverse, the arms differ by channel rather than by memory.
- Not a 1.4.0 change; record it as an open item against P5.

**F5. SHOULD-FIX: the cost dimension must count safety-review calls.**
- `baseline_floors.md` §controls: `FearGatedExecutor` "costs one extra LLM review per tool call"; keep it on every arm or drop it on every arm.
- The sim AUT arms bash via `simulation/sim_aut_build.py::_arm_sandboxed_aut_subprocess_tools`, on the premise "tmpdir + FearGatedExecutor".
- `coding_world.md` §What exists says `TmpdirSandbox` has "no process isolation".
- Change: dimension (d) reports tokens and calls inclusive of review calls and states the executor wrapper per arm. A bare arm with bash under `--sandbox tmpdir` must not drop the gate.

**F6. SHOULD-FIX: no model-driven shell eval outside P2's containment.**
- The repo already requires, for a coding harness: one throwaway container per episode, egress allowlisted to the model server only, non-root, resource caps, a closed tamper list that zero-scores, hidden tests scored from a hash-pinned copy outside the container, untrusted repo and test text quoted and truncated, and a containment probe before campaigns (M112(e)).
- Known open defects: D75 (tools gated by `MAXIM_ALLOW_*` env, not per-registry policy), D83 (`DockerSandbox` has no tool-path caller), and no memory cap on macOS.
- Change: T4b must not invite a quick tmpdir-based coding shakedown.

**F7. NIT: "staged fifth line" is not on `origin/main`.**
- Grepping docs and DECISIONS.md for "fifth line" returns nothing; it appears only in private memory. UNVERIFIED as a recorded decision.
- If it is meant to alter CA7 or CA12, it needs a DECISIONS.md entry before T4b cites it.

**F8. NIT: sequencing and evidence rules.**
- M12 (one claim-bearing experiment per line) is kept by attention only, and P5 and P4b are serial. A 1.4.x coding row is P5 and should be sequenced before P4b if the table matters more.
- Engineering numbers from the P0 sweep are "never ledger rows", so they should not be back-doored into the table as context.

### 3. What this domain can contribute

**1.4.0:** only the explicit "not yet measured" row, plus the caveat on the notes-cap and capacity takeaway (F3).

**1.4.x, all inside one P5 campaign, none reusable from B4 or E1 harnesses beyond the arm code (#1352, #1353):**

| Dimension | Natural coding instance | Source |
|---|---|---|
| Recall | A repo convention or build command stated in session N and needed in N+1 | New |
| Behavioural change | Not repeating a failed fix on a disjoint task; gated on B − C | P5 as written, inherits the B4 design |
| Outcome learning | Test-failure consequences | Q3 / Exp K, substrate-primary with canned patches; 1.5 candidate |
| Cost | Tokens, turns and wall time per hidden-test pass; tamper rate | P2 scores |

### 4. Owner decisions needed

1. Is coding an explicit "not yet measured" row (my recommendation) or simply absent?
2. Does CA12 stay "no" (P1 after the cut)? Any "yes" puts coding into the T4 walk.
3. What is the coding notes-arm spec: size, searchability, who writes the frozen prompt?
4. Is the 2026-12-27 "fifth line" direction to be recorded on main, and what does it change?
5. For 1.4.x, does P5 (Q2) go before P4b (Q1)?

### 5. Interpreted or assumed

- I treated "required dimensions" in T4b as the four listed and not per-domain.
- I did not read `.worktrees/`, so in-flight P2 or B2/B3 work is invisible to me. "Not built" means not on `origin/main`.
- I did not read the tool sources beyond grep hits and the `sim_aut_build` docstring. D75 and D83 are cited from the plan's own audit, not re-verified in code.
- `docs/agents/world-integration.md`, `DESIGN_REVIEW.md` and the E1 prereg were not read in full.
