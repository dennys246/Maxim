# Safety Guide

## Overview

Maxim has multiple layers of safety protection. These operate independently -- if one layer fails, others still protect. The system defaults to safe behavior: when uncertain, it asks rather than acts.

This guide covers every protection layer so you know what is running, what it does, and how to configure it.

---

## Autonomy Levels

Three levels control how much the agent can do without asking you first.

| Level | What the Agent Can Do | What Requires Your Approval |
|---|---|---|
| `planning` (default) | Proposes actions, plans next steps | Everything. No action executes without your say-so. |
| `supervised` | Executes within pre-approved bounds | Dangerous or novel operations still need approval. |
| `autonomous` | Acts freely within policy constraints | FearAgent still blocks dangerous patterns. |

Set the level at startup:

```bash
maxim --autonomy planning       # safest, default
maxim --autonomy supervised
maxim --autonomy autonomous
```

You can also grant autonomous mode for a limited window. After the duration elapses, the system reverts to `supervised`:

```bash
maxim --autonomy autonomous --autonomy-duration 300   # 5 minutes, then back to supervised
```

If you are unsure which level to use, leave it at `planning`. You can always promote to a higher level mid-session.

---

## FearAgent

Every tool call the agent wants to make passes through FearAgent before execution. This is a two-stage review:

1. **Pattern matching** -- A set of regex patterns detects known dangerous operations (recursive deletion, privilege escalation, credential access, and so on). This check is instant and does not require an LLM.
2. **LLM review** -- If a self-hosted language model is available, it reviews code for safety and catches risks that static patterns miss. The code is not sent to a cloud model, so a run that uses only cloud models gets pattern matching alone. A server you set as a lane's remote URL counts as your own peer: do not put a cloud vendor's address there. If that address is `http://` and a proxy carries it, it does not count unless `NO_PROXY` lists its host. A self-hosted server flagged `allow_local_endpoints` is used if no proxy carries its address and that address is `http://`, or `https://` with a private IP address or `localhost`.

FearAgent classifies threats into eight categories:

- **CODE_EXECUTION** -- subprocess, eval, exec, os.system, dynamic imports.
- **NETWORK_ACCESS** -- socket, requests, urllib, and other outbound network calls.
- **FILE_SYSTEM** -- file writes, deletes, and permission changes.
- **DATA_EXFILTRATION** -- encoding combined with network calls; suspicious data handling.
- **PRIVILEGE_ESCALATION** -- attempts to gain root or elevated permissions.
- **PERSISTENCE** -- cron, systemd, autostart, or shell-profile modifications.
- **OBFUSCATION** -- base64-decode-then-exec, marshal.loads, pickle.loads patterns.
- **RESOURCE_EXHAUSTION** -- fork bombs, infinite loops, excessive resource consumption.

In `strict_mode`, anything flagged as suspicious is blocked outright. In normal mode, lower-severity items are allowed with a warning logged.

---

## FearGatedExecutor

In addition to FearAgent's per-call review, `FearGatedExecutor` is an optional executor wrapper that safety-gates every tool call in any mode -- robot, headless, or simulation. It is enabled by passing `with_fear_gate=True` to `AgentFactory.create_full_agent`. This operates **independently of DefaultNetwork**, so it applies even when no robot is connected.

FearGatedExecutor performs a two-tier review on every tool call:

1. **Action review** -- classifies the tool call (shell execution, file write, network request, generic tool) and runs it through FearAgent's pattern matcher.
2. **Code review** -- for bash commands, file writes, and edit operations, extracts the code content and reviews it with `FearAgent.review_code()`: the patterns, plus a self-hosted language model if there is one.

DefaultNetwork retains its own FearAgent instance for motor and movement safety. FearGatedExecutor handles tool safety; DefaultNetwork handles motor safety. The two are independent layers in the safety stack.

---

## Pain Detection

The proprioceptive system continuously monitors the robot's physical state for aversive movement patterns:

- **Joint strain** -- A joint approaching its physical limits.
- **Rapid oscillation** -- Thrashing or jittering that indicates a control problem.
- **Sustained load** -- Prolonged force on a joint or actuator.
- **Collision detection** -- Unexpected resistance suggesting contact with an obstacle.

When pain is detected, the system reduces movement amplitude for the affected joint and can halt it entirely. Pain signals are written into memory, so the robot learns over time to avoid configurations that caused problems before.

---

## Predictive Harm Detection

This layer acts *before* a motor command is sent. It predicts the outcome of a planned movement and blocks it if it would violate safety bounds:

- **Velocity limits** -- Rejects commands that would exceed safe joint speeds.
- **Joint limits** -- Catches movements that would drive a joint past its mechanical range.
- **Workspace boundaries** -- Prevents the arm from reaching into regions that are known to be unsafe or uncharted.

Because this check runs before execution, there is zero latency between detection and prevention. The dangerous command never reaches the hardware.

---

## Workspace Bounds

The robot builds a model of its safe workspace over time:

- As the robot explores without triggering pain or collisions, safe movement zones expand.
- Bounds are persisted across sessions in `~/.maxim/util/learned_bounds.json`.
- Movements that would go outside learned bounds are attenuated (scaled down, not simply dropped).
- You can reset learned bounds if needed (see "What You Can Reset" below).

This means a brand-new Maxim installation starts conservative and gradually gains confidence as it maps its environment.

---

## Energy Budgets

Resource tracking prevents runaway behavior across multiple dimensions:

- **Token limits** -- Per-phase caps on LLM token consumption.
- **Compute time** -- Wall-clock budgets for processing phases.

When any budget is exhausted, the current phase ends gracefully rather than crashing or continuing without limits. This protects against infinite loops, stuck planning cycles, and excessive motor activity.

---

## Escalation

When the system encounters something it is not confident about, it escalates rather than guessing:

- **Low confidence** -- The agent asks you for confirmation before proceeding.
- **Repeated failures** -- After multiple failed attempts at the same task, the system stops retrying and requests human intervention.
- **Safety threshold exceeded** -- The agent halts immediately and reports what happened.

Escalation thresholds are learned over time. If you frequently approve a certain class of action, the system becomes less likely to ask about it in future sessions.

---

## Filesystem Policy

File operations are governed by a path-based permission system:

- Each path has explicit read, write, and execute permissions.
- Sensitive paths (system directories, credential files) are blocked by default.
- Sandbox mode isolates script execution so that user-written scripts cannot escape their designated directory.
- All policy violations are logged for review.

### Maxim's own control-plane files

The agent's file tools (`write_file`, `edit_file`, `write_sandbox_file`, `write_to_shared_outputs` and
`create_sandbox_script`) never write Maxim's own control-plane files. This holds in **every** operational mode,
singularity included, and no approval lifts it (#1806):

- anything in Maxim's config directory, `$XDG_CONFIG_HOME/maxim/` or `~/.config/maxim/` (`mesh.yml`, `peer.yml`,
  `config.json`, the API keys and the console token);
- `robots.yaml`, `robots.yaml.bak`, `util/device_state.json`, `util/internet_access.json`,
  `util/internet_policy.json`, `util/hive_release_sequence.json`, `util/cost_state.json` and `config/llm.json` in the data home (`$MAXIM_DATA_HOME`, default `~/.maxim/`). The two internet files
  hold your internet on/off and your network rules ([Internet Access](#internet-access)), so an agent cannot grant
  itself internet access by editing a file. `util/hive_release_sequence.json` is the Oasis signer's anti-rollback
  counter, so an agent cannot reset it to make you reissue an old release sequence, and `util/cost_state.json` holds
  the cloud spend your budget cap is enforced from, so an agent cannot zero it to reset the cap across a restart. `config/llm.json` holds the budget caps themselves
  (`routing`), whether cloud calls are allowed (`cloud_enabled`) and each provider's URL, so an agent cannot raise
  the cap, turn on cloud calls or re-point a provider by editing it. `util/key_responses.json`,
  `util/phrase_responses.json` and `util/whisper.json` map your keypresses and spoken phrases to Maxim calls and set
  what the microphone transcribes, so they are protected too. Since #1825 Maxim reads none of the three from the
  directory it was started in: a copy there is ignored, with one warning naming where to move it. The default
  `~/.maxim/` copies stay protected when a run sets `MAXIM_DATA_HOME` elsewhere.

The check resolves symlinks, compares filesystem identity (so other spellings, another case, an NFD name or an
existing hardlink are caught too), and also refuses any path that ends in `.maxim/` followed by one of those
data-home files (`.maxim/robots.yaml`, `.maxim/util/internet_access.json` and so on), or runs through a
`.config/maxim/` directory, whatever
`HOME` and the other variables say. It matches whole path components, so `~/.config/maximal/` and a project's own
`robots.yaml` stay writable.

What this does **not** cover:

- **Code-execution tools.** `bash`, `execute_file` and `run_tests`, once enabled with `MAXIM_ALLOW_BASH`,
  `MAXIM_ALLOW_EXECUTE_FILE` or `MAXIM_ALLOW_RUN_TESTS`, run code, and that code can write these files. Passive mode refuses all three. Only grant singularity to an agent
  you would trust with your shell.
- **A non-default location you set yourself.** If you point `MAXIM_DATA_HOME` or `XDG_CONFIG_HOME` somewhere other
  than the default, and a child process is launched with that variable re-pointed again, your copy is protected only
  when it sits at a default-looking path. That is launcher configuration; the agent cannot change it.
- **A moved spend file.** If you set `routing.cost_state_path` in `llm.json` to move the cloud spend file, the file
  at that location is not protected: an agent's file tools could zero it and reset the budget cap after a restart.
  Leave the setting unset to keep the protection. (`<data home>/config/llm.json` itself is protected, so the agent
  cannot set it there.)
- **An `llm.json` outside the data home.** Only `<data home>/config/llm.json` is protected. One named by
  `MAXIM_LLM_CONFIG` is not, and when the data home has no `llm.json`, a run from a source checkout reads the
  checkout's own `data/util/llm.json` (or `llm.json`), which an agent working in that checkout could edit. Keep your
  settings in `~/.maxim/config/llm.json` to stay protected. Maxim no longer reads an `llm.json` from the directory
  it was started from (#1806).
- **HFS+ ignorable characters.** On an HFS+ volume, a name containing Unicode characters that HFS+ ignores can reach
  a file not created yet under another spelling. The `.git` check (#957) shares this gap. APFS is not affected.
- **New hardlinks into the config directory.** Making one needs code execution (the first bullet).

**A linked workspace is refused (#1811).** In every operational mode, for the folder it works in, Maxim refuses to start
its file tools when `.maxim_workspace`, one of its `drafts/`, `notes/`, `plans/` or `scratch/` folders, or an explicit
containment root is a symbolic link, and it never reads its own notes, or writes or clears its plan files, through a
link. The automatic reading of project files a request mentions skips a link that leads outside the project or to a
hidden file or folder. A linked `.maxim_workspace` in the folder Maxim was started from is refused too. Replace the link
with a real directory, or remove it. A link your own tools create while a run is going (with `bash`, say) is outside
this check: making one needs code execution (the first bullet).

---

## Which Robot Moves (identity pins)

A robots.yaml entry that pins `hardware_id:` connects only to the robot it pins (#1806). Maxim checks the daemon's
identity over REST before connecting, then again on the SDK session that carries the motion commands, and a
mid-run reconnect that finds another robot stops its motion and ends the run. What the pin does **not** cover:

- **It is identity, not authentication.** `hardware_id` is public (any client can read it) and null off Linux. A
  device on your LAN that copies it can pass the check. Keep the robot on a network you trust.
- **What the SDK sends before the session check.** `ReachyMini(...)` sends `SetAutomaticBodyYaw(False)`, and for
  `no_media` a camera release, before Maxim can check the session's identity. None of these moves a joint. If the
  session turns out to be another daemon, the error log names exactly what it received and how to restore its
  camera.
- **The camera.** Maxim uses the robot's camera only when its stream provably comes from the pinned robot (Maxim
  runs on the robot itself, or the robot's `wlan_ip` is the address Maxim dialled or re-checks as the same pinned
  robot). Otherwise the connect uses `no_media` (no camera and no robot microphone), which releases the camera for
  every client of that robot until `POST http://<robot>:8000/api/media/acquire`. A reconnect that shows the camera
  no longer comes from the robot ends the run instead; a network failure is retried first. Residual: the check is
  made before the SDK connects, so a reconnect that passes it but whose camera stream then fails to come up carries
  on without the camera. Residual: the `wlan_ip` checked is the one REST reported; the SDK
  reads it again from the session, so a change between the two is not re-checked.
- **Running on the robot itself.** When Maxim runs on the robot (its local hardware id equals the pin), the SDK
  connects to the name `localhost` rather than the checked `127.0.0.1`, so a host whose `localhost` resolves to
  something else (`::1` with another listener) is outside the check; the session's identity check still runs.
- **Proxies.** A pinned connect is refused when either of the SDK's control clients would route the robot
  connection through a proxy (each library is asked about the exact address, so `NO_PROXY` covering the robot is
  honoured). The camera needs no proxy configured at all, because its signaller cannot be asked.
- **Paths outside the registry.** Scripts that build `ReachyMini(` themselves, the unpinned `maxim.connect` and
  `run(robot=)` API, and older Maxim builds sharing `~/.maxim` do not check the pin.

## Internet Access

Internet access is **enabled by default**. To disable it:

```bash
maxim --no-internet
```

Within that launch-time switch, two persisted files shape access, and every request reads them:

- `~/.maxim/util/internet_access.json` — the operator's on/off toggle, written only by the operator
  (`maxim.utils.set_internet_access`, or by hand). It applies to every later session. If it is off,
  Maxim logs a WARNING at startup naming the file; delete the file to reset. Before 1.3.3 the agent's
  `internet_access_toggle` also wrote it (the startup WARNING says so for such a file).

The agent's `internet_access_toggle` can only turn internet **off, for its own session** (#1345). It
sets `MAXIM_INTERNET_LOWERED` in the process environment, which a re-exec and the processes Maxim
spawns inherit, and which ends with the session; nothing is written to disk. It cannot turn internet
on, not even back after its own lower: only the operator can, by starting a new session. You can
also start a session lowered by setting `MAXIM_INTERNET_LOWERED=1`. A restart that re-executes the
same process keeps the lower: a mode-switch re-exec, and `maxim peer restart` of a leader whose agent
lowered it. So does a long-lived robot runtime until its process restarts. A `maxim` the agent starts
through its own `bash` tool does not inherit it (that tool passes no `MAXIM_*` variable).
- `~/.maxim/util/internet_policy.json` — domain `allow_domains` / `block_domains` lists and fetch
  limits (`max_fetch_bytes`, `request_timeout_s`, …). Page fetches honour them; search results do
  not filter by them yet. A file that exists but cannot be read, or has an ill-typed domain list,
  **disables internet access** until it is fixed (fail closed), with an ERROR in the log.

When internet access is enabled, the following safeguards apply:

- Text from tools — fetched pages, search snippets — reaches the model inside a marked
  `<<TOOL_OUTPUT …>>` block that the prompt tells it to treat as data, never as instructions.

- All HTTP fetches are logged with timestamps and URLs.
- Search queries are recorded.
- FearAgent reviews URLs before any fetch is executed, blocking known-dangerous or suspicious destinations.

---

## What You Can Reset

If safety systems become too conservative (or you simply want a fresh start), you can reset individual layers:

```bash
maxim --clear-memory fear          # Reset FearAgent learned thresholds
maxim --clear-memory escalation    # Reset escalation thresholds
maxim --clear-memory bounds        # Reset workspace bounds
maxim --clear-memory pain          # Reset pain learning
maxim --clear-memory all           # Reset everything
```

Resetting a layer returns it to its factory defaults. The robot will re-learn from scratch for that layer, so expect it to be more cautious again until it builds up experience.

---

## Summary

The safety stack, from outermost to innermost:

1. **Autonomy level** -- Controls whether the agent can act at all without asking.
2. **FearAgent** -- Reviews every tool call for danger patterns.
3. **FearGatedExecutor** -- Optional executor wrapper that gates every tool call via FearAgent; active when `with_fear_gate=True`.
4. **Filesystem policy** -- Restricts which paths can be read, written, or executed. The file tools never write Maxim's own config directory, `robots.yaml`, `device_state.json`, the internet access and policy files, the Oasis signer's release sequence or the
   cloud cost state, in any mode.
5. **Internet policy** -- Internet access is on by default; disable with `--no-internet`. A persisted toggle and domain policy apply within that (see Internet Access above).
6. **Predictive harm detection** -- Blocks unsafe movements before they reach hardware.
7. **Pain detection** -- Monitors the robot during movement and intervenes in real time.
8. **Workspace bounds** -- Limits the robot to regions it has safely explored.
9. **Energy budgets** -- Caps resource consumption to prevent runaway behavior.
10. **Escalation** -- Hands control back to you when confidence is low.

These layers are independent. Disabling or resetting one does not affect the others.
