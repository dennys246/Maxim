#!/usr/bin/env python3
"""Every write of a call's identity is reviewed, and every ``role_scope`` wraps exactly one router call (#1227).

docs/plans/request_identity_1227_approach.md §3.9 (design pass 1 SF-3, pass 4 SF-2). An AST lint over every ``.py``
under ``src/`` and ``scripts/`` (``tests/`` is not scanned: tests bind identities on purpose).

**Two identity modules.** The request context (``RequestContext``, ``context_scope``, ``set_context``,
``new_request_context``, ``current_context``, ``_current_context``) lives in ``utils/http.py``; the role primitives
(``CallRole``, ``role_scope``, ``claim_call_role``, ``set_dispatch_role``, ``_RoleToken``, ``_current_role_token``,
``_dispatch_role``) live in the dependency-free ``utils/call_identity.py`` (#1227 review DNM-1: they must not pull
httpx into the router's import closure). Each rule below resolves its name in the module that defines it.

**Name resolution.** Per file, flow-insensitively (a lazy import inside a function counts for the whole file): every
``import``/``from … import`` (``as`` aliases, relative imports resolved against the file's package) and every plain
``name = <resolvable expression>`` assignment, so ``import maxim.utils.http as h``, ``from maxim.utils import http as
H``, ``from maxim.utils.call_identity import role_scope as rs`` and ``h2 = h`` all resolve. Inside either module its
own top-level names resolve to itself. A name ``utils/http.py`` imports from ``call_identity`` (read from http.py's
own imports: today ``CallRole`` and ``UNATTRIBUTED_AGENT_ID``) is a re-export, so ``from maxim.utils.http import
CallRole`` resolves to ``maxim.utils.call_identity.CallRole``. A ``from <either module> import *`` is a finding, and
so is any dynamic access to either module: ``getattr``/``setattr``/``hasattr``/``delattr``/``vars`` on it,
``.__dict__``, ``importlib.import_module``/``__import__`` or a subscript (``sys.modules[...]``) with its dotted name.

**Identity writes** (kinds), counted per ``(file, qualname)``, qualname the innermost enclosing def/class (nested defs
``.<locals>.``; ``<module>`` at top level):

- a call to ``set_context``, ``context_scope``, ``new_request_context``, ``RequestContext`` (direct construction),
  ``set_dispatch_role``, ``claim_call_role`` or ``_RoleToken``; a LOAD of one that is not a call's callee counts as
  the same kind (``Thread(target=http.set_context, …)``, ``fn = cs``);
- ``_current_context.set``, ``_current_role_token.set``, ``_dispatch_role.set``;
- ``replace``: ``dataclasses.replace``/``copy.replace``/``.__replace__`` with a keyword naming a ``RequestContext``
  field, or whose first argument is ``current_context()`` (directly, or a name bound from it in the same def);
- ``context=``: an explicit ``context=`` keyword to any ``utils.http`` function (``http.post(..., context=c)``; a
  ``call_identity`` function takes no context);
- ``copy_context``: ``contextvars.copy_context()``; ``Context``: ``contextvars.Context()``;
- ``Context.run``: a ``.run`` load on a name bound from either in the same def, on one of those calls directly, or
  ``contextvars.Context.run``.

Each needs an ``ALLOWLIST`` entry, keyed ``(file, qualname)``, with an EXACT count per kind and a reason: more hits
than the count fails, and fewer fails as stale, so the list only changes by being edited.

**``role_scope``** (never allowlisted): every call is the SOLE item of a ``with`` with no ``as``; its one positional
argument is ``CallRole.<MEMBER>`` (members read from ``utils/call_identity.py``) or ``self.role``/``self._role``,
never a string or any other expression; and its body is exactly one of two shapes:

1. one statement (an expression, ``return``, assignment or annotated assignment) whose value is a call to an attribute
   named in ``ROUTER_METHODS`` (derived from ``models/language/router.py``: ``LLMRouter``'s public methods that reach
   ``_complete_text``, plus ``_complete_text``), on a receiver chain of Names and Attributes only, with no Call node in
   its arguments or its assignment targets (build the prompt before the ``with``);
2. exactly ``<name> = contextvars.copy_context()``, at an allowlisted copy site, whose name is ``.run`` exactly once in
   that def (a requeue re-enters the scope, never a stored Context, note §3.2 pass 6 NIT-B).

**``ROLE_SITES``** (review SF-3, #1879): every ``role_scope(CallRole.<MEMBER>)`` site is pinned by ``(file, qualname)``
to ``(member, count)``, so a literal role cannot change, a new literal site appear, or a second scope join an
already-pinned def, without a reviewed edit. A site missing from the table, one binding a different member, more
sites in the def than the count, and fewer (stale, including none) are each a finding. ``self.role``/``self._role``
sites are not pinned: their constructors type-check the role, and the constructor pins below fix what they get.

**Role constructors** (#1879): read from the tree outside ``utils/call_identity.py``. Watched: a class whose
``__init__`` takes a ``CallRole``-annotated parameter, or whose body declares a ``CallRole`` field (a dataclass or
NamedTuple, positional in field order); a def named in ``ROLE_KEYWORDS`` (``create_full_agent``'s ``fear_role``, typed
``Any``); and, to a fixed point, a class whose base is watched (a subclass forwarding ``**kw``) and a module-level
``Alias = <watched>`` (``AgenticMaximAgent = MaximAgent``). Only ``__init__`` and listed defs: a function with a
CallRole parameter is called by a name that collides with unrelated methods. The derived set, with why each is
watched, is printed every run (``role constructor <callee>: <file>::<def> …``), and every finding below names it.
A call is matched by its resolved or bare last name (a same-named callee elsewhere fails closed: more hits) and
judged on its role keyword:

- ``CallRole.<MEMBER>`` is pinned in ``ROLE_CTOR_SITES``, ``(file, qualname, callee)`` → ``{member: count}``, with the
  same four findings as ``ROLE_SITES``, and the unpinned finding names the entry to add;
- anything else (``role=role``, ``role=self._role``) is refused unless ``ROLE_CTOR_PASSTHROUGH`` lists
  ``(file, qualname, callee)`` → ``(count, reason)`` with the exact count (a forwarded role is reviewed once, where
  it is forwarded);
- the role passed positionally, or a ``*``/``**`` splat that could carry it with no explicit keyword, is a shape
  finding (never allowlisted): pass it by name;
- no role at all is not a finding: the required keyword makes it a ``TypeError``, and the optional ones are ``None``
  only without an LLM (each constructor refuses a non-CallRole when it has one).

A watched callee loaded as a VALUE (``functools.partial(LLMWorker, role=…)``, a registry entry, an argument) is a
finding unless ``ROLE_CTOR_VALUES`` lists it (its call is invisible here); a class base, ``<Class>.<attr>`` and the
module-level alias statement are not value uses. Writing ``.role``/``._role`` (assignment, or ``setattr`` /
``<x>.__setattr__`` with the literal name) outside a watched class's own ``__init__`` setting ``self``'s is a finding
unless ``ROLE_ATTR_WRITES`` lists it; the match is by attribute name, so a string-constant value (``cfg.role =
"companion"``, a chat or mesh role) is skipped. Both lists are exact-count with a reason, and a count below 1 is refused, as in ``ROLE_CTOR_PASSTHROUGH``.

**Accepted blind spots:** ``exec``/``eval`` and computed strings (``setattr(x, name, …)`` with a computed name,
``getattr``/``importlib.import_module`` reaching a constructor); a role written as ``obj.__dict__["role"] = …`` or
``vars(obj).update(role=…)``; a ``RequestContext`` replaced with only a ``**``
splat through a name not bound from ``current_context()``; ``context=`` passed inside a ``**`` splat; a receiver name
in shape 1 that is not a router (matched by method name only: the router's own token claim is the runtime backstop,
note §3.2, so a scope around a helper still refuses); a local shadowing an imported name (fails closed: more hits);
a role hardcoded in ``super().__init__(role=…)`` or ``<Class>.__init__(self, role=…)`` inside a subclass; and
``cls(...)`` / ``type(self)(...)`` in an alternate constructor. ``tests/`` is not scanned: tests build components with
whatever role they exercise.

Exits: 0 clean; 1 a finding or a stale allowlist entry; 2 a file that does not parse or a derivation that fails.
Positive control: ``tests/unit/test_lint_request_identity.py``.
"""

from __future__ import annotations

import ast
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAN_DIRS = ("src", "scripts")
HTTP = "maxim.utils.http"
HTTP_FILE = "src/maxim/utils/http.py"
IDENT = "maxim.utils.call_identity"
IDENT_FILE = "src/maxim/utils/call_identity.py"
ROUTER_FILE = "src/maxim/models/language/router.py"
MODULES = (HTTP, IDENT)  # the two identity modules: dynamic access to either is refused
MODULE_FILES = {HTTP: HTTP_FILE, IDENT: IDENT_FILE}

# (module, member) -> the write kind it is. The request context lives in utils/http.py; the role primitives in
# utils/call_identity.py (#1227 review DNM-1: they must not pull httpx into the router's import closure).
WRITE_FUNCS = frozenset(
    {
        (HTTP, "set_context"),
        (HTTP, "context_scope"),
        (HTTP, "new_request_context"),
        (HTTP, "RequestContext"),
        (IDENT, "set_dispatch_role"),
        (IDENT, "claim_call_role"),
        (IDENT, "_RoleToken"),
    }
)
RAW_VARS = frozenset({(HTTP, "_current_context"), (IDENT, "_current_role_token"), (IDENT, "_dispatch_role")})
ROLE_ATTRS = frozenset({"role", "_role"})
DYNAMIC_CALLS = frozenset({"getattr", "setattr", "hasattr", "delattr", "vars"})
NEVER_ALLOWLISTED = frozenset({"role_scope", "dynamic", "star-import"})

# (file, qualname) -> ({kind: exact count}, reason). Built from the tree as it stood when #1227 part D landed; every
# entry was read. A new writer adds an entry here in a reviewed diff.
_H = "src/maxim/utils/http.py"
_I = "src/maxim/utils/call_identity.py"
_W = "src/maxim/agents/llm_worker.py"
_R = "src/maxim/models/language/router.py"
_T = "src/maxim/models/language/types.py"
_P = "src/maxim/models/language/maxim_peer_backend.py"
_O = "src/maxim/simulation/orchestrator.py"
_HEADERS = "an unbound outbound request's header context (``context or current_context() or new_request_context()``)"
ALLOWLIST: dict[tuple[str, str], tuple[dict[str, int], str]] = {
    # utils/http.py: the request-context primitives themselves
    (_H, "new_request_context"): ({"RequestContext": 1}, "the RequestContext factory"),
    (_H, "set_context"): ({"_current_context.set": 1}, "the one raw write of the bound context"),
    (_H, "_ContextScope.__enter__"): ({"set_context": 1}, "context_scope's implementation"),
    # utils/call_identity.py: the role primitives themselves
    (_I, "role_scope"): ({"_RoleToken": 1, "_current_role_token.set": 1}, "role_scope's implementation"),
    (_I, "set_dispatch_role"): ({"_dispatch_role.set": 1}, "the router's per-dispatch verdict binding"),
    (_H, "_build_headers"): ({"new_request_context": 1}, _HEADERS),
    (_H, "request"): ({"new_request_context": 1}, _HEADERS),
    (_H, "fetch_url"): ({"new_request_context": 1}, _HEADERS),
    (_H, "stream_post"): ({"new_request_context": 1}, _HEADERS),
    # the router: the claim at its one dispatch entry, and the abandonable helper's copy (run once, by its thread)
    (_R, "LLMRouter._complete_text"): (
        {"claim_call_role": 1, "set_dispatch_role": 1},
        "``call_identity``'s token claim and verdict, in the caller's context, before any copy (note §3.2)",
    ),
    (_R, "LLMRouter._complete_text_abandonable"): (
        {"copy_context": 1, "Context.run": 1},
        "the abandonable helper's copy: the cancel event and the bound identity ride into its one thread",
    ),
    # the LLMWorker's timed call (in turn/timeout.py since B2 #1352): its role-scoped copy, run once on its own call
    # thread (#1902), and the pool job's re-entry
    ("src/maxim/turn/timeout.py", "TimedCaller.call_with_timeout"): (
        {"copy_context": 1, "Context.run": 1},
        "the timed call's role_scope'd copy (the caller's constructor-checked role), run once on its own call thread "
        "(note §3.2, §3.4; #1902)",
    ),
    (_W, "LLMWorker._run_request"): (
        {"context_scope": 1},
        "the pool job re-enters the identity captured at submit_context (note §3.4)",
    ),
    # the request context's normalizer (in models/language/types.py since B2 #1352, out of agents/llm_worker.py)
    (_T, "_normalize_request_context"): (
        {"RequestContext": 1},
        "the ONLY dict-to-RequestContext bridge; agent_id/role come from the binding, never the dict (note §3.1)",
    ),
    # the peer backend passes the normalized context to the http client explicitly
    (_P, "_MaximPeerBackend.complete_with_usage"): (
        {"context=": 1},
        "the normalized context (``_normalize_request_context``) for the X-Maxim-* headers",
    ),
    (_P, "_MaximPeerBackend._stream_response"): (
        {"context=": 1},
        "the same normalized context, on the streaming path",
    ),
    # the bench binds its own fixed identity around each direct backend call (a sanctioned router bypass)
    ("src/maxim/bench/recovery_time.py", "run_recovery_benchmark"): (
        {"RequestContext": 1, "set_context": 1},
        "per-attempt bench identity for the X-Maxim-* headers (CLAUDE.md's sanctioned bench bypass)",
    ),
    # the agent_id boundaries (note §3.5, owner decision I9)
    ("src/maxim/agents/exec_agent.py", "ExecAgent._propose_goal_as_owner"): (
        {"context_scope": 1, "new_request_context": 1},
        "ExecAgent's long-lived worker binds its owning agent's id per task (note §3.5)",
    ),
    ("src/maxim/simulation/sim_teardown.py", "run_roundup"): (
        {"context_scope": 1, "new_request_context": 1},
        "the roundup runs after every other scope closed, on the orchestrator's id (note §7a)",
    ),
    ("src/maxim/runtime/bootstrap.py", "_loop_identity_scope"): (
        {"context_scope": 1, "new_request_context": 1},
        "the loop seam binds identity= for the loop's thread",
    ),
    ("src/maxim/runtime/agent_pool.py", "AgentPool._scoped_turn"): (
        {"context_scope": 1, "new_request_context": 1},
        "an NPC turn binds the NPC's agent_id",
    ),
    (_O, "_sim_orchestrator_scope"): (
        {"context_scope": 1, "new_request_context": 1},
        "the orchestrator main thread's agent_id=sim_orchestrator, per pre-loop block",
    ),
    (_O, "start_simulation_mode"): (
        {"context_scope": 1, "new_request_context": 1},
        "the orchestrator's own loop under agent_id=sim_orchestrator",
    ),
    (_O, "_run_sim_aut"): (
        {"context_scope": 1, "new_request_context": 1},
        "the AUT thread binds the stamped AUT id (_aut_agent_id, note §3.7 pass 4 SF-1; moved out of "
        "start_simulation_mode's nested _aut_worker by #1840 PR 7)",
    ),
    ("src/maxim/simulation/tools.py", "SpawnSubSimulationTool._run_sub_simulation"): (
        {"new_request_context": 1},
        "the sub-AUT's context, built on the spawning thread to keep the parent session_id",
    ),
    ("src/maxim/simulation/tools.py", "SpawnSubSimulationTool._run_sub_simulation.<locals>._sub_aut"): (
        {"context_scope": 1},
        "the sub-AUT thread binds its own agent_id (a Thread copies no contextvars)",
    ),  # the coding-agent line's recording proxy (P0): a request boundary in a separate process
    ("scripts/recording_proxy.py", "_make_handler.<locals>.Handler._caller_scope"): (
        {"context_scope": 1, "new_request_context": 1},
        "binds only the forwarding caller's X-Maxim-Request-Id (validated), so the proxy's http log line joins its "
        "record; the proxy's endpoint is not internal, so no X-Maxim-* header is added from it",
    ),
}


# (file, qualname) -> (the CallRole member its ``role_scope(CallRole.<MEMBER>)`` binds, how many such scopes the def
# holds) (#1227 review SF-3, #1879). Every literal-role site is pinned here, so a role cannot change, a new literal
# site appear, or a second scope join a pinned def, without a reviewed edit; a site missing, a different member, a
# count over or under (stale) is a finding. ``self.role``/``self._role`` sites are not pinned here: their
# constructors type-check the role, and ROLE_CTOR_SITES pins what each construction passes.
ROLE_SITES: dict[tuple[str, str], tuple[str, int]] = {
    ("src/maxim/runtime/agent_pool.py", "AgentPool._generate_llm_response"): ("NPC", 1),  # an NPC's in-character line
    ("src/maxim/simulation/narrator.py", "generate_scene_manifest"): ("NARRATOR", 1),  # world generation (B0 D)
    ("src/maxim/simulation/plan_arc_bridge.py", "bridge_and_compress"): ("NARRATOR", 1),  # the world's arc bridge
    ("src/maxim/simulation/report.py", "analyze_simulation"): ("NARRATOR", 1),  # the post-sim roundup (owner I7)
    # research mode is a standalone agent, not a sim's AUT
    ("src/maxim/simulation/research_agents.py", "WriterAgent._generate_prose"): ("AGENT", 1),
    ("src/maxim/simulation/research_agents.py", "ReviewerAgent._review_section"): ("AGENT", 1),
    ("src/maxim/simulation/research_agents.py", "ReviewerAgent._determine_verdict"): ("AGENT", 1),
}

# Role-taking defs whose role parameter is not annotated ``CallRole`` (so the derivation cannot see it): def name ->
# the keyword that carries the role. A def found in the tree is watched exactly like a derived constructor.
ROLE_KEYWORDS: dict[str, str] = {
    "create_full_agent": "fear_role",  # typed Any: create_full_agent refuses a non-CallRole when fear_llm= is given
    "generate_scenario": "role",  # B0b G7: a plain def whose role= reaches the router through _ScenarioLLM
}

# (file, qualname, callee) -> {the CallRole member a ``role=CallRole.<MEMBER>`` passes: how many such calls} (#1879).
# The callee is the class for a constructor (``LLMWorker``), the def name otherwise (``create_full_agent``). A dict,
# not one member: a qualname may build workers for two roles.
_ORCH = "src/maxim/simulation/orchestrator.py"
_AUT_BUILD = "src/maxim/simulation/sim_aut_build.py"  # start_simulation_mode's P1, moved (the build_aut slice)
_AGENTIC = "src/maxim/embodied_runtime/agentic_runtime.py"
ROLE_CTOR_SITES: dict[tuple[str, str, str], dict[str, int]] = {
    # the operator's own agent, outside any simulation: the API run, the CLI, the console talk loop, the robot
    ("src/maxim/api.py", "_build_run_agent", "MaximAgent"): {"AGENT": 1},
    ("src/maxim/api.py", "_start_run_worker", "LLMWorker"): {"AGENT": 1},
    ("src/maxim/cli.py", "_cli_agentic_agent", "MaximAgent"): {"AGENT": 1},
    ("src/maxim/cli.py", "_cli_agentic_llm_worker", "LLMWorker"): {"AGENT": 1},
    ("src/maxim/cli.py", "_handle_generate_simulation", "generate_scenario"): {
        "AGENT": 1
    },  # maxim --generate-simulation
    ("src/maxim/console/handle.py", "MaximHandle._ensure_talk_loop", "LLMWorker"): {"AGENT": 1},
    ("src/maxim/console/handle.py", "MaximHandle._launch_talk_loop", "MaximAgent"): {"AGENT": 1},
    (_AGENTIC, "AgenticRuntimeMixin._build_agentic_llm_worker", "LLMWorker"): {"AGENT": 1},
    (_AGENTIC, "AgenticRuntimeMixin._start_agentic_runtime", "MaximAgent"): {"AGENT": 1},
    # the world: the DM, the campaign narrator, the orchestrator's own cognition and worker
    ("src/maxim/simulation/campaign_runner.py", "run_dm_campaign", "DMRuntime"): {"NARRATOR": 1},
    ("src/maxim/simulation/generative_runner.py", "_build_campaign_narrator", "Narrator"): {"NARRATOR": 1},
    (_ORCH, "start_simulation_mode", "MaximAgent"): {"NARRATOR": 1},
    # the agent under test: its cognition, its fear gate, its imagination, its worker, its sub-sim tool;
    # start_simulation_mode builds the orchestrator's LLMWorker, sim_aut_build's _build_aut_llm the AUT's
    ("src/maxim/simulation/minecraft_harness.py", "run_minecraft_aut", "MaximAgent"): {"AUT": 1},
    (_AUT_BUILD, "_aut_maxim_agent", "MaximAgent"): {"AUT": 1},
    (_AUT_BUILD, "_build_aut_llm", "LLMWorker"): {"AUT": 1},
    (_ORCH, "_fear_gate_aut_executor", "FearAgent"): {"AUT": 1},
    (_ORCH, "start_simulation_mode", "EntityDesigner"): {"AUT": 1},
    (_ORCH, "start_simulation_mode", "LLMWorker"): {"NARRATOR": 1},
    (_ORCH, "start_simulation_mode", "SpawnSubSimulationTool"): {"AUT": 1},
}

# (file, qualname, callee) -> (exact count, reason) for a role keyword that is NOT a ``CallRole.<MEMBER>`` literal: a
# role forwarded from the caller. Fail-closed (#1879 decision): any other non-literal role is a finding.
_SUB = "the sub-AUT's component takes the spawning tool's role (SpawnSubSimulationTool's own role= is pinned above)"
ROLE_CTOR_PASSTHROUGH: dict[tuple[str, str, str], tuple[int, str]] = {
    (_W, "LLMWorker.__init__", "TimedCaller"): (
        1,
        "the worker's timed call (turn/timeout.py, B2 #1352) runs under the worker's own constructor-checked role",
    ),
    ("src/maxim/agents/exec_agent.py", "ExecAgent._ensure_llm_worker", "LLMWorker"): (
        1,
        "ExecAgent's own worker thinks under ExecAgent's constructor-checked role",
    ),
    ("src/maxim/agents/maxim_agent.py", "MaximAgent.__init__", "ExecAgent"): (
        1,
        "MaximAgent forwards its required role= to its ExecAgent; every MaximAgent construction is pinned above",
    ),
    ("src/maxim/runtime/agent_factory.py", "_wrap_fear_gate", "FearAgent"): (
        1,
        "create_full_agent's fear_role= (watched via ROLE_KEYWORDS), refused unless a CallRole when fear_llm= is given",
    ),
    ("src/maxim/simulation/simulation_generator.py", "generate_scenario", "_ScenarioLLM"): (
        1,
        "generate_scenario's required role= (B0b G7), watched via ROLE_KEYWORDS: each caller's role is pinned or listed",
    ),
    ("src/maxim/simulation/tools.py", "GenerateScenarioTool.execute", "generate_scenario"): (
        1,
        "GenerateScenarioTool's constructor-checked role (a watched constructor, so any construction is pinned)",
    ),
    ("src/maxim/simulation/foundry.py", "generate_candidates", "EntityDesigner"): (
        1,
        "CallRole.NARRATOR (world assets, note §7a) when a router is given, None with no LLM (EntityDesigner's rule)",
    ),
    ("src/maxim/simulation/tools.py", "SpawnSubSimulationTool._run_sub_simulation", "MaximAgent"): (1, _SUB),
    ("src/maxim/simulation/tools.py", "SpawnSubSimulationTool._run_sub_simulation", "FearAgent"): (1, _SUB),
    ("src/maxim/simulation/tools.py", "SpawnSubSimulationTool._run_sub_simulation", "LLMWorker"): (1, _SUB),
}


class DeriveError(Exception):
    """A table this lint reads from the tree (CallRole, RequestContext's fields, the router's methods) is missing."""


@dataclass(frozen=True)
class Hit:
    """One counted site. SHAPE-FROZEN at 1.0 (CC3): lint-internal, never persisted or sent."""

    file: str
    qualname: str
    kind: str
    line: int
    detail: str = ""


@dataclass
class Report:
    hits: list[Hit] = field(default_factory=list)
    shape: list[Hit] = field(default_factory=list)  # role_scope / dynamic / star-import findings (never allowlisted)
    role_sites: list[Hit] = field(default_factory=list)
    role_literals: list[Hit] = field(default_factory=list)  # the CallRole.<MEMBER> sites, detail = MEMBER
    # role-constructor calls (#1879): kind = the callee, detail = ``<keyword>=<expression as written>``
    ctor_literals: list[Hit] = field(default_factory=list)  # ``role=CallRole.<MEMBER>``
    ctor_dynamic: list[Hit] = field(default_factory=list)  # any other role expression (a forwarded role)
    ctor_values: list[Hit] = field(default_factory=list)  # a watched callee used as a value, detail = the expression
    role_attr_writes: list[Hit] = field(default_factory=list)  # ``x.role = ...`` / setattr(x, "role", ...), kind = attr
    role_ctors: dict[str, str] = field(default_factory=dict)  # watched callee -> why it is watched (its origin)
    files: int = 0
    router_methods: frozenset[str] = frozenset()


# (file, qualname, callee) -> (exact count, reason) for a watched role constructor loaded as a VALUE rather than
# called (``functools.partial(LLMWorker, role=…)``, a registry entry, an argument): its eventual call is invisible to
# this lint, so each one is reviewed here (#1879 fold, fail-closed).
ROLE_CTOR_VALUES: dict[tuple[str, str, str], tuple[int, str]] = {}

# (file, qualname, attr) -> (exact count, reason) for ``x.role = …`` / ``x._role = …`` / ``setattr(x, "role", …)``
# outside a role constructor's own ``__init__`` setting ``self``'s (#1879 fold, fail-closed): none today.
ROLE_ATTR_WRITES: dict[tuple[str, str, str], tuple[int, str]] = {}


# ───────────────────────────── derivations ─────────────────────────────


def _parse_file(path: Path) -> ast.Module:
    try:
        return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError, UnicodeDecodeError) as e:
        raise DeriveError(f"{path}: cannot parse ({e})") from e


def _class(tree: ast.Module, name: str) -> ast.ClassDef:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise DeriveError(f"class {name} not found")


def derive_tables(root: Path) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """(CallRole members, RequestContext fields, ROUTER_METHODS) read from the tree's own source."""
    http_tree = _parse_file(root / HTTP_FILE)
    ident_tree = _parse_file(root / IDENT_FILE)
    members = frozenset(
        t.id
        for node in _class(ident_tree, "CallRole").body
        if isinstance(node, ast.Assign)
        for t in node.targets
        if isinstance(t, ast.Name)
    )
    fields = frozenset(
        node.target.id
        for node in _class(http_tree, "RequestContext").body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
    )
    router = _class(_parse_file(root / ROUTER_FILE), "LLMRouter")
    methods = {n.name: n for n in router.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    if "_complete_text" not in methods:
        raise DeriveError("LLMRouter._complete_text not found")
    calls = {
        name: {
            c.func.attr
            for c in ast.walk(fn)
            if isinstance(c, ast.Call)
            and isinstance(c.func, ast.Attribute)
            and isinstance(c.func.value, ast.Name)
            and c.func.value.id == "self"
        }
        for name, fn in methods.items()
    }
    reaches: set[str] = {"_complete_text"}
    changed = True
    while changed:
        changed = False
        for name, callees in calls.items():
            if name not in reaches and callees & reaches:
                reaches.add(name)
                changed = True
    router_methods = frozenset(n for n in reaches if not n.startswith("_")) | {"_complete_text"}
    if not members or not fields or len(router_methods) < 2:
        raise DeriveError(f"empty table: CallRole={sorted(members)} fields={sorted(fields)} router={router_methods}")
    return members, fields, router_methods


# ───────────────────────────── name resolution ─────────────────────────────


def _module_of(rel: str) -> tuple[str | None, bool]:
    """(dotted module, is_package) for a file under src/, else (None, False)."""
    parts = Path(rel).with_suffix("").parts
    if parts[0] != "src":
        return None, False
    parts = parts[1:]
    if parts[-1] == "__init__":
        return ".".join(parts[:-1]), True
    return ".".join(parts), False


def _absolute(rel: str, module: str | None, level: int) -> str | None:
    if level == 0:
        return module
    mod, is_pkg = _module_of(rel)
    if mod is None:
        return None
    base = mod.split(".") if is_pkg else mod.split(".")[:-1]
    if level - 1 > len(base):
        return None
    base = base[: len(base) - (level - 1)]
    return ".".join(base + ([module] if module else []))


_TRACKED_ROOTS = ("maxim", "contextvars", "dataclasses", "copy", "importlib")


def _tracked(dotted: str) -> bool:
    return dotted.split(".")[0] in _TRACKED_ROOTS


class Names:
    """Local name -> dotted path, for the names this lint cares about."""

    def __init__(self, rel: str, tree: ast.Module) -> None:
        self.alias: dict[str, str] = {}
        self.star: list[ast.ImportFrom] = []
        mod, _ = _module_of(rel)
        if mod in MODULES:
            for stmt in tree.body:
                for name in _bound_names(stmt):
                    self.alias[name] = f"{mod}.{name}"
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if not _tracked(a.name):
                        continue
                    if a.asname:
                        self.alias[a.asname] = a.name
                    else:
                        root = a.name.split(".")[0]
                        self.alias[root] = root
            elif isinstance(node, ast.ImportFrom):
                src = _absolute(rel, node.module, node.level)
                if src is None or not _tracked(src):
                    continue
                for a in node.names:
                    if a.name == "*":
                        if src in MODULES:
                            self.star.append(node)
                        continue
                    self.alias[a.asname or a.name] = f"{src}.{a.name}"
        assigns = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and len(n.targets) == 1]
        changed = True
        while changed:  # ``h2 = h``: a plain re-binding of a resolvable name, to a fixed point
            changed = False
            for n in assigns:
                t = n.targets[0]
                if isinstance(t, ast.Name) and t.id not in self.alias:
                    dotted = self.resolve(n.value)
                    if dotted is not None:
                        self.alias[t.id] = dotted
                        changed = True

    def resolve(self, expr: ast.AST) -> str | None:
        if isinstance(expr, ast.Name):
            return self.alias.get(expr.id)
        if isinstance(expr, ast.Attribute):
            base = self.resolve(expr.value)
            return f"{base}.{expr.attr}" if base is not None else None
        return None


def _bound_names(node: ast.stmt) -> list[str]:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, ast.Assign):
        return [t.id for t in node.targets if isinstance(t, ast.Name)]
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return [node.target.id]
    return []


def _member(dotted: str | None, reexports: dict[str, str]) -> tuple[str, str] | None:
    """``(HTTP, "set_context")`` for ``maxim.utils.http.set_context``, ``(IDENT, "role_scope")`` for
    ``maxim.utils.call_identity.role_scope``; the rest of the path for a deeper one. A name http.py re-exports from
    call_identity (``maxim.utils.http.CallRole``) resolves to call_identity first."""
    if dotted is None:
        return None
    if dotted.startswith(HTTP + "."):
        head, _, rest = dotted[len(HTTP) + 1 :].partition(".")
        if head in reexports:
            dotted = reexports[head] + (f".{rest}" if rest else "")
    for mod in MODULES:
        if dotted.startswith(mod + "."):
            return mod, dotted[len(mod) + 1 :]
    return None


def _raw_set(member: tuple[str, str] | None) -> str | None:
    """``_current_context.set`` for ``(HTTP, "_current_context.set")``: a raw write of an identity contextvar."""
    if member is None or not member[1].endswith(".set"):
        return None
    var = member[1][: -len(".set")]
    return member[1] if (member[0], var) in RAW_VARS else None


# ───────────────────────────── the visitor ─────────────────────────────


def _mentions_callrole(annotation: ast.AST | None) -> bool:
    """An annotation naming ``CallRole`` (``CallRole``, ``CallRole | None``, ``'CallRole'``, ``ci.CallRole``)."""
    if annotation is None:
        return False
    for n in ast.walk(annotation):
        if isinstance(n, ast.Name) and n.id == "CallRole" or isinstance(n, ast.Attribute) and n.attr == "CallRole":
            return True
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and "CallRole" in n.value:
            return True
    return False


@dataclass(frozen=True)
class Ctor:
    """A watched role constructor. SHAPE-FROZEN at 1.0 (CC3): lint-internal, never persisted or sent."""

    specs: frozenset[tuple[str, int | None]]  # (role keyword, positional index after self, or None if keyword-only)
    origin: str  # "src/…/llm_worker.py::LLMWorker.__init__ takes a CallRole", shown in every finding


def _terminal(expr: ast.AST, names: Names) -> str | None:
    """The last name of a callee or base: through the file's imports when they resolve, else as written."""
    dotted = names.resolve(expr)
    if dotted:
        return dotted.rpartition(".")[2]
    return getattr(expr, "id", None) or getattr(expr, "attr", None)


def _role_params(fn: ast.FunctionDef | ast.AsyncFunctionDef, keyword: str | None, method: bool) -> set:
    """(name, positional index or None) of ``fn``'s CallRole-annotated parameters, or the one named ``keyword``."""
    positional = [*fn.args.posonlyargs, *fn.args.args]
    if method and positional and positional[0].arg in ("self", "cls"):
        positional = positional[1:]
    return {
        (arg.arg, i)
        for i, arg in [*enumerate(positional), *((None, a) for a in fn.args.kwonlyargs)]
        if (keyword is None and _mentions_callrole(arg.annotation)) or arg.arg == keyword
    }


def _class_role_specs(cls: ast.ClassDef) -> tuple[set, str]:
    """A class's own role parameters: its ``__init__``'s CallRole parameters, else its CallRole-annotated body fields
    (a dataclass or NamedTuple, positional in field order)."""
    init = next(
        (n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "__init__"), None
    )
    if init is not None:
        return _role_params(init, None, True), f"{cls.name}.__init__ takes a CallRole"
    fields = [
        n
        for n in cls.body
        if isinstance(n, ast.AnnAssign)
        and isinstance(n.target, ast.Name)
        and "ClassVar" not in ast.unparse(n.annotation)
    ]
    specs = {(f.target.id, i) for i, f in enumerate(fields) if _mentions_callrole(f.annotation)}  # type: ignore[union-attr]
    return specs, f"{cls.name} has a CallRole field"


def derive_role_ctors(trees: dict[str, ast.Module], keywords: dict[str, str]) -> dict[str, Ctor]:
    """Every watched role constructor, read from the tree (outside ``utils/call_identity.py``, whose primitives the
    write rules cover): a class whose ``__init__`` takes a CallRole parameter or whose body declares a CallRole field;
    a def named in ``keywords`` with that parameter; then, to a fixed point, a class whose base is watched (a subclass
    forwarding ``**kw``) and a module-level ``Alias = <watched>`` (``AgenticMaximAgent = MaximAgent``). Only ``__init__``
    and listed defs: a function or method with a CallRole parameter is called by its name, which collides with
    unrelated methods (``submit``), so it is bound at the call with ``role_scope`` instead."""
    found: dict[str, tuple[set, list[str]]] = {}

    def add(callee: str, specs: set, origin: str) -> None:
        entry = found.setdefault(callee, (set(), []))
        entry[0].update(specs)
        if origin not in entry[1]:
            entry[1].append(origin)

    names: dict[str, Names] = {}
    classes: list[tuple[str, ast.ClassDef]] = []
    for rel, tree in trees.items():
        if rel == IDENT_FILE:
            continue
        names[rel] = Names(rel, tree)
        methods = {id(n) for c in ast.walk(tree) if isinstance(c, ast.ClassDef) for n in c.body}
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                classes.append((rel, node))
                specs, why = _class_role_specs(node)
                if specs:
                    add(node.name, specs, f"{rel}::{why}")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in keywords:
                specs = _role_params(node, keywords[node.name], id(node) in methods)
                if specs:
                    add(node.name, specs, f"{rel}::{node.name} takes {keywords[node.name]}= (ROLE_KEYWORDS)")
    changed = True
    while changed:
        changed = False
        for rel, cls in classes:
            for base in cls.bases:
                t = _terminal(base, names[rel])
                if t in found and t != cls.name and not found[t][0] <= found.get(cls.name, (set(), []))[0]:
                    add(cls.name, set(found[t][0]), f"{rel}::{cls.name} subclasses {t}")
                    changed = True
        for rel, tree in trees.items():
            for stmt in tree.body if rel in names else ():
                if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                    alias, t = stmt.targets[0].id, _terminal(stmt.value, names[rel])
                    if t in found and alias != t and not found[t][0] <= found.get(alias, (set(), []))[0]:
                        add(alias, set(found[t][0]), f"{rel}::{alias} aliases {t}")
                        changed = True
    return {c: Ctor(frozenset(specs), " and ".join(origins)) for c, (specs, origins) in found.items()}


class Visitor(ast.NodeVisitor):
    def __init__(self, rel: str, tree: ast.Module, tables: tuple, report: Report) -> None:
        self.rel = rel
        self.names = Names(rel, tree)
        self.members, self.fields, self.router_methods, self.reexports, self.role_ctors = tables
        self.report = report
        self.stack: list[tuple[str, bool]] = []  # (name, is_def)
        self.scopes: list[dict[str, set[str]]] = [self._bindings(tree)]
        self.callees: set[int] = set()
        self.module = tree
        self.defs: list[ast.AST] = []
        self.with_items: set[int] = set()
        # loads of a watched callee that are not a VALUE use: class bases, ``<Class>.<attr>`` receivers, and the
        # module-level ``Alias = <watched>`` statements the derivation already follows
        self.not_values: set[int] = {
            id(stmt.value)
            for stmt in tree.body
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)
        }
        for node in self.names.star:
            self._shape(node, "star-import", f"from {node.module} import * (names cannot be resolved)")

    # ---- scope bookkeeping
    @property
    def qualname(self) -> str:
        if not self.stack:
            return "<module>"
        out = ""
        for i, (name, _is_def) in enumerate(self.stack):
            if i == 0:
                out = name
            elif self.stack[i - 1][1]:
                out = f"{out}.<locals>.{name}"
            else:
                out = f"{out}.{name}"
        return out

    def _bindings(self, scope: ast.AST) -> dict[str, set[str]]:
        """Names bound in this def (not nested defs) from copy_context()/Context() ("ctx") or current_context()."""
        out: dict[str, set[str]] = {"ctx": set(), "current": set()}
        for node in _walk_scope(scope):
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
                value = node.value
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                if not isinstance(value, ast.Call):
                    continue
                dotted = self.names.resolve(value.func)
                kind = None
                if dotted in ("contextvars.copy_context", "contextvars.Context"):
                    kind = "ctx"
                elif _member(dotted, self.reexports) == (HTTP, "current_context"):
                    kind = "current"
                if kind:
                    out[kind].update(t.id for t in targets if isinstance(t, ast.Name))
        return out

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        for d in node.decorator_list:
            self.visit(d)
        for default in [*node.args.defaults, *node.args.kw_defaults]:
            if default is not None:  # annotations are not visited: a type is not a write
                self.visit(default)
        self.stack.append((node.name, True))
        self.scopes.append(self._bindings(node))
        self.defs.append(node)
        for stmt in node.body:
            self.visit(stmt)
        self.defs.pop()
        self.scopes.pop()
        self.stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef  # type: ignore[assignment]

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for d in node.decorator_list:
            self.visit(d)
        for b in node.bases:
            self.not_values.add(id(b))
            self.visit(b)
        self.stack.append((node.name, False))
        for stmt in node.body:
            self.visit(stmt)
        self.stack.pop()

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if isinstance(node.target, ast.Attribute) and node.value is not None:
            self._role_attr_write(node.target, node.target.value, node.target.attr, node.value)
        self.visit(node.target)
        if node.value is not None:
            self.visit(node.value)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for default in [*node.args.defaults, *node.args.kw_defaults]:
            if default is not None:
                self.visit(default)
        self.visit(node.body)

    def _m(self, expr: ast.AST) -> tuple[str, str] | None:
        return _member(self.names.resolve(expr), self.reexports)

    def _canon(self, expr: ast.AST) -> str | None:
        """The resolved dotted path, with an http re-export rewritten to its defining module."""
        m = self._m(expr)
        return f"{m[0]}.{m[1]}" if m is not None else self.names.resolve(expr)

    # ---- recording
    def _hit(self, node: ast.AST, kind: str, detail: str = "") -> None:
        self.report.hits.append(Hit(self.rel, self.qualname, kind, getattr(node, "lineno", 0), detail))

    def _shape(self, node: ast.AST, kind: str, detail: str) -> None:
        self.report.shape.append(Hit(self.rel, self.qualname, kind, getattr(node, "lineno", 0), detail))

    # ---- with role_scope(...)
    def _is_role_scope(self, expr: ast.AST) -> bool:
        return isinstance(expr, ast.Call) and self._m(expr.func) == (IDENT, "role_scope")

    def visit_With(self, node: ast.With | ast.AsyncWith) -> None:
        scoped = [i for i in node.items if self._is_role_scope(i.context_expr)]
        for item in scoped:
            self.with_items.add(id(item.context_expr))
            self._check_role_scope(node, item)
        self.generic_visit(node)

    visit_AsyncWith = visit_With  # type: ignore[assignment]

    def _check_role_scope(self, node: ast.With | ast.AsyncWith, item: ast.withitem) -> None:
        call = item.context_expr
        assert isinstance(call, ast.Call)
        arg_text = ", ".join(ast.unparse(a) for a in call.args) or "<none>"
        self.report.role_sites.append(Hit(self.rel, self.qualname, "role_scope", node.lineno, arg_text))
        if isinstance(node, ast.AsyncWith) or len(node.items) != 1 or item.optional_vars is not None:
            self._shape(node, "role_scope", "must be the sole item of a plain `with`, with no `as`")
        if len(call.args) != 1 or call.keywords or not self._role_arg_ok(call.args[0]):
            self._shape(node, "role_scope", f"argument must be CallRole.<MEMBER> or self.role/self._role: {arg_text}")
        elif not _is_self_role(call.args[0]):
            member = call.args[0].attr  # type: ignore[attr-defined]  (_role_arg_ok: a CallRole.<MEMBER> Attribute)
            self.report.role_literals.append(Hit(self.rel, self.qualname, "role literal", node.lineno, member))
        problem = self._body_problem(node.body)
        if problem:
            self._shape(node, "role_scope", problem)

    def _role_arg_ok(self, arg: ast.AST) -> bool:
        if not isinstance(arg, ast.Attribute):
            return False
        if isinstance(arg.value, ast.Name) and arg.value.id == "self":
            return arg.attr in ROLE_ATTRS
        return self._m(arg.value) == (IDENT, "CallRole") and arg.attr in self.members

    def _body_problem(self, body: list[ast.stmt]) -> str | None:
        if len(body) != 1:
            return f"body must be ONE statement (got {len(body)})"
        stmt = body[0]
        # shape 2: ``ctx = contextvars.copy_context()``
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and isinstance(stmt.value, ast.Call)
            and self.names.resolve(stmt.value.func) == "contextvars.copy_context"
        ):
            if stmt.value.args or stmt.value.keywords:
                return "copy_context() takes no arguments"
            name = stmt.targets[0].id
            runs = self._run_count(name)
            if runs != 1:
                return f"the copied context {name!r} must be .run exactly once in this def (found {runs})"
            return None
        # shape 1: one router call
        if isinstance(stmt, (ast.Expr, ast.Return)):
            value, targets = stmt.value, []
        elif isinstance(stmt, ast.Assign):
            value, targets = stmt.value, list(stmt.targets)
        elif isinstance(stmt, ast.AnnAssign):
            value, targets = stmt.value, [stmt.target]
        else:
            return f"body must be one router call or `ctx = contextvars.copy_context()` (got {type(stmt).__name__})"
        if not isinstance(value, ast.Call) or not isinstance(value.func, ast.Attribute):
            return "body must be a call to a router method (`<receiver>.<method>(...)`)"
        if value.func.attr not in self.router_methods:
            return f"`{value.func.attr}` is not a router dispatch method ({', '.join(sorted(self.router_methods))})"
        recv: ast.AST = value.func.value
        while isinstance(recv, ast.Attribute):
            recv = recv.value
        if not isinstance(recv, ast.Name):
            return "the receiver must be a chain of Names and Attributes (no call, subscript or literal)"
        for part in [*value.args, *value.keywords, *targets]:
            if any(isinstance(n, ast.Call) for n in ast.walk(part)):
                return "no call inside the router call's arguments or targets (build them before the `with`)"
        return None

    def _run_count(self, name: str) -> int:
        fn = self._current_def()
        return sum(
            1
            for n in _walk_scope(fn)
            if isinstance(n, ast.Attribute) and n.attr == "run" and isinstance(n.value, ast.Name) and n.value.id == name
        )

    def _current_def(self) -> ast.AST:
        return self.defs[-1] if self.defs else self.module

    # ---- calls and loads
    def visit_Call(self, node: ast.Call) -> None:
        self.callees.add(id(node.func))
        if isinstance(node.func, ast.Name) and node.func.id in ("isinstance", "issubclass") and len(node.args) == 2:
            kinds = node.args[1]
            for k in kinds.elts if isinstance(kinds, ast.Tuple) else [kinds]:
                self.callees.add(id(k))  # a type check reads the class, it does not build one
        dotted = self.names.resolve(node.func)
        member = _member(dotted, self.reexports)
        if member == (IDENT, "role_scope") and id(node) not in self.with_items:
            self._shape(node, "role_scope", "role_scope(...) used outside a `with` statement")
        elif member in WRITE_FUNCS:
            self._hit(node, member[1])  # type: ignore[index]
        elif _raw_set(member):
            self._hit(node, _raw_set(member) or "")
        if member is not None and member[0] == HTTP and any(k.arg == "context" for k in node.keywords):
            self._hit(node, "context=", member[1])
        if dotted == "contextvars.copy_context":
            self._hit(node, "copy_context")
        elif dotted == "contextvars.Context":
            self._hit(node, "Context")
        if self._is_replace(node, dotted):
            self._hit(node, "replace")
        self._check_dynamic_call(node, dotted)
        self._check_role_ctor(node, dotted)
        self._check_setattr(node)
        self.generic_visit(node)

    def _check_role_ctor(self, node: ast.Call, dotted: str | None) -> None:
        """A call to a role constructor (#1879): record its role keyword, or refuse a role it cannot see."""
        callee = _terminal(node.func, self.names) or ""
        ctor = self.role_ctors.get(callee)
        if ctor is None:
            return
        why = f"(watched because {ctor.origin})"
        for kw_name, pos in sorted(ctor.specs, key=str):
            kw = next((k for k in node.keywords if k.arg == kw_name), None)
            if kw is not None:
                v = kw.value
                literal = isinstance(v, ast.Attribute) and self._role_arg_ok(v) and not _is_self_role(v)
                sink = self.report.ctor_literals if literal else self.report.ctor_dynamic
                sink.append(Hit(self.rel, self.qualname, callee, node.lineno, f"{kw_name}={ast.unparse(v)}"))
            elif pos is not None and len(node.args) > pos:
                self._shape(node, "role constructor", f"{callee}(): pass {kw_name}= by keyword, not positionally {why}")
            elif (pos is not None and any(isinstance(a, ast.Starred) for a in node.args)) or any(
                k.arg is None for k in node.keywords
            ):
                self._shape(
                    node, "role constructor", f"{callee}(): a * / ** splat could carry {kw_name}=; name it {why}"
                )

    def _check_setattr(self, node: ast.Call) -> None:
        """``setattr(obj, "role", v)``, ``<x>.__setattr__(obj, "role", v)`` (``object.__setattr__``, the frozen
        dataclass idiom) and ``obj.__setattr__("role", v)`` with a literal name; a computed name is a blind spot."""
        func = node.func
        bare = isinstance(func, ast.Name) and func.id == "setattr"
        dunder = isinstance(func, ast.Attribute) and func.attr == "__setattr__"
        if dunder and len(node.args) == 2:  # the bound form: ``obj.__setattr__("role", v)``
            target, name, value = func.value, node.args[0], node.args[1]  # type: ignore[union-attr]
        elif (bare or dunder) and len(node.args) >= 3:
            target, name, value = node.args[0], node.args[1], node.args[2]
        else:
            return
        if isinstance(name, ast.Constant) and isinstance(name.value, str):
            self._role_attr_write(node, target, name.value, value)

    def _check_ctor_value(self, node: ast.Name | ast.Attribute) -> None:
        """A watched callee loaded as a VALUE (``partial(LLMWorker, role=…)``, a registry entry, an argument): its
        eventual call is invisible here, so it is a finding unless ROLE_CTOR_VALUES lists it (#1879 fold)."""
        if id(node) in self.callees or id(node) in self.not_values:
            return
        callee = _terminal(node, self.names)
        if callee in self.role_ctors:
            self.report.ctor_values.append(Hit(self.rel, self.qualname, callee or "", node.lineno, ast.unparse(node)))

    def _in_watched_init(self) -> bool:
        return (
            len(self.stack) >= 2
            and self.stack[-1] == ("__init__", True)
            and not self.stack[-2][1]
            and self.stack[-2][0] in self.role_ctors
        )

    def _role_attr_write(self, node: ast.AST, target: ast.AST | None, attr: str, value: ast.AST | None) -> None:
        """``x.role = …`` / ``x._role = …`` / ``setattr(x, "role", …)`` outside a watched class's own ``__init__``
        setting ``self``'s: a role changed after construction, which the constructor pins never see (#1879 fold).
        Matched by attribute NAME: a string constant (``cfg.role = "companion"``, a chat or mesh role) is never a
        CallRole, so it is skipped."""
        if attr not in ROLE_ATTRS or self.rel == IDENT_FILE:
            return
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            return
        if self._in_watched_init() and isinstance(target, ast.Name) and target.id == "self":
            return
        self.report.role_attr_writes.append(
            Hit(self.rel, self.qualname, attr, getattr(node, "lineno", 0), ast.unparse(node))
        )

    def visit_Assign(self, node: ast.Assign) -> None:
        for t in node.targets:
            for n in ast.walk(t):
                if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store):
                    self._role_attr_write(n, n.value, n.attr, node.value)
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if isinstance(node.target, ast.Attribute):
            self._role_attr_write(node.target, node.target.value, node.target.attr, node.value)
        self.generic_visit(node)

    def _is_replace(self, node: ast.Call, dotted: str | None) -> bool:
        if dotted not in ("dataclasses.replace", "copy.replace") and not (
            isinstance(node.func, ast.Attribute) and node.func.attr == "__replace__"
        ):
            return False
        if any(k.arg in self.fields for k in node.keywords):
            return True
        first = node.args[0] if node.args else None
        if isinstance(node.func, ast.Attribute) and node.func.attr == "__replace__":
            first = node.func.value
        if isinstance(first, ast.Call) and self._m(first.func) == (HTTP, "current_context"):
            return True
        return isinstance(first, ast.Name) and first.id in self.scopes[-1]["current"]

    def _check_dynamic_call(self, node: ast.Call, dotted: str | None) -> None:
        func = node.func
        name = func.id if isinstance(func, ast.Name) else None
        if name in DYNAMIC_CALLS and node.args:
            target = self.names.resolve(node.args[0])
            for mod in MODULES:
                parent, _, leaf = mod.rpartition(".")
                if target == mod or (
                    target == parent
                    and len(node.args) > 1
                    and isinstance(node.args[1], ast.Constant)
                    and node.args[1].value == leaf
                ):
                    self._shape(node, "dynamic", f"{name}() on {mod}: name it statically so this lint can see it")
        if (dotted == "importlib.import_module" or name == "__import__") and node.args:
            a0 = node.args[0]
            if isinstance(a0, ast.Constant) and _names_module(a0.value):
                self._shape(node, "dynamic", f"dynamic import of {a0.value}")

    def visit_Subscript(self, node: ast.Subscript) -> None:
        s = node.slice
        if isinstance(s, ast.Constant) and _names_module(s.value):
            self._shape(node, "dynamic", f"subscript by {s.value!r} (sys.modules)")
        self.generic_visit(node)

    def _load(self, node: ast.Name | ast.Attribute) -> None:
        if id(node) in self.callees:
            return
        member = self._m(node)
        if member == (IDENT, "role_scope"):
            self._shape(node, "role_scope", "role_scope referenced, not called in a `with`")
        elif member in WRITE_FUNCS:
            self._hit(node, member[1], "reference")  # type: ignore[index]
        elif _raw_set(member):
            self._hit(node, _raw_set(member) or "", "reference")

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load):
            self._load(node)
            self._check_ctor_value(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.not_values.add(id(node.value))  # ``LLMWorker.X`` reads the class, it is not the class as a value
        if isinstance(node.ctx, ast.Load):
            self._load(node)
            self._check_ctor_value(node)
            if node.attr == "__dict__" and self.names.resolve(node.value) in MODULES:
                self._shape(node, "dynamic", f"{self.names.resolve(node.value)}.__dict__")
            if node.attr == "run" and self._is_context(node.value):
                self._hit(node, "Context.run")
            elif self.names.resolve(node) == "contextvars.Context.run":
                self._hit(node, "Context.run")
        self.generic_visit(node)

    def _is_context(self, expr: ast.AST) -> bool:
        if isinstance(expr, ast.Name):
            return expr.id in self.scopes[-1]["ctx"]
        if isinstance(expr, ast.Call):
            return self.names.resolve(expr.func) in ("contextvars.copy_context", "contextvars.Context")
        return False


def _is_self_role(arg: ast.AST) -> bool:
    return isinstance(arg, ast.Attribute) and isinstance(arg.value, ast.Name) and arg.value.id == "self"


def _names_module(value: object) -> bool:
    """A string naming one of the identity modules (or a dotted path inside one)."""
    return isinstance(value, str) and any(value == m or value.startswith(m + ".") for m in MODULES)


def _walk_scope(scope: ast.AST):
    """Every node of ``scope``'s own body, not descending into nested defs, lambdas or classes."""
    todo = list(ast.iter_child_nodes(scope))
    while todo:
        node = todo.pop()
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        todo.extend(ast.iter_child_nodes(node))


def scan_file(root: Path, rel: str, tables: tuple, report: Report, tree: ast.Module | None = None) -> None:
    tree = tree if tree is not None else _parse_file(root / rel)
    Visitor(rel, tree, tables, report).visit(tree)
    report.files += 1


def files_in_scope(root: Path) -> list[str]:
    out: list[str] = []
    for d in SCAN_DIRS:
        base = root / d
        if base.is_dir():
            out += sorted(p.relative_to(root).as_posix() for p in base.rglob("*.py") if "__pycache__" not in p.parts)
    return out


def derive_reexports(root: Path) -> dict[str, str]:
    """``{name: dotted}`` for each name ``utils/http.py`` binds by importing it from ``utils/call_identity.py``
    (``from maxim.utils.call_identity import CallRole``), so ``from maxim.utils.http import CallRole`` resolves to
    the defining module. Read from http.py's own imports, never a hand list."""
    names = Names(HTTP_FILE, _parse_file(root / HTTP_FILE))
    return {local: dotted for local, dotted in names.alias.items() if dotted == IDENT or dotted.startswith(IDENT + ".")}


def scan(root: Path) -> Report:
    trees = {rel: _parse_file(root / rel) for rel in files_in_scope(root)}
    role_ctors = derive_role_ctors(trees, ROLE_KEYWORDS)
    tables = (*derive_tables(root), derive_reexports(root), role_ctors)
    report = Report(router_methods=tables[2], role_ctors={c: ctor.origin for c, ctor in role_ctors.items()})
    for rel, tree in trees.items():
        scan_file(root, rel, tables, report, tree)
    return report


def _pinned(
    hits: list[Hit], pins: dict[tuple, dict[str, int]], key_of, show, table: str, member_of, entry
) -> list[str]:
    """The ROLE_SITES / ROLE_CTOR_SITES findings, pins normalized to ``{member: exact count}``: an unpinned site
    (naming the entry to add, ``entry`` formats it), a member the key does not pin, more sites of a member than its
    count, and a pinned count no longer met (stale)."""
    out: list[str] = []
    by_key: dict[tuple, list[Hit]] = {}
    for h in hits:
        by_key.setdefault(key_of(h), []).append(h)
    for key, hs in sorted(by_key.items()):
        counts = Counter(member_of(h) for h in hs)
        pin = pins.get(key)
        if pin is None:
            for h in hs:
                out.append(f"{h.file}:{h.line} {h.qualname}: {show(h)} is not pinned in {table}. {entry(key, counts)}")
            continue
        for h in hs:
            if member_of(h) not in pin:
                out.append(f"{h.file}:{h.line} {h.qualname}: {show(h)} but {table} pins {_members(pin)}")
        for member, n in sorted(counts.items()):
            if member in pin and n > pin[member]:
                right = [h for h in hs if member_of(h) == member]
                lines = ", ".join(str(h.line) for h in right)
                out.append(
                    f"{right[0].file}:{right[0].line} {right[0].qualname}: {show(right[0])} x{n} (lines {lines}), "
                    f"{table} pins x{pin[member]}"
                )
    for key, pin in sorted(pins.items()):
        found = Counter(member_of(h) for h in by_key.get(key, []))
        for member, count in sorted(pin.items()):
            if found[member] < count:
                out.append(
                    f"{table} {'::'.join(key)}: stale, CallRole.{member} x{count} pinned but x{found[member]} found"
                )
    return out


def _members(pin: dict[str, int]) -> str:
    return " + ".join(f"CallRole.{m}" for m in sorted(pin))


def _add_entry(table: str, key: tuple, value: str) -> str:
    return f"Review the role, then add {key!r}: {value} to {table} in scripts/lint_request_identity.py."


def _role_site_entry(key: tuple, counts: Counter[str]) -> str:
    """A ROLE_SITES entry pins ONE member per def: a def scoping two literal roles is split, not pinned."""
    if len(counts) > 1:
        return "A def can pin only one literal role. Split the def so each member's role_scope has its own."
    ((member, n),) = counts.items()
    return _add_entry("ROLE_SITES", key, f"({member!r}, {n})")


def _counted(hits: list[Hit], allowed: dict[tuple, tuple[int, str]], table: str, key_of, describe) -> list[str]:
    """An exact-count allowlist ``key -> (count, reason)``: more hits than the count fail (``describe`` says how to fix
    it), fewer fail as stale, and an entry without a reason or with a count below 1 fails."""
    out: list[str] = []
    by_key: dict[tuple, list[Hit]] = {}
    for h in hits:
        by_key.setdefault(key_of(h), []).append(h)
    for key, hs in sorted(by_key.items()):
        count = allowed.get(key, (0, ""))[0]
        if len(hs) > count:
            out += [f"{h.file}:{h.line} {h.qualname}: {describe(h, key, len(hs), count)}" for h in hs]
    for key, (count, reason) in sorted(allowed.items()):
        name = f"{table} {'::'.join(key)}"
        if not reason:
            out.append(f"{name}: needs a reason")
        if count < 1:
            out.append(f"{name}: count must be at least 1 (got {count}); delete the entry instead")
        elif len(by_key.get(key, [])) < count:
            out.append(f"{name}: stale, x{count} allowed but x{len(by_key.get(key, []))} found")
    return out


def _why(report: Report, callee: str) -> str:
    origin = report.role_ctors.get(callee)
    return f" (watched because {origin})" if origin else ""


def _ctor_member(h: Hit) -> str:
    return h.detail.rpartition(".")[2]


def judge(
    report: Report,
    allowlist: dict[tuple[str, str], tuple[dict[str, int], str]],
    role_sites: dict[tuple[str, str], tuple[str, int]],
    *,
    ctor_sites: dict[tuple[str, str, str], dict[str, int]],
    ctor_passthrough: dict[tuple[str, str, str], tuple[int, str]],
    ctor_values: dict[tuple[str, str, str], tuple[int, str]],
    role_attr_writes: dict[tuple[str, str, str], tuple[int, str]],
) -> list[str]:
    """Every finding, one line each: the shape findings, the literal-role scopes and role-constructor calls against
    their pins, the forwarded roles, constructor values and role attribute writes against their exact-count lists,
    the unallowlisted or over-count writes, and the stale entries. The role tables are required keywords, so no
    caller can drop a check silently."""
    out = [f"{h.file}:{h.line} {h.qualname}: {h.kind}: {h.detail}" for h in report.shape]
    out += _pinned(
        report.role_literals,
        {key: {member: count} for key, (member, count) in role_sites.items()},
        lambda h: (h.file, h.qualname),
        lambda h: f"role_scope(CallRole.{h.detail})",
        "ROLE_SITES",
        lambda h: h.detail,
        _role_site_entry,
    )
    out += _pinned(
        report.ctor_literals,
        ctor_sites,
        lambda h: (h.file, h.qualname, h.kind),
        lambda h: f"{h.kind}({h.detail}){_why(report, h.kind)}",
        "ROLE_CTOR_SITES",
        _ctor_member,
        lambda key, counts: _add_entry("ROLE_CTOR_SITES", key, repr(dict(sorted(counts.items())))),
    )
    by_callee = lambda h: (h.file, h.qualname, h.kind)  # noqa: E731
    out += _counted(
        report.ctor_dynamic,
        ctor_passthrough,
        "ROLE_CTOR_PASSTHROUGH",
        by_callee,
        lambda h, key, n, count: (
            f"{h.kind}({h.detail}) passes a non-literal role (x{n}, allowed x{count}){_why(report, h.kind)}: pass "
            f"CallRole.<MEMBER> and pin it in ROLE_CTOR_SITES, or add {key!r}: ({n}, '<why the role is forwarded>') "
            "to ROLE_CTOR_PASSTHROUGH"
        ),
    )
    out += _counted(
        report.ctor_values,
        ctor_values,
        "ROLE_CTOR_VALUES",
        by_callee,
        lambda h, key, n, count: (
            f"{h.detail} is a role constructor used as a value (x{n}, allowed x{count}){_why(report, h.kind)}: its "
            "call, and so its role=, is invisible to this lint. Call it directly, or add "
            f"{key!r}: ({n}, '<where it is called and with which role>') to ROLE_CTOR_VALUES"
        ),
    )
    out += _counted(
        report.role_attr_writes,
        role_attr_writes,
        "ROLE_ATTR_WRITES",
        by_callee,
        lambda h, key, n, count: (
            f"`{h.detail}` writes a role attribute outside a role constructor's own __init__ (x{n}, allowed "
            f"x{count}). The match is by attribute name: if the object is a role constructor's instance, pass the "
            f"role at construction instead; if it is not, add {key!r}: ({n}, '<what the object is>') to "
            "ROLE_ATTR_WRITES with that reason"
        ),
    )
    measured: Counter[tuple[str, str, str]] = Counter((h.file, h.qualname, h.kind) for h in report.hits)
    by_key: dict[tuple[str, str, str], list[Hit]] = {}
    for h in report.hits:
        by_key.setdefault((h.file, h.qualname, h.kind), []).append(h)
    for key, hits in sorted(by_key.items()):
        allowed = allowlist.get(key[:2], ({}, ""))[0].get(key[2], 0)
        if len(hits) > allowed:
            lines = ", ".join(str(h.line) for h in hits)
            out.append(
                f"{key[0]}:{hits[0].line} {key[1]}: identity write `{key[2]}` x{len(hits)} (lines {lines}), "
                f"allowlisted x{allowed}"
            )
    for (file, qualname), (kinds, _reason) in sorted(allowlist.items()):
        for kind, count in sorted(kinds.items()):
            if kind in NEVER_ALLOWLISTED:
                out.append(f"allowlist {file}::{qualname}: `{kind}` can never be allowlisted")
            elif measured[(file, qualname, kind)] < count:
                out.append(
                    f"allowlist {file}::{qualname}: stale, `{kind}` x{count} allowlisted but "
                    f"x{measured[(file, qualname, kind)]} found"
                )
    return out


def main(argv: list[str] | None = None, root: Path = REPO_ROOT) -> int:
    del argv
    try:
        report = scan(root)
    except DeriveError as e:
        print(f"lint_request_identity: ERROR {e}", file=sys.stderr)
        return 2
    findings = judge(
        report,
        ALLOWLIST,
        ROLE_SITES,
        ctor_sites=ROLE_CTOR_SITES,
        ctor_passthrough=ROLE_CTOR_PASSTHROUGH,
        ctor_values=ROLE_CTOR_VALUES,
        role_attr_writes=ROLE_ATTR_WRITES,
    )
    print(
        f"lint_request_identity: {report.files} files, {len(report.hits)} identity writes "
        f"({len(ALLOWLIST)} allowlisted sites), {len(report.role_sites)} role_scope sites "
        f"({len(report.role_literals)} literal, {len(ROLE_SITES)} pinned), "
        f"{len(report.ctor_literals) + len(report.ctor_dynamic)} role constructor calls "
        f"({len(report.ctor_literals)} literal, {len(ROLE_CTOR_SITES)} pinned; {len(report.ctor_dynamic)} forwarded, "
        f"{len(ROLE_CTOR_PASSTHROUGH)} allowed), {len(report.ctor_values)} constructor values "
        f"({len(ROLE_CTOR_VALUES)} allowed), {len(report.role_attr_writes)} role attribute writes "
        f"({len(ROLE_ATTR_WRITES)} allowed), {len(findings)} findings"
    )
    for callee, origin in sorted(report.role_ctors.items()):
        print(f"  role constructor {callee}: {origin}")
    print(f"  router dispatch methods: {', '.join(sorted(report.router_methods))}")
    for h in report.role_sites:
        print(f"  role_scope {h.file}:{h.line} {h.qualname} ({h.detail})")
    for line in findings:
        print(f"FAIL {line}", file=sys.stderr)
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
