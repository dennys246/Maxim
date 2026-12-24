"""Positive control for ``scripts/lint_request_identity.py`` (#1227, docs/plans/request_identity_1227_approach.md §3.9).

A fixture tree carries stub ``utils/http.py``, ``utils/call_identity.py`` and ``models/language/router.py`` (the lint
derives CallRole's members from call_identity, RequestContext's fields and http's re-exports from http, and the
router's dispatch methods from the router). Each rule has a positive and a negative fixture, plus the alias and
re-export cases, the dynamic-access refusals on both modules, the allowlist's exact counts, ROLE_SITES, the
derivation's exit 2 and the real tree.
"""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import lint_request_identity as L  # noqa: E402

REPO = Path(__file__).resolve().parents[2]

_IDENT = """
from contextvars import ContextVar
from enum import Enum


class CallRole(str, Enum):
    AUT = "aut"
    NARRATOR = "narrator"
    UNATTRIBUTED = "unattributed"


UNATTRIBUTED_AGENT_ID = "unattributed"
_current_role_token: ContextVar = ContextVar("t", default=None)
_dispatch_role: ContextVar = ContextVar("d", default=None)
"""

_REEXPORT = "from maxim.utils.call_identity import UNATTRIBUTED_AGENT_ID, CallRole  # noqa: F401"

_HTTP = """
from contextvars import ContextVar
from dataclasses import dataclass

from maxim.utils.call_identity import UNATTRIBUTED_AGENT_ID, CallRole  # noqa: F401


@dataclass(frozen=True)
class RequestContext:
    request_id: str
    agent_id: str | None = None
    role: str | None = None
    component: str | None = None


_current_context: ContextVar = ContextVar("c", default=None)


def set_context(ctx):
    return _current_context.set(ctx)


def current_context():
    return _current_context.get()
"""

_ROUTER = """
class LLMRouter:
    def _complete_text(self, s, u):
        return ""

    def generate(self, p):
        return self._complete_text("", p)

    def generate_json(self, p):
        return self._helper(p)

    def _helper(self, p):
        return self._complete_text("", p)

    def enabled(self):
        return True
"""

_HTTP_ALLOW = {(L.HTTP_FILE, "set_context"): ({"_current_context.set": 1}, "the primitive")}


def _tree(tmp_path: Path, files: dict[str, str] | None = None) -> Path:
    root = tmp_path / "repo"
    for rel, text in {L.HTTP_FILE: _HTTP, L.IDENT_FILE: _IDENT, L.ROUTER_FILE: _ROUTER, **(files or {})}.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(text))
    (root / "scripts").mkdir(exist_ok=True)
    return root


def _run(
    tmp_path: Path,
    src: str,
    rel: str = "src/maxim/mod.py",
    allow: dict | None = None,
    roles: dict | None = None,
    ctors: dict | None = None,
    passthrough: dict | None = None,
    files: dict[str, str] | None = None,
    values: dict | None = None,
    attr_writes: dict | None = None,
) -> tuple[L.Report, list]:
    root = _tree(tmp_path, {rel: src, **(files or {})})
    report = L.scan(root)
    findings = L.judge(
        report,
        {**_HTTP_ALLOW, **(allow or {})},
        roles or {},
        ctor_sites=ctors or {},
        ctor_passthrough=passthrough or {},
        ctor_values=values or {},
        role_attr_writes=attr_writes or {},
    )
    return report, findings


def _kinds(report: L.Report, rel: str = "src/maxim/mod.py") -> list[str]:
    return sorted(h.kind for h in report.hits if h.file == rel)


def _shape(report: L.Report) -> list[str]:
    return [f"{h.kind}: {h.detail}" for h in report.shape]


# ───────────────────────────── derivation ─────────────────────────────


def test_tables_are_derived_from_the_tree(tmp_path):
    members, fields, methods = L.derive_tables(_tree(tmp_path))
    assert members == {"AUT", "NARRATOR", "UNATTRIBUTED"}
    assert fields == {"request_id", "agent_id", "role", "component"}
    # public methods that reach _complete_text (directly or through a private helper), plus _complete_text
    assert methods == {"generate", "generate_json", "_complete_text"}


def test_the_real_router_table_holds_the_dispatch_methods():
    _members, _fields, methods = L.derive_tables(REPO)
    assert {"generate", "generate_json", "route", "_complete_text"} <= methods
    assert "warmup" not in methods and "enabled" not in methods


@pytest.mark.parametrize("broken", ["no_router", "no_callrole", "no_call_identity", "unparsable"])
def test_a_broken_derivation_or_file_exits_2(tmp_path, capsys, broken):
    root = _tree(tmp_path)
    if broken == "no_router":
        (root / L.ROUTER_FILE).unlink()
    elif broken == "no_call_identity":
        (root / L.IDENT_FILE).unlink()
    elif broken == "no_callrole":
        (root / L.IDENT_FILE).write_text(_IDENT.replace("class CallRole", "class OtherRole"))
    else:
        (root / "src/maxim/bad.py").write_text("def (:\n")
    assert L.main(root=root) == 2


# ───────────────────────────── identity writes ─────────────────────────────

_WRITES = {
    "set_context": "from maxim.utils import http\nhttp.set_context(c)\n",
    "context_scope": "from maxim.utils import http\nwith http.context_scope(c):\n    pass\n",
    "new_request_context": "from maxim.utils import http\nc = http.new_request_context(agent_id='x')\n",
    "RequestContext": "from maxim.utils.http import RequestContext\nc = RequestContext(request_id='r')\n",
    "_current_context.set": "from maxim.utils import http\nhttp._current_context.set(c)\n",
    "_current_role_token.set": "from maxim.utils import call_identity as ci\nci._current_role_token.set(t)\n",
    "_dispatch_role.set": "from maxim.utils import call_identity\ncall_identity._dispatch_role.set(r)\n",
    "set_dispatch_role": "from maxim.utils import call_identity\ncall_identity.set_dispatch_role(r)\n",
    "claim_call_role": "from maxim.utils.call_identity import claim_call_role\nr = claim_call_role()\n",
    "_RoleToken": "import maxim.utils.call_identity as ci\nt = ci._RoleToken(r)\n",
    "context=": "from maxim.utils import http\nhttp.post('ep', path='/', json={}, context=c)\n",
    "copy_context": "import contextvars\nctx = contextvars.copy_context()\n",
    "Context": "import contextvars\nctx = contextvars.Context()\n",
}


@pytest.mark.parametrize("kind", sorted(_WRITES))
def test_each_identity_write_is_counted_and_fails_unallowlisted(tmp_path, kind):
    report, findings = _run(tmp_path, _WRITES[kind])
    assert kind in _kinds(report)
    assert any(f"`{kind}`" in f for f in findings)


@pytest.mark.parametrize(
    "src, kind",
    [
        ("import dataclasses\nfrom maxim.utils import http\nn = dataclasses.replace(c, agent_id='x')\n", "replace"),
        ("from dataclasses import replace as r\nn = r(c, role='aut')\n", "replace"),
        ("import copy\nn = copy.replace(c, component='x')\n", "replace"),
        ("from maxim.utils import http\nn = http.current_context().__replace__(lane='x')\n", "replace"),
        (
            "import dataclasses\nfrom maxim.utils import http\ndef f():\n    b = http.current_context()\n"
            "    return dataclasses.replace(b, **kw)\n",
            "replace",
        ),
        (
            "import dataclasses\nfrom maxim.utils import http\nn = dataclasses.replace(http.current_context())\n",
            "replace",
        ),
        ("import contextvars\ndef f():\n    ctx = contextvars.copy_context()\n    ctx.run(g)\n", "Context.run"),
        ("import contextvars\ndef f():\n    ctx = contextvars.copy_context()\n    T(target=ctx.run)\n", "Context.run"),
        ("import contextvars\ncontextvars.copy_context().run(g)\n", "Context.run"),
        ("import contextvars\nr = contextvars.Context.run\n", "Context.run"),
        ("from maxim.utils import http\nT(target=http.set_context, args=(c,))\n", "set_context"),
        (
            "from maxim.utils.http import RequestContext\nmake = partial(RequestContext, request_id='r')\n",
            "RequestContext",
        ),
        ("from maxim.utils import http\nhttp.set_context.__call__(c)\n", "set_context"),
    ],
)
def test_the_indirect_write_forms(tmp_path, src, kind):
    report, _ = _run(tmp_path, src)
    assert kind in _kinds(report)


@pytest.mark.parametrize(
    "src",
    [
        # a type is not a write
        "from maxim.utils.http import RequestContext\ndef f(c: RequestContext) -> RequestContext | None:\n    pass\n",
        "from maxim.utils.http import RequestContext\nx: RequestContext | None = None\n",
        "from maxim.utils import http\nok = isinstance(c, (http.RequestContext, int))\n",
        # reads and resets are not writes
        "from maxim.utils import http\nc = http.current_context()\nhttp.reset_context(t)\n",
        "from maxim.utils import http\nhttp._current_context.get()\n",
        # replace on something else, without a RequestContext field
        "import dataclasses\nn = dataclasses.replace(cfg, enabled=True)\n",
        # an http call without context=
        "from maxim.utils import http\nhttp.post('ep', path='/', json={})\n",
        # a .run on an unrelated object, and a same-named function from elsewhere
        "def f():\n    ctx = make()\n    ctx.run(g)\n",
        "from mylib import set_context, context_scope\nset_context(c)\nwith context_scope(c):\n    pass\n",
        "import contextvars\nv = contextvars.ContextVar('x')\nv.set(1)\n",
    ],
)
def test_non_writes_are_not_counted(tmp_path, src):
    report, findings = _run(tmp_path, src)
    assert _kinds(report) == [] and findings == []


# ───────────────────────────── aliases ─────────────────────────────


@pytest.mark.parametrize(
    "rel, src",
    [
        ("src/maxim/mod.py", "import maxim.utils.http as h\nh.set_context(c)\n"),
        ("src/maxim/mod.py", "import maxim.utils.http\nmaxim.utils.http.set_context(c)\n"),
        ("src/maxim/mod.py", "from maxim.utils import http as H\nH.set_context(c)\n"),
        ("src/maxim/mod.py", "from maxim import utils\nutils.http.set_context(c)\n"),
        ("src/maxim/mod.py", "from maxim.utils.http import set_context as sc\nsc(c)\n"),
        ("src/maxim/mod.py", "from maxim.utils import http\nh2 = http\nh3 = h2\nh3.set_context(c)\n"),
        ("src/maxim/mod.py", "from maxim.utils.http import set_context\nfn = set_context\n"),
        ("src/maxim/mod.py", "def f():\n    from maxim.utils.http import set_context\n    set_context(c)\n"),
        ("src/maxim/agents/x.py", "from ..utils import http\nhttp.set_context(c)\n"),
        ("src/maxim/agents/x.py", "from ..utils.http import set_context\nset_context(c)\n"),
        ("src/maxim/utils/y.py", "from .http import set_context\nset_context(c)\n"),
        ("src/maxim/utils/y.py", "from . import http\nhttp.set_context(c)\n"),
        ("src/maxim/utils/__init__.py", "from .http import set_context\nset_context(c)\n"),
        ("scripts/tool.py", "import maxim.utils.http as hh\nhh.set_context(c)\n"),
    ],
)
def test_aliases_resolve(tmp_path, rel, src):
    report, findings = _run(tmp_path, src, rel=rel)
    assert "set_context" in _kinds(report, rel)
    assert findings


@pytest.mark.parametrize(
    "src, kind",
    [
        ("from maxim.utils.http import context_scope as cs\nwith cs(c):\n    pass\n", "context_scope"),
        ("import contextvars as cv\nctx = cv.copy_context()\n", "copy_context"),
        ("from contextvars import copy_context as cc\nctx = cc()\n", "copy_context"),
        ("from contextvars import Context as C\nctx = C()\n", "Context"),
        ("from maxim.utils.http import RequestContext as RC\nRC(request_id='r')\n", "RequestContext"),
        ("from maxim.utils.http import RequestContext\nRC = RequestContext\nRC(request_id='r')\n", "RequestContext"),
    ],
)
def test_aliased_names_resolve(tmp_path, src, kind):
    report, _ = _run(tmp_path, src)
    assert kind in _kinds(report)


def test_http_py_resolves_its_own_names(tmp_path):
    report, findings = _run(tmp_path, "x = 1\n")
    assert [(h.qualname, h.kind) for h in report.hits if h.file == L.HTTP_FILE] == [
        ("set_context", "_current_context.set")
    ]
    assert findings == []


def test_call_identity_py_resolves_its_own_names(tmp_path):
    ident = _IDENT + "\n\ndef set_dispatch_role(r):\n    return _dispatch_role.set(r)\n"
    root = _tree(tmp_path, {L.IDENT_FILE: ident})
    report = L.scan(root)
    assert [(h.qualname, h.kind) for h in report.hits if h.file == L.IDENT_FILE] == [
        ("set_dispatch_role", "_dispatch_role.set")
    ]


@pytest.mark.parametrize(
    "rel, src, kind",
    [
        ("src/maxim/mod.py", "import maxim.utils.call_identity as ci\nci.claim_call_role()\n", "claim_call_role"),
        (
            "src/maxim/mod.py",
            "from maxim.utils import call_identity\ncall_identity.claim_call_role()\n",
            "claim_call_role",
        ),
        (
            "src/maxim/mod.py",
            "from maxim import utils\nutils.call_identity.set_dispatch_role(r)\n",
            "set_dispatch_role",
        ),
        ("src/maxim/mod.py", "from maxim.utils.call_identity import _RoleToken as T\nT(r)\n", "_RoleToken"),
        (
            "src/maxim/mod.py",
            "from maxim.utils import call_identity\nfn = call_identity.claim_call_role\n",
            "claim_call_role",
        ),
        (
            "src/maxim/models/language/r.py",
            "from ...utils import call_identity\ncall_identity.claim_call_role()\n",
            "claim_call_role",
        ),
        (
            "src/maxim/utils/y.py",
            "from .call_identity import set_dispatch_role\nset_dispatch_role(r)\n",
            "set_dispatch_role",
        ),
        ("src/maxim/utils/y.py", "from . import call_identity as ci\nci._dispatch_role.set(r)\n", "_dispatch_role.set"),
    ],
)
def test_role_primitives_resolve_through_call_identity(tmp_path, rel, src, kind):
    report, findings = _run(tmp_path, src, rel=rel)
    assert kind in _kinds(report, rel)
    assert findings


@pytest.mark.parametrize(
    "src",
    [
        # the role primitives are not http's: a stale http spelling is an ImportError at runtime, not a write
        "from maxim.utils import http\nhttp.claim_call_role()\nhttp._dispatch_role.set(r)\n",
        # the request-context rules are not call_identity's
        "from maxim.utils import call_identity\ncall_identity.set_context(c)\ncall_identity.f(context=c)\n",
    ],
)
def test_each_rule_resolves_in_its_defining_module(tmp_path, src):
    report, findings = _run(tmp_path, src)
    assert _kinds(report) == [] and findings == []


def test_the_reexports_are_read_from_http_py(tmp_path):
    assert L.derive_reexports(_tree(tmp_path)) == {
        "CallRole": f"{L.IDENT}.CallRole",
        "UNATTRIBUTED_AGENT_ID": f"{L.IDENT}.UNATTRIBUTED_AGENT_ID",
    }


def test_the_real_http_reexports_callrole():
    assert L.derive_reexports(REPO)["CallRole"] == f"{L.IDENT}.CallRole"


# ───────────────────────────── dynamic access ─────────────────────────────


@pytest.mark.parametrize(
    "src",
    [
        "from maxim.utils import http\nfn = getattr(http, 'set_context')\n",
        "import maxim.utils.http as h\nsetattr(h, 'x', 1)\n",
        "from maxim.utils import http\nhasattr(http, 'role_scope')\n",
        "import maxim.utils\nm = getattr(maxim.utils, 'http')\n",
        "from maxim.utils import http\nns = vars(http)\n",
        "from maxim.utils import http\nns = http.__dict__\n",
        "import importlib\nm = importlib.import_module('maxim.utils.http')\n",
        "m = __import__('maxim.utils.http')\n",
        "import sys\nm = sys.modules['maxim.utils.http']\n",
        "from maxim.utils.http import *\n",
    ],
)
def test_dynamic_access_to_the_http_module_is_refused(tmp_path, src):
    report, findings = _run(tmp_path, src)
    assert report.shape and report.shape[0].kind in ("dynamic", "star-import")
    assert findings


@pytest.mark.parametrize(
    "src",
    [
        "from maxim.utils import call_identity\nfn = getattr(call_identity, 'claim_call_role')\n",
        "import maxim.utils.call_identity as ci\nsetattr(ci, '_dispatch_role', v)\n",
        "from maxim.utils import call_identity as ci\nhasattr(ci, 'role_scope')\n",
        "from maxim.utils import call_identity\ndelattr(call_identity, 'x')\n",
        "import maxim.utils\nm = getattr(maxim.utils, 'call_identity')\n",
        "from maxim.utils import call_identity\nns = vars(call_identity)\n",
        "from maxim.utils import call_identity\nns = call_identity.__dict__\n",
        "import importlib\nm = importlib.import_module('maxim.utils.call_identity')\n",
        "m = __import__('maxim.utils.call_identity')\n",
        "import sys\nm = sys.modules['maxim.utils.call_identity']\n",
        "from maxim.utils.call_identity import *\n",
        "from .call_identity import *\n",
    ],
)
def test_dynamic_access_to_call_identity_is_refused(tmp_path, src):
    rel = "src/maxim/utils/z.py" if src.startswith("from .") else "src/maxim/mod.py"
    report, findings = _run(tmp_path, src, rel=rel)
    assert report.shape and report.shape[0].kind in ("dynamic", "star-import")
    assert "call_identity" in report.shape[0].detail
    assert findings


@pytest.mark.parametrize(
    "src",
    [
        "x = getattr(obj, 'set_context')\n",
        "import importlib\nm = importlib.import_module('maxim.utils.paths')\n",
        "import sys\nm = sys.modules['json']\n",
        "from maxim.utils.paths import *\n",
        "import importlib\nm = importlib.import_module('maxim.utils.call_identity_extra')\n",
    ],
)
def test_other_dynamic_access_is_not_refused(tmp_path, src):
    report, findings = _run(tmp_path, src)
    assert report.shape == [] and findings == []


# ───────────────────────────── role_scope ─────────────────────────────

_RS = "from maxim.utils.call_identity import CallRole, role_scope\nimport contextvars\n"


def _method(body: str, arg: str = "CallRole.AUT", extra: str = "") -> str:
    return _RS + textwrap.dedent(
        """
        class C:
            def m(self, p):
                with role_scope({arg}):
        {body}
        {extra}
        """
    ).format(arg=arg, body=textwrap.indent(textwrap.dedent(body), " " * 12), extra=textwrap.indent(extra, " " * 8))


@pytest.mark.parametrize(
    "body, arg, extra",
    [
        ("self._router.generate(p)", "CallRole.AUT", ""),
        ("x = router.generate_json(p, max_tokens=8, request_context={'agent': 'a'})", "CallRole.NARRATOR", ""),
        ("return self._llm._complete_text(s, u)", "self._role", ""),
        ("text, usage = self.a.b._complete_text(s, u)", "self.role", ""),
        ("result: dict | None = self.r.generate_json(p, **kw)", "CallRole.UNATTRIBUTED", ""),
        ("ctx = contextvars.copy_context()", "self._role", "fut = ex.submit(ctx.run, fn, p)"),
    ],
)
def test_the_two_accepted_role_scope_shapes(tmp_path, body, arg, extra):
    report, _ = _run(tmp_path, _method(body, arg, extra))
    assert _shape(report) == []
    assert [h.detail for h in report.role_sites] == [arg]


def test_role_scope_through_aliases(tmp_path):
    src = (
        "import maxim.utils.call_identity as h\nfrom maxim.utils.call_identity import role_scope as rs\n"
        "def f(r):\n    with h.role_scope(h.CallRole.AUT):\n        r.generate(p)\n"
        "    with rs(h.CallRole.NARRATOR):\n        r.generate(p)\n"
        "    with rs('aut'):\n        r.generate(p)\n"
    )
    report, _ = _run(tmp_path, src)
    assert len(report.role_sites) == 3
    assert _shape(report) == ["role_scope: argument must be CallRole.<MEMBER> or self.role/self._role: 'aut'"]


@pytest.mark.parametrize(
    "body, arg, extra, why",
    [
        ("self._router.generate(p)\nself._router.generate(p)", "CallRole.AUT", "", "ONE statement"),
        ("helper(p)", "CallRole.AUT", "", "a call to a router method"),
        ("self.helper(p)", "CallRole.AUT", "", "not a router dispatch method"),
        ("self._router.enabled()", "CallRole.AUT", "", "not a router dispatch method"),
        ("get_router().generate(p)", "CallRole.AUT", "", "chain of Names and Attributes"),
        ("self.routers[0].generate(p)", "CallRole.AUT", "", "chain of Names and Attributes"),
        ("self._router.generate(build(p))", "CallRole.AUT", "", "no call inside"),
        ("self._router.generate(p, system=sys_prompt())", "CallRole.AUT", "", "no call inside"),
        ("self._router.generate(p, cb=lambda: f())", "CallRole.AUT", "", "no call inside"),
        ("d[key()] = self._router.generate(p)", "CallRole.AUT", "", "no call inside"),
        ("if p:\n    self._router.generate(p)", "CallRole.AUT", "", "got If"),
        ("for q in p:\n    self._router.generate(q)", "CallRole.AUT", "", "got For"),
        ("x = p", "CallRole.AUT", "", "a call to a router method"),
        ("self._router.generate(p)", "'aut'", "", "argument must be"),
        ("self._router.generate(p)", "CallRole.BOGUS", "", "argument must be"),
        ("self._router.generate(p)", "role", "", "argument must be"),
        ("self._router.generate(p)", "self.other", "", "argument must be"),
        ("self._router.generate(p)", "other.role", "", "argument must be"),
        ("self._router.generate(p)", "role=CallRole.AUT", "", "argument must be"),
        ("self._router.generate(p)", "", "", "argument must be"),
        ("ctx = contextvars.copy_context()", "self._role", "ctx.run(f)\nctx.run(g)", "exactly once"),
        ("ctx = contextvars.copy_context()", "self._role", "", "exactly once"),
        ("ctx = contextvars.copy_context(other)", "self._role", "ctx.run(f)", "takes no arguments"),
    ],
)
def test_rejected_role_scope_shapes(tmp_path, body, arg, extra, why):
    report, findings = _run(tmp_path, _method(body, arg, extra))
    assert any(why in s for s in _shape(report)), _shape(report)
    assert findings


@pytest.mark.parametrize(
    "src, why",
    [
        (_RS + "def f(r):\n    with role_scope(CallRole.AUT), lock:\n        r.generate(p)\n", "sole item"),
        (_RS + "def f(r):\n    with role_scope(CallRole.AUT) as s:\n        r.generate(p)\n", "sole item"),
        (_RS + "async def f(r):\n    async with role_scope(CallRole.AUT):\n        r.generate(p)\n", "sole item"),
        (_RS + "def f(r):\n    cm = role_scope(CallRole.AUT)\n", "outside a `with`"),
        (_RS + "def f(stack):\n    stack.enter_context(role_scope(CallRole.AUT))\n", "outside a `with`"),
        (_RS + "def f():\n    use(role_scope)\n", "referenced"),
        (_RS + "@role_scope(CallRole.AUT)\ndef f(r):\n    r.generate(p)\n", "outside a `with`"),
    ],
)
def test_role_scope_only_as_the_sole_with_item(tmp_path, src, why):
    report, findings = _run(tmp_path, src)
    assert any(why in s for s in _shape(report)), _shape(report)
    assert findings


@pytest.mark.parametrize(
    "imports",
    [
        "from maxim.utils.http import CallRole\nfrom maxim.utils.call_identity import role_scope\n",
        "from maxim.utils import http\nfrom maxim.utils.call_identity import role_scope\nCallRole = http.CallRole\n",
    ],
)
def test_callrole_through_the_http_reexport(tmp_path, imports):
    src = imports + "def f(r):\n    with role_scope(CallRole.AUT):\n        r.generate(p)\n"
    report, findings = _run(tmp_path, src, roles={("src/maxim/mod.py", "f"): ("AUT", 1)})
    assert _shape(report) == [] and findings == []
    assert [h.detail for h in report.role_literals] == ["AUT"]


def test_a_name_http_does_not_reexport_does_not_resolve(tmp_path):
    root = _tree(tmp_path, {L.HTTP_FILE: _HTTP.replace(_REEXPORT, "")})
    (root / "src/maxim/mod.py").write_text(
        "from maxim.utils.http import CallRole\nfrom maxim.utils.call_identity import role_scope\n"
        "def f(r):\n    with role_scope(CallRole.AUT):\n        r.generate(p)\n"
    )
    report = L.scan(root)
    assert any("argument must be" in s for s in _shape(report))


# ───────────────────────────── ROLE_SITES ─────────────────────────────

_LIT = _RS + "def f(r):\n    with role_scope(CallRole.NARRATOR):\n        r.generate(p)\n"


def test_a_pinned_literal_role_passes(tmp_path):
    _r, findings = _run(tmp_path, _LIT, roles={("src/maxim/mod.py", "f"): ("NARRATOR", 1)})
    assert findings == []


def test_an_unpinned_literal_role_fails_and_names_the_entry(tmp_path):
    _r, findings = _run(tmp_path, _LIT)
    assert findings == [
        "src/maxim/mod.py:4 f: role_scope(CallRole.NARRATOR) is not pinned in ROLE_SITES. Review the role, then add "
        "('src/maxim/mod.py', 'f'): ('NARRATOR', 1) to ROLE_SITES in scripts/lint_request_identity.py."
    ]


def test_a_mismatched_literal_role_fails(tmp_path):
    _r, findings = _run(tmp_path, _LIT, roles={("src/maxim/mod.py", "f"): ("AUT", 1)})
    assert findings == [
        "src/maxim/mod.py:4 f: role_scope(CallRole.NARRATOR) but ROLE_SITES pins CallRole.AUT",
        "ROLE_SITES src/maxim/mod.py::f: stale, CallRole.AUT x1 pinned but x0 found",
    ]


def test_a_stale_role_site_fails(tmp_path):
    roles = {("src/maxim/mod.py", "f"): ("NARRATOR", 1), ("src/maxim/mod.py", "gone"): ("AUT", 1)}
    _r, findings = _run(tmp_path, _LIT, roles=roles)
    assert findings == ["ROLE_SITES src/maxim/mod.py::gone: stale, CallRole.AUT x1 pinned but x0 found"]


def test_two_sites_in_one_def_each_match_the_pin(tmp_path):
    src = _LIT + "    with role_scope(CallRole.AUT):\n        r.generate(p)\n"
    _r, findings = _run(tmp_path, src, roles={("src/maxim/mod.py", "f"): ("NARRATOR", 1)})
    assert findings == ["src/maxim/mod.py:6 f: role_scope(CallRole.AUT) but ROLE_SITES pins CallRole.NARRATOR"]


_TWICE = _LIT + "    with role_scope(CallRole.NARRATOR):\n        r.generate(p)\n"


def test_a_second_scope_in_a_pinned_def_fails(tmp_path):
    """#1879 item 1: the count is pinned, so a second same-member scope joining a pinned def is a finding."""
    _r, findings = _run(tmp_path, _TWICE, roles={("src/maxim/mod.py", "f"): ("NARRATOR", 1)})
    assert findings == ["src/maxim/mod.py:4 f: role_scope(CallRole.NARRATOR) x2 (lines 4, 6), ROLE_SITES pins x1"]


def test_an_exact_scope_count_passes_and_fewer_is_stale(tmp_path):
    _r, findings = _run(tmp_path, _TWICE, roles={("src/maxim/mod.py", "f"): ("NARRATOR", 2)})
    assert findings == []
    _r, findings = _run(tmp_path, _LIT, roles={("src/maxim/mod.py", "f"): ("NARRATOR", 2)})
    assert findings == ["ROLE_SITES src/maxim/mod.py::f: stale, CallRole.NARRATOR x2 pinned but x1 found"]


def test_a_def_scoping_two_members_cannot_be_pinned(tmp_path):
    src = _LIT + "    with role_scope(CallRole.AUT):\n        r.generate(p)\n"
    _r, findings = _run(tmp_path, src)
    split = "A def can pin only one literal role. Split the def so each member's role_scope has its own."
    assert len(findings) == 2 and all(f.endswith(split) for f in findings)


@pytest.mark.parametrize("arg", ["self.role", "self._role"])
def test_self_role_sites_are_not_pinned(tmp_path, arg):
    report, findings = _run(tmp_path, _method("self._router.generate(p)", arg))
    assert report.role_literals == [] and findings == []


def test_a_bad_role_argument_is_a_shape_finding_not_a_role_site(tmp_path):
    report, _ = _run(tmp_path, _method("self._router.generate(p)", "CallRole.BOGUS"))
    assert report.role_literals == []


def test_role_sites_names_only_real_members_in_files_that_exist():
    members, _fields, _methods = L.derive_tables(REPO)
    for (file, _qualname), (member, count) in L.ROLE_SITES.items():
        assert (REPO / file).is_file(), file
        assert member in members, member
        assert count >= 1


def test_role_scope_findings_cannot_be_allowlisted(tmp_path):
    src = _method("helper(p)")
    allow = {("src/maxim/mod.py", "C.m"): ({"role_scope": 1}, "nope")}
    _report, findings = _run(tmp_path, src, allow=allow)
    assert any("helper" not in f and "can never be allowlisted" in f for f in findings)
    assert any("a call to a router method" in f for f in findings)


# ───────────────────────────── role constructors (#1879) ─────────────────────────────

_COMP_FILE = "src/maxim/comp.py"
_COMP = """
from maxim.utils.call_identity import CallRole


class Comp:
    def __init__(self, llm=None, role: CallRole | None = None):
        self.role = role


class KwComp:
    def __init__(self, *, role: "CallRole"):
        self.role = role


class Plain:
    def __init__(self, role=None):
        self.kind = role


class Factory:
    def create_full_agent(self, *, fear_llm=None, fear_role=None):
        return None
"""
_CI = "from maxim.utils.call_identity import CallRole\nfrom maxim.comp import Comp, KwComp, Plain\n"
_KEY = ("src/maxim/mod.py", "f", "Comp")
_WHY = " (watched because src/maxim/comp.py::Comp.__init__ takes a CallRole)"


def _ctor(body: str, **kw) -> tuple[L.Report, list]:
    src = _CI + "def f(r, role, kw):\n" + textwrap.indent(textwrap.dedent(body), "    ")
    return _run(kw.pop("tmp_path"), src, files={_COMP_FILE: _COMP}, **kw)


def test_the_role_constructors_are_derived_from_callrole_annotations(tmp_path):
    report, _ = _ctor("pass\n", tmp_path=tmp_path)
    assert set(report.role_ctors) == {"Comp", "KwComp", "create_full_agent"}  # Plain's role is unannotated
    assert report.role_ctors["Comp"] == "src/maxim/comp.py::Comp.__init__ takes a CallRole"


def test_role_keywords_are_watched_only_when_listed(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "ROLE_KEYWORDS", {})
    report, _ = _ctor("pass\n", tmp_path=tmp_path)
    assert set(report.role_ctors) == {"Comp", "KwComp"}


def test_a_pinned_constructor_literal_passes(tmp_path):
    _r, findings = _ctor("Comp(r, role=CallRole.AUT)\n", tmp_path=tmp_path, ctors={_KEY: {"AUT": 1}})
    assert findings == []


def test_an_unpinned_constructor_literal_fails_and_names_the_entry(tmp_path):
    _r, findings = _ctor("Comp(r, role=CallRole.AUT)\n", tmp_path=tmp_path)
    assert findings == [
        f"src/maxim/mod.py:4 f: Comp(role=CallRole.AUT){_WHY} is not pinned in ROLE_CTOR_SITES. Review the role, then "
        "add ('src/maxim/mod.py', 'f', 'Comp'): {'AUT': 1} to ROLE_CTOR_SITES in scripts/lint_request_identity.py."
    ]


def test_a_wrong_constructor_member_fails(tmp_path):
    _r, findings = _ctor("Comp(r, role=CallRole.NARRATOR)\n", tmp_path=tmp_path, ctors={_KEY: {"AUT": 1}})
    assert findings == [
        f"src/maxim/mod.py:4 f: Comp(role=CallRole.NARRATOR){_WHY} but ROLE_CTOR_SITES pins CallRole.AUT",
        "ROLE_CTOR_SITES src/maxim/mod.py::f::Comp: stale, CallRole.AUT x1 pinned but x0 found",
    ]


def test_a_second_constructor_call_over_the_count_fails(tmp_path):
    body = "Comp(r, role=CallRole.AUT)\nComp(r, role=CallRole.AUT)\n"
    _r, findings = _ctor(body, tmp_path=tmp_path, ctors={_KEY: {"AUT": 1}})
    assert findings == [f"src/maxim/mod.py:4 f: Comp(role=CallRole.AUT){_WHY} x2 (lines 4, 5), ROLE_CTOR_SITES pins x1"]


def test_mixed_members_in_one_def_are_pinned_per_member(tmp_path):
    body = "Comp(r, role=CallRole.AUT)\nComp(r, role=CallRole.NARRATOR)\n"
    _r, findings = _ctor(body, tmp_path=tmp_path, ctors={_KEY: {"AUT": 1, "NARRATOR": 1}})
    assert findings == []


def test_a_stale_constructor_pin_fails(tmp_path):
    ctors = {_KEY: {"AUT": 1}, ("src/maxim/mod.py", "gone", "KwComp"): {"AUT": 1}}
    _r, findings = _ctor("Comp(r, role=CallRole.AUT)\n", tmp_path=tmp_path, ctors=ctors)
    assert findings == ["ROLE_CTOR_SITES src/maxim/mod.py::gone::KwComp: stale, CallRole.AUT x1 pinned but x0 found"]


@pytest.mark.parametrize(
    "expr", ["role", "self._role", "CallRole.AUT if r else None", "CallRole.BOGUS", "CALL_ROLE", "'aut'"]
)
def test_a_non_literal_constructor_role_fails_closed(tmp_path, expr):
    _r, findings = _ctor(f"KwComp(role={expr})\n", tmp_path=tmp_path)
    assert len(findings) == 1
    assert f"f: KwComp(role={expr}) passes a non-literal role (x1, allowed x0) (watched because" in findings[0]
    assert (
        "add ('src/maxim/mod.py', 'f', 'KwComp'): (1, '<why the role is forwarded>') to ROLE_CTOR_PASSTHROUGH"
        in (findings[0])
    )


def test_an_allowed_passthrough_passes_and_its_count_is_exact(tmp_path):
    key = ("src/maxim/mod.py", "f", "KwComp")
    _r, findings = _ctor("KwComp(role=role)\n", tmp_path=tmp_path, passthrough={key: (1, "forwarded")})
    assert findings == []
    _r, findings = _ctor("KwComp(role=role)\nKwComp(role=role)\n", tmp_path=tmp_path, passthrough={key: (1, "f")})
    assert len(findings) == 2 and all("(x2, allowed x1)" in f for f in findings)
    _r, findings = _ctor("pass\n", tmp_path=tmp_path, passthrough={key: (1, "forwarded")})
    assert findings == ["ROLE_CTOR_PASSTHROUGH src/maxim/mod.py::f::KwComp: stale, x1 allowed but x0 found"]


def test_a_passthrough_needs_a_reason(tmp_path):
    key = ("src/maxim/mod.py", "f", "KwComp")
    _r, findings = _ctor("KwComp(role=role)\n", tmp_path=tmp_path, passthrough={key: (1, "")})
    assert findings == ["ROLE_CTOR_PASSTHROUGH src/maxim/mod.py::f::KwComp: needs a reason"]


@pytest.mark.parametrize(
    "body, why",
    [
        ("Comp(r, CallRole.AUT)\n", "Comp(): pass role= by keyword, not positionally"),
        ("Comp(*kw)\n", "Comp(): a * / ** splat could carry role=; name it"),
        ("KwComp(**kw)\n", "KwComp(): a * / ** splat could carry role=; name it"),
    ],
)
def test_a_role_the_lint_cannot_see_is_a_shape_finding(tmp_path, body, why):
    report, findings = _ctor(body, tmp_path=tmp_path)
    (shape,) = _shape(report)
    assert shape.startswith(f"role constructor: {why} (watched because src/maxim/comp.py::") and len(findings) == 1


def test_a_role_constructor_without_a_role_is_not_a_finding(tmp_path):
    report, findings = _ctor("Comp(r)\nKwComp(*kw)\nPlain(role=role)\n", tmp_path=tmp_path)
    assert findings == [] and report.ctor_literals == report.ctor_dynamic == []


def test_constructor_calls_resolve_through_aliases_and_attributes(tmp_path):
    body = (
        "from maxim.comp import Comp as Renamed\n"
        "import maxim.comp as cm\n"
        "Renamed(r, role=CallRole.AUT)\n"
        "cm.Comp(r, role=CallRole.AUT)\n"
    )
    report, findings = _ctor(body, tmp_path=tmp_path, ctors={_KEY: {"AUT": 2}})
    assert findings == [] and len(report.ctor_literals) == 2


def test_role_keywords_pin_the_listed_parameter(tmp_path):
    body = "factory.create_full_agent(fear_llm=r, fear_role=CallRole.AUT)\nfactory.create_full_agent(fear_role=role)\n"
    report, findings = _ctor(body, tmp_path=tmp_path)
    assert [h.detail for h in report.ctor_literals] == ["fear_role=CallRole.AUT"]
    assert [h.detail for h in report.ctor_dynamic] == ["fear_role=role"]
    assert len(findings) == 2


def test_the_derivation_skips_call_identity(tmp_path):
    report, _ = _ctor("pass\n", tmp_path=tmp_path)
    assert "role_scope" not in report.role_ctors and "set_dispatch_role" not in report.role_ctors


# ── the fold round: aliases, subclasses, fields, values, attribute writes (#1879 review) ──

_MORE_FILE = "src/maxim/more.py"
_MORE = """
from dataclasses import dataclass
from typing import ClassVar

from maxim.comp import Comp as BaseComp
from maxim.utils.call_identity import CallRole

Alias = BaseComp


class Sub(BaseComp):
    def __init__(self, **kw):
        super().__init__(**kw)


class Pool:
    def submit(self, fn, role: CallRole):
        return fn


@dataclass
class Cfg:
    LIMIT: ClassVar[int] = 3
    name: str = ""
    role: CallRole | None = None
"""
_MORE_CI = _CI + "from maxim.more import Alias, Cfg, Pool, Sub\n"


def _more(body: str, **kw) -> tuple[L.Report, list]:
    src = _MORE_CI + "def f(r, role, kw):\n" + textwrap.indent(textwrap.dedent(body), "    ")
    return _run(kw.pop("tmp_path"), src, files={_COMP_FILE: _COMP, _MORE_FILE: _MORE}, **kw)


def test_the_fold_derivation_adds_aliases_subclasses_and_fields_but_not_functions(tmp_path):
    report, findings = _more("pass\n", tmp_path=tmp_path)
    assert findings == []
    assert set(report.role_ctors) == {"Comp", "KwComp", "create_full_agent", "Alias", "Sub", "Cfg"}
    assert report.role_ctors["Alias"] == "src/maxim/more.py::Alias aliases Comp"  # through the `as BaseComp` import
    assert report.role_ctors["Sub"] == "src/maxim/more.py::Sub subclasses Comp"
    assert report.role_ctors["Cfg"] == "src/maxim/more.py::Cfg has a CallRole field"


@pytest.mark.parametrize("call", ["Alias(role=CallRole.AUT)", "mm.Alias(role=CallRole.AUT)"])
def test_an_aliased_constructor_is_pinned_under_its_alias(tmp_path, call):
    """Arch SF1: ``AgenticMaximAgent = MaximAgent`` let ``AgenticMaximAgent(role=CallRole.NARRATOR)`` pass unseen."""
    _r, findings = _more(f"import maxim.more as mm\n{call}\n", tmp_path=tmp_path)
    assert len(findings) == 1
    assert (
        "Alias(role=CallRole.AUT) (watched because src/maxim/more.py::Alias aliases Comp) is not pinned"
        in (findings[0])
    )


def test_a_function_taking_a_callrole_does_not_watch_its_name(tmp_path):
    """Arch SF2: ``Pool.submit(…, role: CallRole)`` must not make every ``executor.submit(fn)`` a finding."""
    report, findings = _more("Pool().submit(r, CallRole.AUT)\nexecutor.submit(r, kw)\n", tmp_path=tmp_path)
    assert "submit" not in report.role_ctors and findings == []


def test_a_subclass_of_a_watched_class_is_watched(tmp_path):
    report, findings = _more("Sub(role=CallRole.AUT)\nSub()\nSub(**kw)\n", tmp_path=tmp_path)
    assert [h.detail for h in report.ctor_literals] == ["role=CallRole.AUT"]
    assert len(findings) == 2
    assert "Sub(role=CallRole.AUT) (watched because src/maxim/more.py::Sub subclasses Comp)" in findings[1]
    assert findings[0].startswith("src/maxim/mod.py:7 f: role constructor: Sub(): a * / ** splat could carry role=")


def test_a_callrole_field_is_watched_in_field_order(tmp_path):
    """The ClassVar is not a field, so ``role`` is positional index 1: two positional args reach it."""
    report, findings = _more('Cfg(name="n", role=CallRole.AUT)\nCfg("n", CallRole.AUT)\nCfg("n")\n', tmp_path=tmp_path)
    assert [h.detail for h in report.ctor_literals] == ["role=CallRole.AUT"]
    assert _shape(report)[0].startswith("role constructor: Cfg(): pass role= by keyword, not positionally")
    assert len(findings) == 2


@pytest.mark.parametrize(
    "body", ["functools.partial(Comp, role=CallRole.AUT)\n", "reg = {'c': Comp}\n", "use(Comp)\n", "make = KwComp\n"]
)
def test_a_constructor_used_as_a_value_fails_closed(tmp_path, body):
    report, findings = _more(body, tmp_path=tmp_path)
    assert len(report.ctor_values) == 1 and len(findings) == 1
    assert "is a role constructor used as a value (x1, allowed x0) (watched because src/maxim/comp.py::" in findings[0]
    key = ("src/maxim/mod.py", "f", report.ctor_values[0].kind)
    _r, findings = _more(body, tmp_path=tmp_path, values={key: (1, "called with role=CallRole.AUT in g")})
    assert findings == []


def test_reading_a_constructor_is_not_a_value_use(tmp_path):
    """isinstance, a class attribute, a base (Sub's) and the module-level alias (more.py's) read the class only."""
    report, findings = _more("isinstance(r, Comp)\nComp.__name__\nissubclass(r, (Comp, Sub))\n", tmp_path=tmp_path)
    assert report.ctor_values == [] and findings == []


@pytest.mark.parametrize(
    "body, attr",
    [
        ("r.role = CallRole.AUT\n", "role"),
        ("r._role = role\n", "_role"),
        ("r.role: CallRole = role\n", "role"),
        ("setattr(r, 'role', CallRole.AUT)\n", "role"),
        ("setattr(r, '_role', role)\n", "_role"),
        ("object.__setattr__(r, 'role', CallRole.AUT)\n", "role"),  # the frozen-dataclass idiom (delta NIT)
        ("r.__setattr__('_role', role)\n", "_role"),  # the bound form
        ("r.role = f'{x}'\n", "role"),  # an f-string is not a plain string constant
    ],
)
def test_a_role_attribute_write_outside_its_init_fails_closed(tmp_path, body, attr):
    report, findings = _more(body, tmp_path=tmp_path)
    assert [h.kind for h in report.role_attr_writes] == [attr] and len(findings) == 1
    assert "writes a role attribute outside a role constructor's own __init__ (x1, allowed x0)" in findings[0]
    assert (
        "The match is by attribute name: if the object is a role constructor's instance, pass the role" in (findings[0])
    )
    assert "if it is not, add ('src/maxim/mod.py', 'f', " in findings[0]
    assert "'<what the object is>') to ROLE_ATTR_WRITES with that reason" in findings[0]
    _r, findings = _more(body, tmp_path=tmp_path, attr_writes={("src/maxim/mod.py", "f", attr): (1, "why")})
    assert findings == []


@pytest.mark.parametrize(
    "body",
    [
        "cfg.role = 'companion'\n",  # AgentConfig.role, a mesh identity's role: str, a chat role (delta SHOULD-FIX)
        "cfg._role: str = 'leader'\n",
        "setattr(cfg, 'role', 'user')\n",
        "object.__setattr__(cfg, 'role', 'assistant')\n",
        "setattr(cfg, name, value)\n",  # a computed name: an accepted blind spot
    ],
)
def test_a_string_role_or_a_computed_name_is_not_a_role_attribute_write(tmp_path, body):
    report, findings = _more(body, tmp_path=tmp_path)
    assert report.role_attr_writes == [] and findings == []


def test_role_attribute_writes_in_a_watched_init_only_are_exempt(tmp_path):
    src = _MORE_CI + textwrap.dedent(
        """
        class W(Sub):
            def __init__(self, **kw):
                self.role = kw["role"]

            def reset(self):
                self.role = CallRole.AUT


        class NotWatched:
            def __init__(self, role):
                self.role = role


        def g(r, name, v):
            setattr(r, name, v)
        """
    )
    report, _ = _run(tmp_path, src, files={_COMP_FILE: _COMP, _MORE_FILE: _MORE})
    assert [h.qualname for h in report.role_attr_writes] == ["W.reset", "NotWatched.__init__"]


def test_an_allowlist_count_below_one_is_refused(tmp_path):
    key = ("src/maxim/mod.py", "f", "KwComp")
    for table, kw in [("ROLE_CTOR_PASSTHROUGH", "passthrough"), ("ROLE_CTOR_VALUES", "values")]:
        _r, findings = _ctor("pass\n", tmp_path=tmp_path, **{kw: {key: (0, "r")}})
        assert findings == [
            f"{table} src/maxim/mod.py::f::KwComp: count must be at least 1 (got 0); delete the entry instead"
        ]


def test_the_real_alias_is_pinned_like_its_class(tmp_path):
    """Arch SF1's live instance: the real tree's AgenticMaximAgent, called with a literal role, is a finding."""
    real = (REPO / "src/maxim/agents/maxim_agent.py").read_text()
    assert "\nAgenticMaximAgent = MaximAgent\n" in real
    src = "from maxim.agents import AgenticMaximAgent\nfrom maxim.utils.call_identity import CallRole\n"
    src += "def f():\n    AgenticMaximAgent(role=CallRole.NARRATOR)\n"
    stub = "from maxim.utils.call_identity import CallRole\nclass MaximAgent:\n    def __init__(self, *, role: CallRole):\n        pass\nAgenticMaximAgent = MaximAgent\n"
    _r, findings = _run(tmp_path, src, files={"src/maxim/agents/maxim_agent.py": stub})
    assert len(findings) == 1 and "AgenticMaximAgent(role=CallRole.NARRATOR) (watched because" in findings[0]


# ───────────────────────────── the allowlist ─────────────────────────────

_TWO_SETS = "from maxim.utils import http\nclass C:\n    def m(self):\n        http.set_context(a)\n        http.set_context(b)\n"


def test_an_exact_allowlist_count_passes(tmp_path):
    _r, findings = _run(tmp_path, _TWO_SETS, allow={("src/maxim/mod.py", "C.m"): ({"set_context": 2}, "r")})
    assert findings == []


def test_one_more_hit_than_the_count_fails(tmp_path):
    _r, findings = _run(tmp_path, _TWO_SETS, allow={("src/maxim/mod.py", "C.m"): ({"set_context": 1}, "r")})
    assert findings == ["src/maxim/mod.py:4 C.m: identity write `set_context` x2 (lines 4, 5), allowlisted x1"]


def test_fewer_hits_than_the_count_is_stale(tmp_path):
    _r, findings = _run(tmp_path, _TWO_SETS, allow={("src/maxim/mod.py", "C.m"): ({"set_context": 3}, "r")})
    assert findings == ["allowlist src/maxim/mod.py::C.m: stale, `set_context` x3 allowlisted but x2 found"]


def test_an_entry_for_another_kind_or_qualname_does_not_cover(tmp_path):
    allow = {
        ("src/maxim/mod.py", "C"): ({"set_context": 2}, "r"),
        ("src/maxim/mod.py", "C.m"): ({"context_scope": 2}, "r"),
    }
    _r, findings = _run(tmp_path, _TWO_SETS, allow=allow)
    assert sum("allowlisted x0" in f for f in findings) == 1
    assert sum("stale" in f for f in findings) == 2


@pytest.mark.parametrize(
    "src, qualname",
    [
        ("from maxim.utils import http\nhttp.set_context(c)\n", "<module>"),
        ("from maxim.utils import http\ndef f():\n    def g():\n        http.set_context(c)\n", "f.<locals>.g"),
        (
            "from maxim.utils import http\nclass A:\n    class B:\n        def m(self):\n            http.set_context(c)\n",
            "A.B.m",
        ),
        (
            "from maxim.utils import http\ndef f():\n    class K:\n        def m(self):\n            http.set_context(c)\n",
            "f.<locals>.K.m",
        ),
        ("from maxim.utils import http\ndef f():\n    g = lambda: http.set_context(c)\n", "f"),
        ("from maxim.utils import http\ndef f(x=http.new_request_context()):\n    pass\n", "<module>"),
    ],
)
def test_qualnames(tmp_path, src, qualname):
    report, _ = _run(tmp_path, src)
    assert {h.qualname for h in report.hits if h.file == "src/maxim/mod.py"} == {qualname}


def test_main_prints_the_count_and_exits_1_on_a_finding(tmp_path, capsys, monkeypatch):
    root = _tree(tmp_path, {"src/maxim/mod.py": _method("helper(p)")})
    monkeypatch.setattr(L, "ALLOWLIST", dict(_HTTP_ALLOW))
    monkeypatch.setattr(L, "ROLE_SITES", {("src/maxim/mod.py", "C.m"): ("AUT", 1)})
    monkeypatch.setattr(L, "ROLE_CTOR_SITES", {})
    monkeypatch.setattr(L, "ROLE_CTOR_PASSTHROUGH", {})
    monkeypatch.setattr(L, "ROLE_CTOR_VALUES", {})
    monkeypatch.setattr(L, "ROLE_ATTR_WRITES", {})
    assert L.main(root=root) == 1
    out = capsys.readouterr()
    assert (
        "lint_request_identity: 4 files, 1 identity writes (1 allowlisted sites), 1 role_scope sites "
        "(1 literal, 1 pinned), 0 role constructor calls (0 literal, 0 pinned; 0 forwarded, 0 allowed), "
        "0 constructor values (0 allowed), 0 role attribute writes (0 allowed), 1 findings" in (out.out)
    )
    assert "role_scope src/maxim/mod.py:" in out.out and "FAIL src/maxim/mod.py:" in out.err


def test_tests_are_not_scanned(tmp_path, monkeypatch):
    test_src = "from maxim.utils import http\nfrom maxim.comp import Comp\nhttp.set_context(c)\nComp(role=r)\n"
    root = _tree(tmp_path, {"tests/unit/test_x.py": test_src, _COMP_FILE: _COMP})
    monkeypatch.setattr(L, "ALLOWLIST", dict(_HTTP_ALLOW))
    monkeypatch.setattr(L, "ROLE_SITES", {})
    monkeypatch.setattr(L, "ROLE_CTOR_SITES", {})
    monkeypatch.setattr(L, "ROLE_CTOR_PASSTHROUGH", {})
    monkeypatch.setattr(L, "ROLE_CTOR_VALUES", {})
    monkeypatch.setattr(L, "ROLE_ATTR_WRITES", {})
    assert L.main(root=root) == 0


# ───────────────────────────── the real tree ─────────────────────────────


def test_the_allowlist_names_only_allowlistable_kinds_in_files_that_exist():
    for (file, _qualname), (kinds, reason) in L.ALLOWLIST.items():
        assert (REPO / file).is_file(), file
        assert reason and kinds and not set(kinds) & L.NEVER_ALLOWLISTED


@pytest.fixture(scope="module")
def real_report() -> L.Report:
    return L.scan(REPO)


def _real_judge(report: L.Report, allow=None, roles=None, ctors=None, passthrough=None) -> list[str]:
    return L.judge(
        report,
        L.ALLOWLIST if allow is None else allow,
        L.ROLE_SITES if roles is None else roles,
        ctor_sites=L.ROLE_CTOR_SITES if ctors is None else ctors,
        ctor_passthrough=L.ROLE_CTOR_PASSTHROUGH if passthrough is None else passthrough,
        ctor_values=L.ROLE_CTOR_VALUES,
        role_attr_writes=L.ROLE_ATTR_WRITES,
    )


def test_the_real_tree_is_clean(real_report):
    assert _real_judge(real_report) == []
    assert real_report.role_sites  # the scan saw the components' scopes


def test_a_new_write_in_the_real_tree_fails(real_report):
    """Deletion probe on the real allowlist: drop the router's claim entry, and the real tree fails on it."""
    allow = dict(L.ALLOWLIST)
    del allow[("src/maxim/models/language/router.py", "LLMRouter._complete_text")]
    findings = _real_judge(real_report, allow=allow)
    assert {f.split(": identity write ")[1].split(" ")[0] for f in findings} == {
        "`claim_call_role`",
        "`set_dispatch_role`",
    }


def test_the_real_role_primitives_are_counted_in_call_identity(real_report):
    """The move (review DNM-1) is seen: role_scope's own writes and the router's claim resolve to call_identity."""
    kinds = {(h.file, h.qualname, h.kind) for h in real_report.hits}
    assert (L.IDENT_FILE, "role_scope", "_current_role_token.set") in kinds
    assert (L.ROUTER_FILE, "LLMRouter._complete_text", "claim_call_role") in kinds
    assert not any(h.file == L.HTTP_FILE and h.kind in ("_RoleToken", "_dispatch_role.set") for h in real_report.hits)


def test_a_dropped_role_pin_in_the_real_tree_fails(real_report):
    """Deletion probe on the real ROLE_SITES: drop the scene manifest's pin, and the real tree fails on it."""
    roles = dict(L.ROLE_SITES)
    del roles[("src/maxim/simulation/narrator.py", "generate_scene_manifest")]
    assert _real_judge(real_report, roles=roles) == [
        f"src/maxim/simulation/narrator.py:{_line(real_report, 'generate_scene_manifest')} generate_scene_manifest: "
        "role_scope(CallRole.NARRATOR) is not pinned in ROLE_SITES. Review the role, then add "
        "('src/maxim/simulation/narrator.py', 'generate_scene_manifest'): ('NARRATOR', 1) to ROLE_SITES in "
        "scripts/lint_request_identity.py."
    ]


def test_a_raised_role_site_count_in_the_real_tree_is_stale(real_report):
    """Deletion probe on the count: pin two scopes where the tree has one, and the real tree fails on it."""
    roles = dict(L.ROLE_SITES)
    roles[("src/maxim/simulation/narrator.py", "generate_scene_manifest")] = ("NARRATOR", 2)
    assert _real_judge(real_report, roles=roles) == [
        "ROLE_SITES src/maxim/simulation/narrator.py::generate_scene_manifest: stale, CallRole.NARRATOR x2 pinned "
        "but x1 found"
    ]


def test_the_real_role_constructors_are_the_issues_list(real_report):
    """#1879's list (and create_full_agent's fear_role) is exactly what the derivation watches: a class losing its
    CallRole annotation, or a new role-taking def, moves this set."""
    assert (
        set(real_report.role_ctors)
        == {
            "AgenticMaximAgent",  # maxim_agent.py's module-level alias of MaximAgent (#1879 fold)
            "LLMWorker",
            "ExecAgent",
            "MaximAgent",
            "Narrator",
            "DMRuntime",
            "SpawnSubSimulationTool",
            "FearAgent",
            "EntityDesigner",
            "ToolPainBridge",
            "create_full_agent",
            "GenerateScenarioTool",  # B0b G7: the scenario tool's router calls carry its caller's role (dormant: no src construction)
            "_ScenarioLLM",  # B0b G7: generate_scenario's one router seam (simulation_generator.py)
            "generate_scenario",  # B0b G7: watched via ROLE_KEYWORDS (role=)
            "TimedCaller",  # B2 #1352: the timed router call (turn/timeout.py), built by LLMWorker with its own role
        }
    )


def test_the_constructor_tables_name_real_members_files_and_reasons():
    members, _fields, _methods = L.derive_tables(REPO)
    for (file, _qualname, _callee), pin in L.ROLE_CTOR_SITES.items():
        assert (REPO / file).is_file(), file
        assert pin and set(pin) <= members and all(n >= 1 for n in pin.values()), pin
    for (file, _qualname, _callee), (count, reason) in L.ROLE_CTOR_PASSTHROUGH.items():
        assert (REPO / file).is_file(), file
        assert count >= 1 and reason


def test_a_dropped_constructor_pin_in_the_real_tree_fails(real_report):
    """Deletion probe on the real ROLE_CTOR_SITES: drop the AUT's MaximAgent pin, and the real tree fails on it."""
    key = ("src/maxim/simulation/sim_aut_build.py", "_aut_maxim_agent", "MaximAgent")  # P1, moved (build_aut slice)
    ctors = dict(L.ROLE_CTOR_SITES)
    del ctors[key]
    findings = _real_judge(real_report, ctors=ctors)
    assert len(findings) == 1
    assert (
        "_aut_maxim_agent: MaximAgent(role=CallRole.AUT) (watched because src/maxim/agents/maxim_agent.py::"
        in (findings[0])
    )
    assert "is not pinned in ROLE_CTOR_SITES. Review the role" in findings[0]
    assert f"add {key!r}: {{'AUT': 1}} to ROLE_CTOR_SITES" in findings[0]


def test_a_flipped_constructor_member_in_the_real_tree_fails(real_report):
    """A wrong member at a constructor (#1879 item 2): the orchestrator's MaximAgent pinned AUT, the tree passes
    NARRATOR, so the real tree fails."""
    ctors = dict(L.ROLE_CTOR_SITES)
    ctors[("src/maxim/simulation/orchestrator.py", "start_simulation_mode", "MaximAgent")] = {"AUT": 1}
    findings = _real_judge(real_report, ctors=ctors)
    assert len(findings) == 2
    assert "MaximAgent(role=CallRole.NARRATOR) (watched because" in findings[0]
    assert findings[0].endswith("but ROLE_CTOR_SITES pins CallRole.AUT")
    assert "stale, CallRole.AUT x1 pinned but x0 found" in findings[1]


def test_a_dropped_passthrough_in_the_real_tree_fails(real_report):
    passthrough = dict(L.ROLE_CTOR_PASSTHROUGH)
    del passthrough[("src/maxim/agents/maxim_agent.py", "MaximAgent.__init__", "ExecAgent")]
    findings = _real_judge(real_report, passthrough=passthrough)
    assert len(findings) == 1 and "MaximAgent.__init__: ExecAgent(role=role) passes a non-literal role" in findings[0]


def _line(report: L.Report, qualname: str) -> int:
    return next(h.line for h in report.role_literals if h.qualname == qualname)
