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
    tmp_path: Path, src: str, rel: str = "src/maxim/mod.py", allow: dict | None = None, roles: dict | None = None
) -> tuple[L.Report, list]:
    root = _tree(tmp_path, {rel: src})
    report = L.scan(root)
    return report, L.judge(report, {**_HTTP_ALLOW, **(allow or {})}, roles or {})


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
    report, findings = _run(tmp_path, src, roles={("src/maxim/mod.py", "f"): "AUT"})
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
    _r, findings = _run(tmp_path, _LIT, roles={("src/maxim/mod.py", "f"): "NARRATOR"})
    assert findings == []


def test_an_unpinned_literal_role_fails(tmp_path):
    _r, findings = _run(tmp_path, _LIT)
    assert findings == ["src/maxim/mod.py:4 f: role_scope(CallRole.NARRATOR) is not pinned in ROLE_SITES"]


def test_a_mismatched_literal_role_fails(tmp_path):
    _r, findings = _run(tmp_path, _LIT, roles={("src/maxim/mod.py", "f"): "AUT"})
    assert findings == ["src/maxim/mod.py:4 f: role_scope(CallRole.NARRATOR) but ROLE_SITES pins CallRole.AUT"]


def test_a_stale_role_site_fails(tmp_path):
    roles = {("src/maxim/mod.py", "f"): "NARRATOR", ("src/maxim/mod.py", "gone"): "AUT"}
    _r, findings = _run(tmp_path, _LIT, roles=roles)
    assert findings == ["ROLE_SITES src/maxim/mod.py::gone: stale, no role_scope(CallRole.AUT) site found"]


def test_two_sites_in_one_def_each_match_the_pin(tmp_path):
    src = _LIT + "    with role_scope(CallRole.AUT):\n        r.generate(p)\n"
    _r, findings = _run(tmp_path, src, roles={("src/maxim/mod.py", "f"): "NARRATOR"})
    assert findings == ["src/maxim/mod.py:6 f: role_scope(CallRole.AUT) but ROLE_SITES pins CallRole.NARRATOR"]


@pytest.mark.parametrize("arg", ["self.role", "self._role"])
def test_self_role_sites_are_not_pinned(tmp_path, arg):
    report, findings = _run(tmp_path, _method("self._router.generate(p)", arg))
    assert report.role_literals == [] and findings == []


def test_a_bad_role_argument_is_a_shape_finding_not_a_role_site(tmp_path):
    report, _ = _run(tmp_path, _method("self._router.generate(p)", "CallRole.BOGUS"))
    assert report.role_literals == []


def test_role_sites_names_only_real_members_in_files_that_exist():
    members, _fields, _methods = L.derive_tables(REPO)
    for (file, _qualname), member in L.ROLE_SITES.items():
        assert (REPO / file).is_file(), file
        assert member in members, member


def test_role_scope_findings_cannot_be_allowlisted(tmp_path):
    src = _method("helper(p)")
    allow = {("src/maxim/mod.py", "C.m"): ({"role_scope": 1}, "nope")}
    _report, findings = _run(tmp_path, src, allow=allow)
    assert any("helper" not in f and "can never be allowlisted" in f for f in findings)
    assert any("a call to a router method" in f for f in findings)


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
    monkeypatch.setattr(L, "ROLE_SITES", {("src/maxim/mod.py", "C.m"): "AUT"})
    assert L.main(root=root) == 1
    out = capsys.readouterr()
    assert (
        "lint_request_identity: 4 files, 1 identity writes (1 allowlisted sites), 1 role_scope sites "
        "(1 literal, 1 pinned), 1 findings" in (out.out)
    )
    assert "role_scope src/maxim/mod.py:" in out.out and "FAIL src/maxim/mod.py:" in out.err


def test_tests_are_not_scanned(tmp_path, monkeypatch):
    root = _tree(tmp_path, {"tests/unit/test_x.py": "from maxim.utils import http\nhttp.set_context(c)\n"})
    monkeypatch.setattr(L, "ALLOWLIST", dict(_HTTP_ALLOW))
    monkeypatch.setattr(L, "ROLE_SITES", {})
    assert L.main(root=root) == 0


# ───────────────────────────── the real tree ─────────────────────────────


def test_the_allowlist_names_only_allowlistable_kinds_in_files_that_exist():
    for (file, _qualname), (kinds, reason) in L.ALLOWLIST.items():
        assert (REPO / file).is_file(), file
        assert reason and kinds and not set(kinds) & L.NEVER_ALLOWLISTED


@pytest.fixture(scope="module")
def real_report() -> L.Report:
    return L.scan(REPO)


def test_the_real_tree_is_clean(real_report):
    assert L.judge(real_report, L.ALLOWLIST, L.ROLE_SITES) == []
    assert real_report.role_sites  # the scan saw the components' scopes


def test_a_new_write_in_the_real_tree_fails(real_report):
    """Deletion probe on the real allowlist: drop the router's claim entry, and the real tree fails on it."""
    allow = dict(L.ALLOWLIST)
    del allow[("src/maxim/models/language/router.py", "LLMRouter._complete_text")]
    findings = L.judge(real_report, allow, L.ROLE_SITES)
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
    assert L.judge(real_report, L.ALLOWLIST, roles) == [
        f"src/maxim/simulation/narrator.py:{_line(real_report, 'generate_scene_manifest')} generate_scene_manifest: "
        "role_scope(CallRole.NARRATOR) is not pinned in ROLE_SITES"
    ]


def _line(report: L.Report, qualname: str) -> int:
    return next(h.line for h in report.role_literals if h.qualname == qualname)
