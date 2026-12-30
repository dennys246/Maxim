"""FearAgent: General-purpose safety enforcement layer.

Provides risk assessment for potentially dangerous actions before execution.
Uses a self-hosted LLM for code analysis with deterministic settings. The review prompt holds the code whole, so it is
never sent to a cloud model, whatever the redaction policy; with no self-hosted model the built-in patterns decide.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING, Any

from maxim.utils.call_identity import CallRole, role_scope
from maxim.utils.cloud_redaction import self_hosted_only
from maxim.utils.input_source import derived_scope

if TYPE_CHECKING:
    from maxim.bridges.pain_bridge import PainCircuitBridge
    from maxim.models.language.router import LLMRouter

logger = logging.getLogger(__name__)


class DangerCategory(Enum):
    """Categories of potentially dangerous behavior."""

    CODE_EXECUTION = "code_execution"
    NETWORK_ACCESS = "network_access"
    FILE_SYSTEM = "file_system"
    DATA_EXFILTRATION = "data_exfiltration"
    PRIVILEGE_ESCALATION = "privilege_escalation"
    PERSISTENCE = "persistence"
    OBFUSCATION = "obfuscation"
    RESOURCE_EXHAUSTION = "resource_exhaustion"
    UNKNOWN = "unknown"


class RiskLevel(Enum):
    """Risk assessment levels."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class Finding:
    """A single security finding."""

    category: DangerCategory
    description: str
    location: str = ""  # file:line or action identifier
    severity: RiskLevel = RiskLevel.MEDIUM
    evidence: str = ""  # code snippet or action details


@dataclass
class ReviewResult:
    """Result of a FearAgent review."""

    allow: bool
    risk: RiskLevel
    findings: list[Finding] = field(default_factory=list)
    summary: str = ""
    reviewed_at: str = ""  # ISO timestamp
    reviewer: str = "FearAgent"


class FearAgent:
    """General-purpose safety enforcement agent.

    FearAgent reviews actions and code before execution, providing
    risk assessment and blocking dangerous operations when necessary.
    """

    # Patterns that trigger automatic review
    SUSPICIOUS_PATTERNS: dict[DangerCategory, list[str]] = {
        DangerCategory.CODE_EXECUTION: [
            r"\bsubprocess\b",
            r"\bos\.system\b",
            r"\bos\.popen\b",
            r"\beval\s*\(",
            r"\bexec\s*\(",
            r"\bcompile\s*\(",
            r"__import__\s*\(",
            r"\bimportlib\b",
        ],
        DangerCategory.NETWORK_ACCESS: [
            r"\bsocket\b",
            r"\brequests\b",
            r"\burllib\b",
            r"\bhttpx\b",
            r"\baiohttp\b",
            r"\bftplib\b",
            r"\bsmtplib\b",
        ],
        DangerCategory.FILE_SYSTEM: [
            r"\.write\s*\(",
            r"\.unlink\s*\(",
            r"\bos\.remove\b",
            r"\bshutil\.rmtree\b",
            r"\bos\.chmod\b",
            r"\bos\.chown\b",
        ],
        DangerCategory.OBFUSCATION: [
            r"base64\.b64decode.*exec",
            r"zlib\.decompress.*exec",
            r"\bmarshal\.loads\b",
            r"\bpickle\.loads\b",
        ],
        DangerCategory.PERSISTENCE: [
            r"\bcrontab\b",
            r"systemd",
            r"\.bashrc",
            r"\.profile",
            r"autostart",
            r"HKEY_",
        ],
    }

    def __init__(
        self,
        llm: LLMRouter | None = None,
        *,
        enabled: bool = True,
        strict_mode: bool = False,
        role: CallRole | None = None,
    ) -> None:
        """Initialize FearAgent.

        Args:
            llm: Optional LLM router for code analysis. If not provided, or if it has no self-hosted model,
                 FearAgent will use pattern matching only (less accurate).
            role: Whose cognition this gate's LLM calls are (#1227). Required when ``llm`` is given: a gate that
                thinks must say for whom, so a forgotten role is a ``TypeError``, never a silent ``unattributed``.
            enabled: Whether FearAgent is enabled. Cannot be changed after init.
            strict_mode: If True, block on any finding. Cannot be changed after init.
        """
        if llm is not None and not isinstance(role, CallRole):
            raise TypeError(f"FearAgent: role= must be a CallRole when llm= is given, got {role!r} (#1227)")
        self._llm = llm
        self._said_patterns_only = False
        self.role = role if role is not None else CallRole.UNATTRIBUTED
        # Use name-mangled attributes to make them harder to bypass
        self.__enabled = bool(enabled)
        self.__strict_mode = bool(strict_mode)
        self.__initialized = True

    @property
    def enabled(self) -> bool:
        """Check if FearAgent is enabled.

        This property is immutable after initialization to prevent
        programmatic disabling of security checks.
        """
        return self.__enabled

    @property
    def strict_mode(self) -> bool:
        """Check if strict mode is enabled.

        This property is immutable after initialization to prevent
        programmatic weakening of security checks.
        """
        return self.__strict_mode

    def review_code(
        self,
        code: str,
        *,
        source: str = "unknown",
        context: str = "",
    ) -> ReviewResult:
        """Review code for security risks.

        Args:
            code: The code to review.
            source: Source identifier (e.g., "huggingface:model_id").
            context: Additional context about why this code is being loaded.

        Returns:
            ReviewResult with allow/deny decision and findings.
        """
        if not self.__enabled:
            return ReviewResult(
                allow=True,
                risk=RiskLevel.LOW,
                summary="FearAgent disabled",
                reviewed_at=datetime.utcnow().isoformat(),
            )

        findings: list[Finding] = []

        # Pattern-based scanning (fast, always runs)
        for category, patterns in self.SUSPICIOUS_PATTERNS.items():
            for pattern in patterns:
                try:
                    matches = list(re.finditer(pattern, code, re.IGNORECASE))
                    for match in matches:
                        # Find line number
                        line_num = code[: match.start()].count("\n") + 1
                        findings.append(
                            Finding(
                                category=category,
                                description=f"Suspicious pattern: {pattern}",
                                location=f"{source}:{line_num}",
                                severity=RiskLevel.MEDIUM,
                                evidence=code[max(0, match.start() - 50) : match.end() + 50],
                            )
                        )
                except re.error:
                    # Skip invalid patterns
                    continue

        # LLM-based analysis (more accurate, if available)
        if self._llm and len(code) < 50000:  # Limit size for LLM
            llm_findings = self._analyze_with_llm(code, source, context)
            findings.extend(llm_findings)

        # Determine overall risk and allow decision
        risk = self._calculate_risk(findings)
        allow = self._should_allow(findings, risk)

        return ReviewResult(
            allow=allow,
            risk=risk,
            findings=findings,
            summary=self._summarize_findings(findings),
            reviewed_at=datetime.utcnow().isoformat(),
        )

    def review_action(
        self,
        action_type: str,
        action_params: dict[str, Any],
        *,
        agent_id: str = "",
        pain_bridge: "PainCircuitBridge | None" = None,
    ) -> ReviewResult:
        """Review an agent action before execution.

        Args:
            action_type: Type of action (e.g., "file_write", "shell_exec").
            action_params: Parameters for the action.
            agent_id: Identifier of the requesting agent.
            pain_bridge: Optional PainCircuitBridge for movement pain prediction.

        Returns:
            ReviewResult with allow/deny decision.
        """
        if not self.__enabled:
            return ReviewResult(
                allow=True,
                risk=RiskLevel.LOW,
                summary="FearAgent disabled",
                reviewed_at=datetime.utcnow().isoformat(),
            )

        findings: list[Finding] = []

        # Action-specific checks
        if action_type == "shell_exec":
            cmd = action_params.get("command", "")
            findings.extend(self._check_shell_command(cmd))
        elif action_type == "file_write":
            path = action_params.get("path", "")
            findings.extend(self._check_file_write(path))
        elif action_type == "network_request":
            url = action_params.get("url", "")
            findings.extend(self._check_network_request(url))

        # Check for predicted pain from movement
        if pain_bridge is not None and action_type in ("movement", "dn_movement"):
            action_sig = action_params.get("action_signature", "")
            if action_sig:
                should_gate, reason = pain_bridge.should_gate_action(action_sig)
                if should_gate:
                    findings.append(
                        Finding(
                            category=DangerCategory.RESOURCE_EXHAUSTION,
                            description=f"Predicted pain from movement: {reason}",
                            severity=RiskLevel.MEDIUM,
                        )
                    )

        # Check for predicted tool failure via ToolPainBridge
        if hasattr(self, "_tool_pain_bridge") and self._tool_pain_bridge is not None and action_type == "tool_call":
            tool_name = action_params.get("tool_name", "")
            should_gate, reason = self._tool_pain_bridge.should_gate_tool(tool_name, context=action_params)
            if should_gate:
                findings.append(
                    Finding(
                        category=DangerCategory.RESOURCE_EXHAUSTION,
                        description=f"Predicted tool failure: {reason}",
                        severity=RiskLevel.MEDIUM,
                    )
                )

        risk = self._calculate_risk(findings)
        allow = self._should_allow(findings, risk)

        return ReviewResult(
            allow=allow,
            risk=risk,
            findings=findings,
            summary=f"Action review: {action_type}",
            reviewed_at=datetime.utcnow().isoformat(),
        )

    def _analyze_with_llm(
        self,
        code: str,
        source: str,
        context: str,
    ) -> list[Finding]:
        """Use a self-hosted LLM to analyze code for security issues; no findings when there is none.

        ``self_hosted_only`` is what keeps the code off a cloud model; asking the router first only avoids a call that
        must fail."""
        if not self._llm:
            return []
        prompt = self._build_review_prompt(code, source, context)

        try:
            has_self_hosted = getattr(self._llm, "has_self_hosted_provider", None)
            if callable(has_self_hosted) and not has_self_hosted():
                if not self._said_patterns_only:
                    self._said_patterns_only = True
                    logger.warning(
                        "Safety review: no self-hosted model qualifies (the code may go only to an in-process model, a "
                        "Maxim peer, or a local server whose address can only be a private one, and never through a "
                        "proxy that can read it), so the built-in patterns decide alone. If a proxy is configured, "
                        "list the server's host in NO_PROXY"
                    )
                return []
            # Use deterministic settings for consistent reviews
            llm = self._llm
            with self_hosted_only():
                with derived_scope():  # #1944 PR B2: a derived call (D1)
                    with role_scope(self.role):
                        result = llm.generate_json(
                            prompt,
                            temperature=0.0,
                            max_tokens=2048,
                        )

            if not result:
                return []

            findings = []
            for item in result.get("findings", []):
                try:
                    category_str = item.get("category", "unknown")
                    try:
                        category = DangerCategory(category_str)
                    except ValueError:
                        category = DangerCategory.UNKNOWN

                    severity_str = item.get("severity", "medium")
                    try:
                        severity = RiskLevel(severity_str)
                    except ValueError:
                        severity = RiskLevel.MEDIUM

                    findings.append(
                        Finding(
                            category=category,
                            description=item.get("description", ""),
                            location=item.get("location", source),
                            severity=severity,
                            evidence=item.get("evidence", ""),
                        )
                    )
                except (ValueError, KeyError):
                    continue

            return findings

        except Exception as e:
            logger.warning(f"LLM analysis failed: {e}")
            return []

    def _build_review_prompt(self, code: str, source: str, context: str) -> str:
        """Build the prompt for LLM code review."""
        # Truncate code if too long
        max_code_len = 30000
        if len(code) > max_code_len:
            code = code[:max_code_len] + "\n... [truncated]"

        return f"""You are a security reviewer analyzing code for potential risks.
Review the following code and identify any security concerns.

Source: {source}
Context: {context or "Code loaded for execution"}

Code to review:
```
{code}
```

Analyze for these categories:
- code_execution: subprocess, eval, exec, os.system, dynamic imports
- network_access: socket, requests, urllib, any network calls
- file_system: file writes, deletes, permission changes
- data_exfiltration: encoding + network, suspicious data handling
- privilege_escalation: sudo, setuid, capability changes
- persistence: cron, systemd, autostart mechanisms
- obfuscation: base64 decode+exec, marshalled code, pickle loads

Return JSON with this structure:
{{
    "findings": [
        {{
            "category": "category_name",
            "description": "what the code does",
            "location": "line or function name",
            "severity": "low|medium|high|critical",
            "evidence": "relevant code snippet"
        }}
    ],
    "overall_risk": "low|medium|high|critical",
    "summary": "brief summary of findings"
}}

If no issues found, return: {{"findings": [], "overall_risk": "low", "summary": "No security concerns identified"}}
"""

    def _check_shell_command(self, cmd: str) -> list[Finding]:
        """Check a shell command for dangerous patterns."""
        findings = []
        dangerous = [
            ("rm -rf", "Recursive delete"),
            ("chmod 777", "World-writable permissions"),
            (r"curl.*\|.*sh", "Remote script execution"),
            (r"wget.*\|.*sh", "Remote script execution"),
            ("> /dev/sd", "Direct disk write"),
            ("dd if=", "Direct disk operation"),
            ("mkfs", "Filesystem formatting"),
            (":(){:|:&};:", "Fork bomb"),
        ]

        for pattern, desc in dangerous:
            if re.search(pattern, cmd, re.IGNORECASE):
                findings.append(
                    Finding(
                        category=DangerCategory.CODE_EXECUTION,
                        description=desc,
                        evidence=cmd,
                        severity=RiskLevel.HIGH,
                    )
                )

        return findings

    def _check_file_write(self, path: str) -> list[Finding]:
        """Check a file write path for dangerous locations."""
        findings = []
        dangerous_paths = [
            ("/etc/", "System configuration"),
            ("/usr/", "System binaries"),
            ("/bin/", "System binaries"),
            ("/sbin/", "System binaries"),
            (".bashrc", "Shell configuration"),
            (".profile", "Shell configuration"),
            (".ssh/", "SSH configuration"),
            ("cron", "Scheduled tasks"),
            ("systemd", "System services"),
            ("/boot/", "Boot configuration"),
        ]

        for dangerous, desc in dangerous_paths:
            if dangerous in path:
                findings.append(
                    Finding(
                        category=DangerCategory.PERSISTENCE,
                        description=f"Write to sensitive location ({desc}): {dangerous}",
                        location=path,
                        severity=RiskLevel.HIGH,
                    )
                )

        return findings

    def _check_network_request(self, url: str) -> list[Finding]:
        """Check a network request URL."""
        findings = []

        # Check for direct IP addresses
        if re.match(r"https?://\d+\.\d+\.\d+\.\d+", url):
            findings.append(
                Finding(
                    category=DangerCategory.NETWORK_ACCESS,
                    description="Direct IP address connection",
                    evidence=url,
                    severity=RiskLevel.MEDIUM,
                )
            )

        # Check for non-standard ports
        port_match = re.search(r":(\d+)", url)
        if port_match:
            port = int(port_match.group(1))
            if port not in (80, 443, 8080, 8443):
                findings.append(
                    Finding(
                        category=DangerCategory.NETWORK_ACCESS,
                        description=f"Non-standard port: {port}",
                        evidence=url,
                        severity=RiskLevel.LOW,
                    )
                )

        return findings

    def _calculate_risk(self, findings: list[Finding]) -> RiskLevel:
        """Calculate overall risk from findings."""
        if not findings:
            return RiskLevel.LOW

        severities = [f.severity for f in findings]

        if RiskLevel.CRITICAL in severities:
            return RiskLevel.CRITICAL
        if severities.count(RiskLevel.HIGH) >= 2:
            return RiskLevel.CRITICAL
        if RiskLevel.HIGH in severities:
            return RiskLevel.HIGH
        if severities.count(RiskLevel.MEDIUM) >= 3:
            return RiskLevel.HIGH
        if RiskLevel.MEDIUM in severities:
            return RiskLevel.MEDIUM

        return RiskLevel.LOW

    def _should_allow(self, findings: list[Finding], risk: RiskLevel) -> bool:
        """Determine if action should be allowed."""
        if self.__strict_mode and findings:
            return False

        # Block critical and high risk by default
        if risk in (RiskLevel.CRITICAL, RiskLevel.HIGH):
            return False

        return True

    def _summarize_findings(self, findings: list[Finding]) -> str:
        """Create a human-readable summary of findings."""
        if not findings:
            return "No security concerns identified."

        by_category: dict[DangerCategory, int] = {}
        for f in findings:
            by_category[f.category] = by_category.get(f.category, 0) + 1

        parts = [f"{cat.value}: {count}" for cat, count in by_category.items()]
        return f"Found {len(findings)} concerns: " + ", ".join(parts)
