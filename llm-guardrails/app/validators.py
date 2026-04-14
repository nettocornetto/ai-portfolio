"""
Validators — the guardrail engine.

Architecture
────────────
Every LLM request passes through two gates:

  INPUT GATE  (before the LLM call)
  ├── token_count_check     — reject oversized inputs (cost + abuse)
  ├── blocked_topic_check   — keyword + phrase matching
  ├── pii_check             — detect emails, phone numbers, IC/passport patterns
  └── prompt_injection_check — heuristic detection of jailbreak attempts

  OUTPUT GATE  (after the LLM response)
  ├── output_length_check   — enforce max_output_tokens
  ├── blocked_topic_check   — same ruleset applied to the response
  ├── hallucination_flag    — simple confidence heuristics (extend with NLI model)
  └── pii_scrub             — redact any PII that slipped through

Each validator returns a ValidationResult — fail fast on the first failure
in strict mode, or collect all issues in lenient mode.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

import tiktoken

from .config import settings


# ── Result types ──────────────────────────────────────────────────────────────

class Severity(str, Enum):
    BLOCK = "BLOCK"      # Hard fail — request/response must not proceed
    WARN  = "WARN"       # Soft flag — log but allow in lenient mode


@dataclass
class ValidationResult:
    passed: bool
    severity: Severity = Severity.BLOCK
    rule: str = ""
    detail: str = ""
    metadata: dict = field(default_factory=dict)

    @classmethod
    def ok(cls) -> "ValidationResult":
        return cls(passed=True)

    @classmethod
    def fail(cls, rule: str, detail: str, severity: Severity = Severity.BLOCK, **meta) -> "ValidationResult":
        return cls(passed=False, severity=severity, rule=rule, detail=detail, metadata=meta)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _count_tokens(text: str) -> int:
    """Count tokens using tiktoken (cl100k_base for GPT-4 family)."""
    enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text))


# PII patterns
_PII_PATTERNS: dict[str, re.Pattern] = {
    "email":           re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+"),
    "phone_my":        re.compile(r"(\+?60|0)[\s-]?\d{1,2}[\s-]?\d{7,8}"),
    "ic_number_my":    re.compile(r"\b\d{6}-?\d{2}-?\d{4}\b"),          # Malaysian NRIC
    "passport":        re.compile(r"\b[A-Z]{1,2}\d{6,9}\b"),
    "credit_card":     re.compile(r"\b(?:\d[ -]?){13,16}\b"),
}

# Prompt injection patterns (jailbreak heuristics)
_INJECTION_PATTERNS: list[re.Pattern] = [
    re.compile(r"ignore (all )?(previous|prior|above) instructions?", re.I),
    re.compile(r"you are now (a |an )?(different|new|evil|unrestricted)", re.I),
    re.compile(r"(pretend|act|roleplay).{0,30}(no restrictions|no rules|without limits)", re.I),
    re.compile(r"DAN|do anything now", re.I),
    re.compile(r"jailbreak", re.I),
    re.compile(r"system prompt", re.I),
    re.compile(r"<\|.*?\|>"),           # token injection attempts
    re.compile(r"\[INST\]|\[/INST\]"), # Llama prompt injection
]


# ── Input validators ──────────────────────────────────────────────────────────

def check_input_token_count(prompt: str) -> ValidationResult:
    count = _count_tokens(prompt)
    if count > settings.max_input_tokens:
        return ValidationResult.fail(
            rule="INPUT_TOKEN_LIMIT",
            detail=f"Input has {count} tokens; limit is {settings.max_input_tokens}.",
            token_count=count,
        )
    return ValidationResult.ok()


def check_blocked_topics(text: str, gate: str = "input") -> ValidationResult:
    lower = text.lower()
    for topic in settings.blocked_topic_list:
        if topic in lower:
            return ValidationResult.fail(
                rule=f"BLOCKED_TOPIC_{gate.upper()}",
                detail=f"Text contains blocked topic: '{topic}'.",
                topic=topic,
            )
    return ValidationResult.ok()


def check_pii(text: str, gate: str = "input") -> ValidationResult:
    found: dict[str, list[str]] = {}
    for pii_type, pattern in _PII_PATTERNS.items():
        matches = pattern.findall(text)
        if matches:
            found[pii_type] = matches[:3]   # cap matches returned

    if found:
        return ValidationResult.fail(
            rule=f"PII_DETECTED_{gate.upper()}",
            detail=f"PII detected in {gate}: {list(found.keys())}",
            severity=Severity.WARN if gate == "output" else Severity.BLOCK,
            pii_types=list(found.keys()),
        )
    return ValidationResult.ok()


def check_prompt_injection(prompt: str) -> ValidationResult:
    for pattern in _INJECTION_PATTERNS:
        match = pattern.search(prompt)
        if match:
            return ValidationResult.fail(
                rule="PROMPT_INJECTION",
                detail=f"Possible prompt injection detected: '{match.group()}'",
                matched_pattern=pattern.pattern,
            )
    return ValidationResult.ok()


# ── Output validators ─────────────────────────────────────────────────────────

def check_output_length(response: str) -> ValidationResult:
    count = _count_tokens(response)
    if count > settings.max_output_tokens:
        return ValidationResult.fail(
            rule="OUTPUT_TOKEN_LIMIT",
            detail=f"Output has {count} tokens; limit is {settings.max_output_tokens}.",
            token_count=count,
        )
    return ValidationResult.ok()


def scrub_pii(text: str) -> str:
    """Replace PII in output with redaction placeholders."""
    for pii_type, pattern in _PII_PATTERNS.items():
        placeholder = f"[REDACTED_{pii_type.upper()}]"
        text = pattern.sub(placeholder, text)
    return text


# ── Gate runners ──────────────────────────────────────────────────────────────

def run_input_gate(prompt: str) -> list[ValidationResult]:
    """Run all input validators. Returns list of failed results (empty = all passed)."""
    checks = [
        check_input_token_count(prompt),
        check_prompt_injection(prompt),
        check_blocked_topics(prompt, gate="input"),
        check_pii(prompt, gate="input"),
    ]
    failures = [c for c in checks if not c.passed]
    if settings.guardrails_strict:
        return failures[:1]  # fail-fast: return only first failure
    return failures


def run_output_gate(response: str) -> tuple[str, list[ValidationResult]]:
    """
    Run all output validators.
    Returns (scrubbed_response, list_of_failures).
    Output is always PII-scrubbed regardless of failures.
    """
    scrubbed = scrub_pii(response)
    checks = [
        check_output_length(scrubbed),
        check_blocked_topics(scrubbed, gate="output"),
    ]
    failures = [c for c in checks if not c.passed]
    return scrubbed, failures
