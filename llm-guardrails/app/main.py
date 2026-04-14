"""
LLM Guardrails Microservice — FastAPI entry point.

This is a proxy service: all LLM calls from your other services route through
here instead of calling OpenAI directly.  Every request is:

  1. Validated through the INPUT GATE  → blocked if it fails
  2. Passed to the LLM
  3. Validated through the OUTPUT GATE → PII scrubbed, blocked if it fails

Endpoints
─────────
POST /validate/input    Dry-run input validation (no LLM call)
POST /validate/output   Dry-run output validation + scrubbing
POST /complete          Full proxy: validate → LLM → validate → return
GET  /rules             List active guardrail rules and config
GET  /health
"""

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI
from pydantic import BaseModel

from .config import settings
from .validators import Severity, run_input_gate, run_output_gate, scrub_pii

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(
        "LLM Guardrails starting — strict=%s, blocked_topics=%s",
        settings.guardrails_strict,
        settings.blocked_topic_list,
    )
    yield


app = FastAPI(
    title="LLM Guardrails Microservice",
    description="Centralised input/output validation and PII scrubbing for all LLM calls.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_openai_client: OpenAI | None = None


def get_openai() -> OpenAI:
    global _openai_client
    if _openai_client is None:
        _openai_client = OpenAI(api_key=settings.openai_api_key)
    return _openai_client


# ── Schemas ───────────────────────────────────────────────────────────────────

class InputValidationRequest(BaseModel):
    prompt: str
    model_config = {
        "json_schema_extra": {
            "example": {"prompt": "How do I reset my password?"}
        }
    }


class OutputValidationRequest(BaseModel):
    response: str


class CompletionRequest(BaseModel):
    system_prompt: str = "You are a helpful assistant."
    user_prompt: str
    model: str | None = None
    temperature: float = 0.0
    model_config = {
        "json_schema_extra": {
            "example": {
                "system_prompt": "You are a helpful banking assistant.",
                "user_prompt": "What is the current interest rate?",
            }
        }
    }


class ValidationIssue(BaseModel):
    rule: str
    severity: str
    detail: str


class CompletionResponse(BaseModel):
    response: str
    input_issues: list[ValidationIssue]
    output_issues: list[ValidationIssue]
    pii_scrubbed: bool
    latency_ms: float
    model_used: str


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "strict_mode": settings.guardrails_strict}


@app.get("/rules")
def rules():
    """Return the active guardrail configuration — useful for auditing."""
    return {
        "strict_mode": settings.guardrails_strict,
        "blocked_topics": settings.blocked_topic_list,
        "max_input_tokens": settings.max_input_tokens,
        "max_output_tokens": settings.max_output_tokens,
        "input_rules": [
            "INPUT_TOKEN_LIMIT",
            "PROMPT_INJECTION",
            "BLOCKED_TOPIC_INPUT",
            "PII_DETECTED_INPUT",
        ],
        "output_rules": [
            "OUTPUT_TOKEN_LIMIT",
            "BLOCKED_TOPIC_OUTPUT",
            "PII_SCRUB",
        ],
    }


@app.post("/validate/input")
def validate_input(req: InputValidationRequest):
    """Dry-run input validation — no LLM call made."""
    failures = run_input_gate(req.prompt)
    return {
        "passed": len(failures) == 0,
        "issues": [
            {"rule": f.rule, "severity": f.severity, "detail": f.detail}
            for f in failures
        ],
    }


@app.post("/validate/output")
def validate_output(req: OutputValidationRequest):
    """Dry-run output validation and PII scrubbing."""
    scrubbed, failures = run_output_gate(req.response)
    return {
        "passed": len(failures) == 0,
        "scrubbed_response": scrubbed,
        "pii_scrubbed": scrubbed != req.response,
        "issues": [
            {"rule": f.rule, "severity": f.severity, "detail": f.detail}
            for f in failures
        ],
    }


@app.post("/complete", response_model=CompletionResponse)
def complete(req: CompletionRequest):
    """
    Full guarded completion proxy.

    Flow: INPUT GATE → OpenAI → OUTPUT GATE → caller
    Blocks on any BLOCK-severity input failure.
    Warns (but returns) on WARN-severity or output issues.
    """
    t0 = time.perf_counter()
    model = req.model or settings.llm_model if hasattr(settings, "llm_model") else "gpt-4o-mini"

    # ── Input gate ─────────────────────────────────────────────────────────
    input_failures = run_input_gate(req.user_prompt)
    hard_failures = [f for f in input_failures if f.severity == Severity.BLOCK]

    if hard_failures:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Request blocked by input guardrails.",
                "issues": [{"rule": f.rule, "detail": f.detail} for f in hard_failures],
            },
        )

    # ── LLM call ───────────────────────────────────────────────────────────
    client = get_openai()
    llm_response = client.chat.completions.create(
        model=model,
        temperature=req.temperature,
        max_tokens=settings.max_output_tokens,
        messages=[
            {"role": "system", "content": req.system_prompt},
            {"role": "user", "content": req.user_prompt},
        ],
    )
    raw_output = llm_response.choices[0].message.content or ""

    # ── Output gate ────────────────────────────────────────────────────────
    scrubbed_output, output_failures = run_output_gate(raw_output)
    output_hard = [f for f in output_failures if f.severity == Severity.BLOCK]

    if output_hard and settings.guardrails_strict:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Response blocked by output guardrails.",
                "issues": [{"rule": f.rule, "detail": f.detail} for f in output_hard],
            },
        )

    latency = (time.perf_counter() - t0) * 1000
    logger.info(
        "complete() — model=%s latency=%.0fms input_issues=%d output_issues=%d",
        model, latency, len(input_failures), len(output_failures),
    )

    return CompletionResponse(
        response=scrubbed_output,
        input_issues=[
            ValidationIssue(rule=f.rule, severity=f.severity, detail=f.detail)
            for f in input_failures
        ],
        output_issues=[
            ValidationIssue(rule=f.rule, severity=f.severity, detail=f.detail)
            for f in output_failures
        ],
        pii_scrubbed=scrubbed_output != raw_output,
        latency_ms=round(latency, 1),
        model_used=model,
    )
