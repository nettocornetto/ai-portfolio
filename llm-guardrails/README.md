# LLM Guardrails Microservice

> **Resume claim:** _Standardized AI governance by developing a containerized LLM validation microservice, enforcing enterprise-wide guardrails for generative AI outputs_

---

## What it does

A centralised proxy service that sits between your applications and any LLM.
Instead of each service calling OpenAI directly, they call this service, which:

```
Your App → POST /complete → INPUT GATE → OpenAI → OUTPUT GATE → scrubbed response
```

Every LLM call is validated before AND after — no PII leaks, no blocked topic responses, no jailbreaks.

## Gate Architecture

```
INPUT GATE                          OUTPUT GATE
───────────                         ────────────
Token count check                   Token count check
Prompt injection detection          Blocked topic filter
Blocked topic filter                PII scrubbing (always runs)
PII detection
```

## Active Rules (configurable via .env)

| Rule | Gate | Severity | Description |
|------|------|----------|-------------|
| `INPUT_TOKEN_LIMIT` | Input | BLOCK | Rejects inputs over `MAX_INPUT_TOKENS` |
| `PROMPT_INJECTION` | Input | BLOCK | Detects jailbreak patterns |
| `BLOCKED_TOPIC_INPUT` | Input | BLOCK | Blocks configured topics |
| `PII_DETECTED_INPUT` | Input | BLOCK | Detects emails, phone numbers, ICs |
| `OUTPUT_TOKEN_LIMIT` | Output | BLOCK | Enforces max output size |
| `BLOCKED_TOPIC_OUTPUT` | Output | BLOCK | Catches topic leakage in responses |
| `PII_SCRUB` | Output | Auto | Always redacts PII from all responses |

## Usage from other services

```python
import httpx

response = httpx.post("http://llm-guardrails:8003/complete", json={
    "system_prompt": "You are a helpful banking assistant.",
    "user_prompt": user_input,
})

if response.status_code == 422:
    # Blocked — show user a safe error message
    print(response.json()["detail"]["issues"])
else:
    answer = response.json()["response"]
```

## What to learn here

| Concept | Where to look |
|---------|--------------|
| Fail-fast vs lenient mode | `validators.py → run_input_gate()` |
| PII regex patterns | `validators.py → _PII_PATTERNS` |
| Jailbreak heuristics | `validators.py → _INJECTION_PATTERNS` |
| Why proxy pattern? | `main.py → complete()` — one place to update all rules |

## Production upgrades

- Add a **NLI (Natural Language Inference) model** for semantic topic detection instead of keyword matching
- Store every blocked request in **DynamoDB / PostgreSQL** for audit trails
- Add **rate limiting** (per API key, per IP) — use Redis + slowapi
- Integrate **AWS Bedrock Guardrails** or **Nvidia NeMo Guardrails** as an additional layer
- Add **Prometheus metrics** — blocked request rate, PII scrub rate, latency p99
