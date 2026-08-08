"""
LLM calls for the payment-integrity POC (OpenAI), with structured output and
a guardrail check on every response.

Two calls live here:
  - draft_structured_finding: turns the numeric evidence from steps 1-4 into
    a reviewer-facing narrative.
  - draft_document_review: compares a synthetic clinical note to the billed
    level of service (only run when the agent decides it's warranted).

Both calls:
  - Force JSON-schema output rather than freeform prose, so the response is
    a fixed, parseable shape instead of "hope the model formats it right".
  - Are verified after the call: the narrative call must cite only numbers
    that actually appear in the evidence dict; the document-review call must
    quote a phrase that actually appears in the note. If verification fails,
    or the API/SDK isn't available, both fall back to a safe default rather
    than showing unverified model output.
  - Never raise: any failure degrades to the fallback so the demo keeps
    working end to end without an API key.

Configuration (environment variables):
  OPENAI_API_KEY   required to enable generation; absent means template mode
  OPENAI_MODEL     optional model override (default below)
"""

import json
import os

# gpt-5.6-luna is the cost-optimized model in the GPT-5.6 family, which is
# more than sufficient for this task. Override with OPENAI_MODEL, e.g.
# gpt-5.6-terra or gpt-5.6-sol.
DEFAULT_MODEL = "gpt-5.6-luna"
MAX_OUTPUT_TOKENS = 500

# ---------------------------------------------------------------------------
# Step: reviewer-facing narrative over the numeric evidence
# ---------------------------------------------------------------------------

NARRATIVE_SYSTEM_PROMPT = """You are drafting reviewer-facing findings for a \
healthcare payment integrity team.

You will receive structured evidence about one provider that has already \
been scored by an upstream statistical pipeline. Respond ONLY with JSON \
matching the given schema.

Rules, which are strict:
- "cited_figures" must contain ONLY numbers copied verbatim from the \
evidence you were given (the z-scores, dollar amounts, or claim volumes). \
Never invent, estimate, or recompute a number, and never include a number \
that was not given to you.
- Do not change or second-guess the risk classification you are given.
- Do not assert that fraud occurred. These are statistical signals, not \
findings of wrongdoing. "summary" and "recommendation" must use hedged \
language such as "consistent with" or "warrants review".
- "human_review_required" must always be true.
- "summary" and "recommendation" combined should be 2 to 4 sentences of \
plain prose, no markdown."""

NARRATIVE_SCHEMA = {
    "type": "object",
    "properties": {
        "key_driver": {
            "type": "string",
            "enum": ["billing_intensity", "volume_trend", "both"],
        },
        "summary": {"type": "string"},
        "recommendation": {"type": "string"},
        "cited_figures": {"type": "array", "items": {"type": "number"}},
        "human_review_required": {"type": "boolean"},
    },
    "required": [
        "key_driver", "summary", "recommendation",
        "cited_figures", "human_review_required",
    ],
    "additionalProperties": False,
}


def _format_evidence(ev: dict) -> str:
    lines = [
        f"Provider ID: {ev['provider_id']}",
        f"Specialty / peer group: {ev['specialty']}",
        f"Peer group mean billed amount: ${ev['peer_mean']:.2f} "
        f"(SD ${ev['peer_std']:.2f}, {ev['peer_n']} peer claims)",
        f"This provider's mean billed amount (recent window): ${ev['provider_mean']:.2f}",
        f"Billing-intensity deviation vs. peers: {ev['amount_z']:+.2f} SD",
        f"Mean weekly claim volume, baseline window: {ev['baseline_vol']:.1f}",
        f"Mean weekly claim volume, recent window: {ev['recent_vol']:.1f}",
        f"Claim-volume trend deviation vs. own baseline: {ev['volume_z']:+.2f} SD",
        f"Windows: baseline = weeks {ev['baseline_weeks']}, recent = weeks {ev['recent_weeks']}",
        f"Risk classification assigned by the pipeline: {ev['risk']}",
    ]
    if ev.get("doc_review_finding"):
        lines.append(
            f"Document-review finding (from a separate check): {ev['doc_review_finding']}"
        )
    return "\n".join(lines)


def _evidence_numbers(ev: dict) -> list:
    keys = ("peer_mean", "peer_std", "provider_mean", "amount_z",
            "baseline_vol", "recent_vol", "volume_z")
    return [round(float(ev[k]), 2) for k in keys if ev.get(k) is not None]


def _citations_verified(cited_figures, evidence: dict, tol: float = 0.05) -> bool:
    """True only if every number the model claims to have cited actually
    appears in the evidence it was given, within rounding tolerance."""
    if not cited_figures:
        return False
    allowed = _evidence_numbers(evidence)
    for raw in cited_figures:
        try:
            f = float(raw)
        except (TypeError, ValueError):
            return False
        if not any(abs(f - a) <= tol for a in allowed):
            return False
    return True


def draft_structured_finding(evidence: dict, template_fallback: str) -> dict:
    """Returns a dict: narrative (str), source (str), verified (bool|None).

    verified is True (model output, guardrail passed), False (model
    responded but failed the guardrail, so the template was used instead),
    or None (never called the model at all, e.g. no API key).
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return {"narrative": template_fallback,
                "source": "template (no OPENAI_API_KEY set)", "verified": None}

    model = os.environ.get("OPENAI_MODEL", DEFAULT_MODEL)
    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        resp = client.responses.create(
            model=model,
            instructions=NARRATIVE_SYSTEM_PROMPT,
            input=_format_evidence(evidence),
            max_output_tokens=MAX_OUTPUT_TOKENS,
            reasoning={"effort": "none"},
            text={"format": {
                "type": "json_schema",
                "name": "payment_integrity_finding",
                "schema": NARRATIVE_SCHEMA,
                "strict": True,
            }},
        )
        raw = (resp.output_text or "").strip()
        if not raw:
            return {"narrative": template_fallback,
                    "source": "template (empty model response)", "verified": None}

        data = json.loads(raw)

        if not data.get("human_review_required", False):
            return {"narrative": template_fallback,
                    "source": "template (guardrail: human_review_required was false)",
                    "verified": False}
        if not _citations_verified(data.get("cited_figures"), evidence):
            return {"narrative": template_fallback,
                    "source": "template (guardrail: cited figures not found in evidence)",
                    "verified": False}

        narrative = f"{data['summary'].strip()} {data['recommendation'].strip()}"
        return {"narrative": narrative, "source": f"openai:{model}", "verified": True}

    except Exception as exc:  # noqa: BLE001 - demo must never hard-fail
        return {"narrative": template_fallback,
                "source": f"template (LLM call failed: {type(exc).__name__})",
                "verified": None}


# ---------------------------------------------------------------------------
# Step: document-vs-code review (only run when the agent decides it's
# warranted -- see agent.py)
# ---------------------------------------------------------------------------

DOC_REVIEW_SYSTEM_PROMPT = """You are comparing a clinical note excerpt to \
the billed level of service for one claim, for a payment integrity reviewer. \
Respond ONLY with JSON matching the given schema.

Rules, which are strict:
- Base your finding only on the note text and billed description you are \
given. Do not assume facts that are not stated in the note.
- Never conclude fraud. "finding" must be exactly one of the three allowed \
values.
- "quoted_phrase" must be copied verbatim (word for word) from the note. Do \
not paraphrase it.
- "rationale" must end by stating that a human coder or reviewer must \
confirm this before any action affecting payment."""

DOC_REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "finding": {
            "type": "string",
            "enum": [
                "supports_billed_level",
                "does_not_clearly_support_billed_level",
                "insufficient_information",
            ],
        },
        "quoted_phrase": {"type": "string"},
        "rationale": {"type": "string"},
    },
    "required": ["finding", "quoted_phrase", "rationale"],
    "additionalProperties": False,
}

DOC_REVIEW_FALLBACK = (
    "Automated document-vs-code comparison did not run for this claim. "
    "Recommend a human coder manually compare the clinical note to the "
    "billed level of service before this claim is finalized."
)


def _quote_verified(quoted_phrase, note_text: str) -> bool:
    if not quoted_phrase or not isinstance(quoted_phrase, str):
        return False
    return quoted_phrase.strip().lower() in note_text.lower()


def draft_document_review(note_text: str, billed_desc: str) -> dict:
    """Returns a dict: finding (str|None), rationale (str), quoted_phrase
    (str|None), source (str), verified (bool|None).

    Unlike the narrative step, the fallback here deliberately renders NO
    verdict -- it explicitly defers to a human rather than fabricating a
    document-review judgment call without the model. That asymmetry is
    intentional: falling back to arithmetic (the narrative step) is safe,
    falling back to a guessed compliance judgment is not.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return {"finding": None, "quoted_phrase": None,
                "rationale": DOC_REVIEW_FALLBACK,
                "source": "template (no OPENAI_API_KEY set)", "verified": None}

    model = os.environ.get("OPENAI_MODEL", DEFAULT_MODEL)
    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        user_input = f"Clinical note:\n{note_text}\n\n{billed_desc}"
        resp = client.responses.create(
            model=model,
            instructions=DOC_REVIEW_SYSTEM_PROMPT,
            input=user_input,
            max_output_tokens=MAX_OUTPUT_TOKENS,
            reasoning={"effort": "none"},
            text={"format": {
                "type": "json_schema",
                "name": "document_review_finding",
                "schema": DOC_REVIEW_SCHEMA,
                "strict": True,
            }},
        )
        raw = (resp.output_text or "").strip()
        if not raw:
            return {"finding": None, "quoted_phrase": None,
                    "rationale": DOC_REVIEW_FALLBACK,
                    "source": "template (empty model response)", "verified": None}

        data = json.loads(raw)

        if not _quote_verified(data.get("quoted_phrase"), note_text):
            return {"finding": None, "quoted_phrase": None,
                    "rationale": DOC_REVIEW_FALLBACK,
                    "source": "template (guardrail: quoted phrase not found in note)",
                    "verified": False}

        return {"finding": data["finding"], "quoted_phrase": data["quoted_phrase"],
                "rationale": data["rationale"], "source": f"openai:{model}",
                "verified": True}

    except Exception as exc:  # noqa: BLE001 - demo must never hard-fail
        return {"finding": None, "quoted_phrase": None,
                "rationale": DOC_REVIEW_FALLBACK,
                "source": f"template (LLM call failed: {type(exc).__name__})",
                "verified": None}
