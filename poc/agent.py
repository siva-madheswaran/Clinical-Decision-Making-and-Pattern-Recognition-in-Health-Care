"""
Chain-of-reasoning "agent" for the payment-integrity POC.

Steps 1-4 are deterministic Python (peer benchmarking, deviation scoring,
time-series drift check, risk classification), so the numbers and the risk
classification are reproducible and auditable -- the LLM never touches them.

Step 5 is the one real branch point: the agent decides, from its own upstream
risk classification, whether a document-vs-code review is warranted. High and
Medium risk trigger it; Low risk skips it. That decision is what makes this a
pipeline with a choice in it rather than six fixed steps that always run.

When a document review runs (step 6) and when the reviewer-facing narrative
is drafted (the final step), both are handed to an LLM (see llm.py) if
use_llm=True and OPENAI_API_KEY is set. Every LLM response is verified before
it's shown -- the narrative call must cite only numbers that were actually in
its evidence, and the document-review call must quote text that actually
appears in the note. A response that fails verification is discarded in favor
of a safe fallback, never shown unverified. Either way, a human reviewer makes
the final call, consistent with Cotiviti's human-in-the-loop philosophy.
"""

from dataclasses import dataclass, field
import numpy as np
import pandas as pd

import notes


@dataclass
class ReasoningStep:
    step: int
    title: str
    detail: str
    data: dict = field(default_factory=dict)


def _recent_weeks(df: pd.DataFrame) -> tuple:
    max_week = int(df["week"].max())
    half = (max_week + 1) // 2
    return half, max_week  # (recent_start, max_week)


def peer_benchmark(df: pd.DataFrame, specialty: str, week_start: int,
                    exclude_provider: str = None) -> dict:
    """Peer group (clustering by specialty) billing benchmark, computed over
    the same recent window used to evaluate the provider, so it's an
    apples-to-apples comparison."""
    peers = df[(df["specialty"] == specialty) & (df["week"] >= week_start)]
    if exclude_provider:
        peers = peers[peers["provider_id"] != exclude_provider]
    return {
        "mean": float(peers["billed_amount"].mean()),
        "std": float(peers["billed_amount"].std()),
        "n_claims": int(len(peers)),
    }


def weekly_volume(df: pd.DataFrame, provider_id: str) -> pd.Series:
    sub = df[df["provider_id"] == provider_id]
    return sub.groupby("week").size().reindex(range(sub["week"].max() + 1), fill_value=0)


def volume_trend_zscore(vol: pd.Series, recent_start: int) -> float:
    """Compare the average weekly volume in the recent window against the
    mean/std of the provider's own earlier ('baseline') weeks -- a simple,
    low-noise time-series anomaly check well suited to a short demo series.
    Claim counts are count data, so we floor the baseline SD at sqrt(mean)
    (a Poisson-style floor) to avoid a handful of quiet baseline weeks
    producing an artificially tiny SD and an inflated z-score."""
    baseline = vol.iloc[:recent_start]
    recent = vol.iloc[recent_start:]
    if len(baseline) < 2:
        return 0.0
    std = max(float(baseline.std()), float(np.sqrt(max(baseline.mean(), 1))))
    return float((recent.mean() - baseline.mean()) / std)


def classify_risk(amount_z: float, volume_z: float) -> str:
    # Weighted blend: billing-intensity deviation is a steadier signal than
    # the shorter volume time series, so it carries more weight.
    score = 0.65 * abs(amount_z) + 0.35 * abs(volume_z)
    if score >= 2.0:
        return "High"
    if score >= 1.1:
        return "Medium"
    return "Low"


def run_agent(df: pd.DataFrame, provider_id: str, use_llm: bool = False) -> dict:
    """Execute the multi-step reasoning chain for one provider and return an
    auditable trace plus a final classification."""
    prov_rows = df[df["provider_id"] == provider_id]
    specialty = prov_rows["specialty"].iloc[0]
    recent_start, max_week = _recent_weeks(df)
    steps = []

    # Step 1: gather peer benchmark (clustering by specialty = peer group),
    # over the same recent window being evaluated.
    bench = peer_benchmark(df, specialty, recent_start, exclude_provider=provider_id)
    steps.append(ReasoningStep(
        1, "Gather peer benchmark",
        f"Retrieved billing benchmark for the '{specialty}' peer group over "
        f"weeks {recent_start}-{max_week} ({bench['n_claims']} peer claims): "
        f"mean billed amount ${bench['mean']:.2f} (SD ${bench['std']:.2f}).",
        bench,
    ))

    # Step 2: compare provider's recent billed amount vs peers (classification/inference)
    recent_rows = prov_rows[prov_rows["week"] >= recent_start]
    prov_mean = float(recent_rows["billed_amount"].mean())
    amount_z = (prov_mean - bench["mean"]) / bench["std"] if bench["std"] else 0.0
    steps.append(ReasoningStep(
        2, "Compare billing intensity to peers",
        f"Provider {provider_id}'s average billed amount over weeks "
        f"{recent_start}-{max_week} is ${prov_mean:.2f}, a z-score of "
        f"{amount_z:+.2f} relative to the {specialty} peer group.",
        {"provider_recent_mean": prov_mean, "z_score": amount_z},
    ))

    # Step 3: time-series anomaly check -- recent claim volume vs the
    # provider's own historical baseline.
    vol = weekly_volume(df, provider_id)
    volume_z = volume_trend_zscore(vol, recent_start)
    steps.append(ReasoningStep(
        3, "Check claim-volume trend over time",
        f"Average weekly claim volume in weeks {recent_start}-{max_week} is "
        f"{vol.iloc[recent_start:].mean():.1f}, a z-score of {volume_z:+.2f} "
        f"versus the provider's own weeks 0-{recent_start - 1} baseline "
        f"({'material trend shift' if abs(volume_z) >= 1.5 else 'no material shift'}).",
        {"weekly_volume": vol.to_dict(), "volume_trend_zscore": round(volume_z, 2)},
    ))

    # Step 4: classify risk (prediction)
    risk = classify_risk(amount_z, volume_z)
    steps.append(ReasoningStep(
        4, "Classify risk level",
        f"Combining billing-intensity deviation ({amount_z:+.2f}) and "
        f"claim-volume trend deviation ({volume_z:+.2f}) yields a "
        f"'{risk}' risk classification.",
        {"risk": risk},
    ))

    # Step 5: the agent's one real decision -- does this provider's own risk
    # classification warrant a deeper, document-level check? This is a live
    # branch on the pipeline's own output, not a per-provider hardcoded flag.
    run_doc_review = risk in ("High", "Medium")
    if run_doc_review:
        decision_detail = (
            f"Risk classification is '{risk}', which meets the threshold for "
            f"a deeper check. Proceeding to compare the clinical note against "
            f"the billed level of service."
        )
    else:
        decision_detail = (
            f"Risk classification is '{risk}', which does not meet the "
            f"threshold for a deeper document check. Skipping to conserve "
            f"reviewer capacity."
        )
    steps.append(ReasoningStep(
        0, "Decide whether document-level review is warranted", decision_detail,
        {"run_doc_review": run_doc_review, "risk": risk},
    ))

    # Step 6 (conditional): document-vs-code review. Template fallback here
    # deliberately renders no verdict -- see llm.DOC_REVIEW_FALLBACK -- rather
    # than fabricate a compliance judgment without the model.
    doc_review = None
    if run_doc_review:
        note_text, note_well_documented = notes.note_for_provider(df, provider_id, specialty)
        billed_desc = notes.billed_description(specialty)
        if use_llm:
            from llm import draft_document_review
            doc_review = draft_document_review(note_text, billed_desc)
        else:
            from llm import DOC_REVIEW_FALLBACK
            doc_review = {"finding": None, "quoted_phrase": None,
                           "rationale": DOC_REVIEW_FALLBACK,
                           "source": "template (LLM disabled)", "verified": None}
        doc_review["note_text"] = note_text
        doc_review["billed_desc"] = billed_desc
        doc_review["_note_well_documented"] = note_well_documented  # demo ground truth only

        finding_label = doc_review["finding"] or "no automated finding"
        detail = f"Finding: {finding_label}. {doc_review['rationale']}"
        if doc_review.get("quoted_phrase"):
            detail += f' (quoted: "{doc_review["quoted_phrase"]}")'
        steps.append(ReasoningStep(0, "Document-vs-code review", detail, doc_review))

    # Final step: draft the reviewer-facing narrative. Template by default; a
    # real, guardrail-verified OpenAI call when use_llm=True and
    # OPENAI_API_KEY is set (see llm.py draft_structured_finding).
    if risk == "High":
        narrative = (
            f"Provider {provider_id} ({specialty}) bills {amount_z:+.1f} SD "
            f"above its peer group and shows a claim-volume trend shift of "
            f"{volume_z:+.1f} SD versus its own baseline. Recommend prepay "
            f"review of recent claims against clinical documentation before "
            f"payment; pattern is consistent with possible upcoding or "
            f"overutilization and should be confirmed by a human reviewer."
        )
    elif risk == "Medium":
        narrative = (
            f"Provider {provider_id} ({specialty}) shows a moderate deviation "
            f"from peer billing norms ({amount_z:+.1f} SD) and/or a volume "
            f"trend shift ({volume_z:+.1f} SD). Recommend flagging for "
            f"periodic monitoring rather than an immediate prepay hold."
        )
    else:
        narrative = (
            f"Provider {provider_id} ({specialty}) is within expected billing "
            f"and volume ranges for its peer group. No action recommended."
        )
    narrative_source = "template"
    narrative_verified = None
    if use_llm:
        from llm import draft_structured_finding

        evidence = {
            "provider_id": provider_id,
            "specialty": specialty,
            "peer_mean": bench["mean"],
            "peer_std": bench["std"],
            "peer_n": bench["n_claims"],
            "provider_mean": prov_mean,
            "amount_z": amount_z,
            "baseline_vol": float(vol.iloc[:recent_start].mean()),
            "recent_vol": float(vol.iloc[recent_start:].mean()),
            "volume_z": volume_z,
            "baseline_weeks": f"0-{recent_start - 1}",
            "recent_weeks": f"{recent_start}-{max_week}",
            "risk": risk,
            "doc_review_finding": doc_review["finding"] if doc_review else None,
        }
        result = draft_structured_finding(evidence, narrative)
        narrative = result["narrative"]
        narrative_source = result["source"]
        narrative_verified = result["verified"]

    steps.append(ReasoningStep(0, "Draft reviewer-facing explanation", narrative))

    # Renumber steps contiguously now that the list length is known (it
    # varies depending on the step-5 decision).
    for i, s in enumerate(steps, start=1):
        s.step = i

    return {
        "provider_id": provider_id,
        "specialty": specialty,
        "risk": risk,
        "amount_z": amount_z,
        "volume_z": volume_z,
        "narrative": narrative,
        "narrative_source": narrative_source,
        "narrative_verified": narrative_verified,
        "doc_review": doc_review,
        "steps": steps,
        "weekly_volume": vol,
        "recent_start": recent_start,
    }


def score_all_providers(df: pd.DataFrame) -> pd.DataFrame:
    results = []
    for provider_id in sorted(df["provider_id"].unique()):
        r = run_agent(df, provider_id)
        results.append({
            "provider_id": r["provider_id"],
            "specialty": r["specialty"],
            "amount_z": round(r["amount_z"], 2),
            "volume_z": round(r["volume_z"], 2),
            "risk": r["risk"],
        })
    order = {"High": 0, "Medium": 1, "Low": 2}
    out = pd.DataFrame(results)
    out["_ord"] = out["risk"].map(order)
    out = out.sort_values(by=["_ord", "amount_z"], ascending=[True, False]).drop(columns="_ord")
    return out.reset_index(drop=True)
