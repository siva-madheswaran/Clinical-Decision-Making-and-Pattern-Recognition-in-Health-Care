"""
Cotiviti Intern Assessment -- Hackathon POC
Agentic Payment-Integrity Copilot (demo)

Run:  streamlit run app.py

What this demonstrates (mapped to the "Clinical Decision Making and Pattern
Recognition in Health Care" topic):
  - Clustering              -> peer grouping of providers by specialty
  - Classification           -> Low / Medium / High risk labels per provider
  - Prediction/Inference     -> z-score based deviation scoring
  - Time-series anomaly      -> recent vs. baseline weekly claim-volume z-score
  - Agentic decision-making  -> agent decides whether a document review is
                                 warranted from its own risk classification
  - Chain reasoning + GenAI  -> agent.run_agent() step-by-step trace, with an
                                 LLM (OpenAI) drafting the document review and
                                 narrative, each verified against its evidence
                                 before being shown
  - Evaluation                -> eval.py scores the pipeline's High/Medium
                                 output against known-planted anomalies
                                 (precision/recall/F1), with the overfitting
                                 caveat stated explicitly in the UI
"""

import os

# Load OPENAI_API_KEY from a local .env file if present (see .env.example).
# python-dotenv is optional -- if it isn't installed, this is a no-op and the
# key can still be set as a real environment variable instead.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from agent import run_agent, score_all_providers
from data_gen import generate_claims
from eval import evaluate_detection

st.set_page_config(page_title="Cotiviti POC - Payment Integrity Copilot", layout="wide")


@st.cache_data
def load_data():
    return generate_claims()


df = load_data()
scores = score_all_providers(df)

st.title("Agentic Payment-Integrity Copilot (POC)")
st.caption(
    "Synthetic claims data | Peer clustering + time-series anomaly detection, "
    "an agent that decides whether to run a document-vs-code review, and a "
    "guardrail-verified LLM narrative for every flagged provider — with a "
    "human reviewer making the final call."
)

# ---- KPI row -----------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total claims", f"{len(df):,}")
c2.metric("Providers monitored", df["provider_id"].nunique())
c3.metric("High risk", int((scores["risk"] == "High").sum()))
c4.metric("Medium risk", int((scores["risk"] == "Medium").sum()))

# ---- Detection evaluation -------------------------------------------------
with st.expander("Detection evaluation (against planted ground truth)", expanded=False):
    ev = evaluate_detection(df, scores)
    e1, e2, e3 = st.columns(3)
    e1.metric("Precision", f"{ev['precision']:.0%}" if ev["precision"] is not None else "n/a")
    e2.metric("Recall", f"{ev['recall']:.0%}" if ev["recall"] is not None else "n/a")
    e3.metric("F1", f"{ev['f1']:.2f}" if ev["f1"] is not None else "n/a")
    st.write(
        f"Caught {len(ev['true_positives'])}/{len(ev['planted'])} planted anomalous "
        f"providers ({', '.join(ev['true_positives']) or 'none'}) with "
        f"{len(ev['false_positives'])} false positive(s) "
        f"({', '.join(ev['false_positives']) or 'none'}) at the High/Medium "
        f"threshold, out of {ev['n_providers']} providers monitored."
    )
    st.warning(
        "Caveat: the risk thresholds in `classify_risk()` were hand-tuned "
        "against this same synthetic dataset while building the demo, so "
        "this is a sanity check that the pipeline behaves as intended, not "
        "an unbiased accuracy estimate — the thresholds and the test data "
        "are not independent. A real evaluation would hold out data the "
        "thresholds were never tuned against, and would use ground truth "
        "from confirmed audit outcomes rather than known-injected anomalies."
    )

st.divider()

# ---- Peer clustering view ------------------------------------------------
left, right = st.columns([1.1, 1])

with left:
    st.subheader("Peer clusters: billed amount by specialty")
    fig = px.strip(
        df, x="specialty", y="billed_amount", color="specialty",
        stripmode="overlay", hover_data=["provider_id"],
        labels={"specialty": "Specialty", "billed_amount": "Billed amount (USD)"},
    )
    fig.update_traces(marker=dict(size=4, opacity=0.4))
    fig.update_layout(showlegend=False, height=380, margin=dict(t=10))
    st.plotly_chart(fig, width="stretch")

with right:
    st.subheader("Provider risk summary")
    # Rendered as a plain dataframe on purpose: pandas Styler needs jinja2 and
    # renamed .applymap -> .map in 2.1 (removed in 3.0), so styling here breaks
    # across environments. A text marker carries the same signal with no deps.
    MARKER = {"High": "\u25b2 High", "Medium": "\u25cf Medium", "Low": "\u2013 Low"}
    display = scores.copy()
    display["risk"] = display["risk"].map(MARKER)
    display = display.rename(columns={
        "provider_id": "Provider",
        "specialty": "Specialty",
        "amount_z": "Billing z",
        "volume_z": "Volume z",
        "risk": "Risk",
    })
    flagged_only = st.checkbox(
        "Show flagged providers only (High / Medium)", value=True
    )
    shown = display[~display["Risk"].str.contains("Low")] if flagged_only else display
    st.dataframe(shown, width="stretch", height=340, hide_index=True)
    st.caption(
        f"Showing {len(shown)} of {len(display)} providers, sorted by risk then "
        f"billing deviation."
    )

st.divider()

# ---- Provider drill-down / agent trace ----------------------------------
st.subheader("Agent drill-down")
high_risk = scores.index[scores["risk"] == "High"].tolist()
default_idx = high_risk[0] if high_risk else 0
provider_id = st.selectbox(
    "Select a provider to run the reasoning agent",
    scores["provider_id"], index=int(default_idx),
)

use_llm = st.toggle(
    "Use an LLM for document review + narrative (requires OPENAI_API_KEY)",
    value=bool(os.environ.get("OPENAI_API_KEY")),
    help="On: an LLM compares the clinical note to the billed code (when the "
         "agent decides that's warranted) and drafts the reviewer narrative. "
         "Off: deterministic templates. Every LLM response is checked against "
         "the evidence it was given before being shown; a response that fails "
         "the check is discarded in favor of a safe fallback. The risk score "
         "itself is always computed in code, never by the model.",
)

result = run_agent(df, provider_id, use_llm=use_llm)

badge_color = {"High": "red", "Medium": "orange", "Low": "green"}[result["risk"]]
st.markdown(
    f"### {provider_id} &nbsp; ({result['specialty']}) &nbsp; "
    f":{badge_color}[**{result['risk']} RISK**]"
)

tcol, ncol = st.columns([1.2, 1])

with tcol:
    st.markdown("**Weekly claim volume (baseline vs. recent window)**")
    vol = result["weekly_volume"]
    recent_start = result["recent_start"]
    colors = ["#4C78A8" if w < recent_start else "#E45756" for w in vol.index]
    fig2 = go.Figure()
    fig2.add_bar(x=list(vol.index), y=list(vol.values), marker_color=colors)
    fig2.add_vline(x=recent_start - 0.5, line_dash="dash", line_color="gray")
    fig2.update_layout(
        height=320, margin=dict(t=10), xaxis_title="Week", yaxis_title="Claims",
        annotations=[dict(x=recent_start - 0.5, y=1.05, xref="x", yref="paper",
                           text="baseline | recent", showarrow=False)],
    )
    st.plotly_chart(fig2, width="stretch")
    st.caption(
        f"Blue = baseline weeks (0-{recent_start - 1}), red = recent window "
        f"({recent_start}-{vol.index.max()}) used for the anomaly check."
    )

def _source_badge(source: str, verified) -> str:
    if verified is True:
        return f"✅ Verified LLM output — {source}"
    if verified is False:
        return f"⚠️ Model output failed the guardrail, used fallback — {source}"
    return f"Template (LLM not used) — {source}"


LLM_STEP_TITLES = {"Document-vs-code review", "Draft reviewer-facing explanation"}

with ncol:
    st.markdown("**Chain-of-reasoning trace**")
    for step in result["steps"]:
        with st.expander(
            f"Step {step.step}: {step.title}",
            expanded=(step.title in LLM_STEP_TITLES),
        ):
            # Streamlit markdown treats a pair of "$" as LaTeX math delimiters,
            # which swallows dollar amounts like "$109.71 (SD $20.54)".
            st.write(step.detail.replace("$", "\\$"))
            if step.title == "Document-vs-code review" and result["doc_review"]:
                st.caption(_source_badge(
                    result["doc_review"]["source"], result["doc_review"]["verified"]
                ))
            if step.title == "Draft reviewer-facing explanation":
                st.caption(_source_badge(
                    result["narrative_source"], result["narrative_verified"]
                ))

st.info(
    "Design note: steps 1-4 are deterministic code, so the numbers and the "
    "risk classification are reproducible and auditable — the model never "
    "sets them. Step 5 is the agent's one real decision: whether the risk "
    "classification warrants a document-vs-code review. Any LLM output (the "
    "document review or the narrative) is checked against the evidence it was "
    "given — cited numbers must appear in the evidence, quoted note text "
    "must appear in the note — before it is shown; output that fails is "
    "replaced with a safe fallback rather than displayed unverified. A human "
    "reviewer confirms before any action affecting payment."
)