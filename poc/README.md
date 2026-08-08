# Agentic Payment-Integrity Copilot (POC)

Hackathon proof-of-concept for the Cotiviti intern assessment, topic:
**Clinical Decision Making and Pattern Recognition in Health Care**.

## What it shows

Synthetic healthcare claims (12 weeks, 30 providers, 5 specialties, 3 providers
with a planted anomalous billing pattern) run through:

- **Clustering** – providers grouped into peer benchmarks by specialty
- **Classification / prediction / inference** – z-score deviation from peer
  billing norms, rolled up into a Low / Medium / High risk label
- **Time-series anomaly detection** – recent-vs-baseline z-score on each
  provider's weekly claim volume to catch utilization spikes
- **Agentic decision-making** – the agent branches on its own upstream risk
  classification: High/Medium risk triggers a document-vs-code review,
  Low risk skips it. This is a real choice driven by the pipeline's own
  output, not a hardcoded per-provider flag.
- **Chain reasoning / GenAI** – `agent.run_agent()` executes an explicit
  pipeline (peer benchmark → deviation → time-series check → risk
  classification → review decision → optional document review → narrative)
  and returns every step as an auditable trace, instead of a single opaque
  score. Two of those steps call an LLM.
- **Evaluation** – `eval.py` scores the pipeline's High/Medium output against
  the known-planted anomalies (precision/recall/F1), shown in an expander in
  the UI along with an explicit overfitting caveat (see below) rather than
  presented as an unqualified accuracy number.

## Where the generative AI sits, and why it's safe to trust

Steps 1-4 are deterministic Python. The numbers and the risk classification
are computed in code, so they are reproducible and auditable, and the model
never touches them.

Two steps call an LLM (OpenAI, `gpt-5.6-luna` by default), and both are
**forced into structured JSON output and verified before being shown**:

- **Document review** (runs only when the agent decides risk warrants it):
  the model compares a synthetic clinical note to the billed level of
  service. Its response must quote a phrase copied verbatim from the note.
  If the quote doesn't actually appear in the note, the response is
  discarded and a fallback is shown instead — the fallback explicitly
  defers to a human reviewer rather than fabricating a verdict.
- **Reviewer-facing narrative**: the model turns the numeric evidence into
  2-4 sentences of prose. Its response must cite only numbers that were
  actually in the evidence it was given, and must include a flag confirming
  a human reviewer is still required. If it cites a number that wasn't
  supplied, or drops that flag, the response is discarded in favor of a
  deterministic template.

Every LLM-touched step in the UI shows which of three things happened:
the model's output passed verification, the model's output failed
verification and was replaced, or no key was set and a template was used.
Nothing unverified is ever displayed as if it were checked.

Without `OPENAI_API_KEY` set, both steps use deterministic templates and the
app runs fully offline. The split is the point: let statistics do the
scoring, let the language model do the explaining, verify what it says
before trusting it, and keep the human as the decision-maker.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL Streamlit prints (usually http://localhost:8501).

### Enabling the LLM steps

Copy `.env.example` to `.env` and add your key:

```
OPENAI_API_KEY=sk-your-real-key
```

`.env` is loaded automatically on startup and is git-ignored, so your key is
never committed. Alternatively, set it as a real environment variable:

```bash
export OPENAI_API_KEY=sk-...          # Windows: set OPENAI_API_KEY=sk-...
export OPENAI_MODEL=gpt-5.6-luna      # optional; this is the default
streamlit run app.py
```

**Never commit a real key or paste one into a shared chat/terminal log** —
treat it like a password. If a key is ever exposed, rotate it immediately at
platform.openai.com.

## Files

- `data_gen.py` – synthetic claims generator
- `notes.py` – synthetic clinical note generator (paired with each provider's
  planted billing pattern, so document review has a real discrepancy to find)
- `agent.py` – peer benchmarking, anomaly scoring, the review decision, and
  the reasoning trace
- `llm.py` – OpenAI calls for document review and the narrative, with
  structured output, guardrail verification, and offline fallback
- `eval.py` – precision/recall/F1 of the risk pipeline against the planted
  anomalies, with the overfitting caveat documented in its docstring
- `app.py` – Streamlit dashboard (KPIs, peer cluster chart, risk table,
  provider drill-down with time-series chart, reasoning trace, and
  verification badges)
- `.env.example` – copy to `.env` and add your key (see above)
- `requirements.txt` – dependencies (`openai` and `python-dotenv` are optional)

## Known limitations

- Claims and clinical notes are synthetic and the anomalies are planted, so
  the precision/recall shown in the "Detection evaluation" expander
  demonstrates that the pipeline detects a known, hand-tuned signal; it is
  not evidence of real-world accuracy. See the caveat printed alongside that
  metric, and `eval.py`'s docstring, for why.
- Deviation scoring uses z-scores rather than a trained model, chosen for
  transparency and speed in a hackathon-scope prototype.
- The guardrail checks that the model didn't invent numbers or quotes; it
  does not independently verify that the model's *reasoning* about those
  numbers is correct. That judgment is still the human reviewer's job.
