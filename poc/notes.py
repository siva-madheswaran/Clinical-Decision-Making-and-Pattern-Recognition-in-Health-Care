"""
Synthetic clinical note generator for the payment-integrity POC.

These notes are synthetic demo input, generated the same way the anomalous
billing behavior in data_gen.py is generated: planted providers get a note
that reads thinner than the level of service they billed, everyone else
mostly gets a note that matches. This gives the document-review agent step
(see llm.py / agent.py) something real to check the billed code against,
instead of a canned "looks fine" response every time.
"""

import numpy as np

# (procedure billed, coded level of service) per specialty
BILLED_DESCRIPTIONS = {
    "Cardiology": ("echocardiogram, complete, with interpretation",
                   "Level 4 (moderate complexity) office visit"),
    "Orthopedics": ("joint injection with imaging guidance",
                     "Level 4 (moderate complexity) office visit"),
    "Primary Care": ("comprehensive preventive visit",
                      "Level 3 (low-to-moderate complexity) office visit"),
    "Dermatology": ("full-body skin exam with lesion removal",
                      "Level 4 (moderate complexity) office visit"),
    "Physical Therapy": ("therapeutic exercise, extended duration (60+ min)",
                           "Level 4 (extended) therapy session"),
}

# (well-documented note, thin note) per specialty
_NOTE_TEMPLATES = {
    "Cardiology": (
        "Patient presented with palpitations and exertional dyspnea. Comprehensive "
        "cardiac history reviewed, complete echocardiogram performed and personally "
        "interpreted, findings discussed at length with patient, and a detailed "
        "follow-up plan documented.",
        "Patient here for routine follow-up. Vitals stable, no new complaints. "
        "Brief review of symptoms. Continue current plan.",
    ),
    "Orthopedics": (
        "Patient reports persistent joint pain limiting activity. Exam findings, "
        "imaging review, and injection technique documented in detail, including "
        "imaging guidance used and post-procedure instructions given.",
        "Patient in for a repeat injection. Same site as last visit. Procedure "
        "performed without complication.",
    ),
    "Primary Care": (
        "Comprehensive annual visit. Full systems review completed, preventive "
        "screening history updated, risk factors discussed at length, and "
        "individualized care plan documented.",
        "Quick check-in. No new issues reported. Renewed prior medications.",
    ),
    "Dermatology": (
        "Full-body skin exam performed. Multiple lesions identified, characteristics "
        "documented, two lesions excised with technique and margins noted, and "
        "pathology follow-up plan discussed with patient.",
        "Patient noted one spot of concern. Brief visual check. Reassured, no "
        "action needed today.",
    ),
    "Physical Therapy": (
        "Extended session including full functional assessment, progression of "
        "therapeutic exercise plan, manual therapy performed, and detailed home "
        "exercise program reviewed with patient.",
        "Standard session. Patient completed usual exercise routine without "
        "issue.",
    ),
}


def billed_description(specialty: str) -> str:
    procedure, level = BILLED_DESCRIPTIONS.get(
        specialty, ("procedure not specified", "level not specified")
    )
    return f"Billed procedure: {procedure}. Coded as: {level}."


def note_for_provider(df, provider_id: str, specialty: str) -> tuple:
    """Return (note_text, well_documented: bool) for one provider.

    Providers in df.attrs['planted_anomalies'] (the same set data_gen.py used
    to inject the billing drift) get a thin note, so the document-review step
    has a real discrepancy to catch on the providers the pipeline already
    flagged. A small amount of noise is added among normal providers so a
    thin note isn't a perfect proxy for the risk score.
    """
    anomalous_ids = set(df.attrs.get("planted_anomalies", []))
    good, thin = _NOTE_TEMPLATES.get(specialty, _NOTE_TEMPLATES["Primary Care"])

    if provider_id in anomalous_ids:
        return thin, False

    # Deterministic per-provider noise so results are reproducible across runs.
    seed = abs(hash(("note_noise", provider_id))) % (2**32)
    rng = np.random.default_rng(seed)
    well_documented = bool(rng.random() > 0.1)
    return (good if well_documented else thin), well_documented
