"""
Detection evaluation for the payment-integrity POC.

data_gen.py plants a known set of anomalous providers when it generates the
synthetic claims (df.attrs['planted_anomalies']). This module scores the
pipeline's High/Medium risk output against that ground truth.

Read the caveat in evaluate_detection()'s docstring before treating this
number as an accuracy claim -- it isn't one.
"""

import pandas as pd


def evaluate_detection(df: pd.DataFrame, scores: pd.DataFrame) -> dict:
    """Precision/recall of the risk pipeline against the planted anomalies.

    IMPORTANT CAVEAT: the risk thresholds in agent.classify_risk() were
    hand-tuned against this same synthetic dataset while building the demo.
    This metric is a sanity check that the pipeline behaves as intended on
    the scenario it was built against -- it is NOT an unbiased accuracy
    estimate, because the thresholds and the test data are not independent.
    A real evaluation would hold out data the thresholds were never tuned
    against, and ideally use ground truth from confirmed audit outcomes
    rather than known-injected anomalies.
    """
    planted = set(df.attrs.get("planted_anomalies", []))
    flagged = set(scores.loc[scores["risk"].isin(["High", "Medium"]), "provider_id"])
    all_ids = set(scores["provider_id"])

    tp = sorted(planted & flagged)
    fp = sorted(flagged - planted)
    fn = sorted(planted - flagged)
    tn = sorted(all_ids - planted - flagged)

    precision = len(tp) / len(flagged) if flagged else None
    recall = len(tp) / len(planted) if planted else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision and recall and (precision + recall) > 0
        else None
    )

    return {
        "planted": sorted(planted),
        "flagged": sorted(flagged),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives_n": len(tn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "n_providers": len(all_ids),
    }
