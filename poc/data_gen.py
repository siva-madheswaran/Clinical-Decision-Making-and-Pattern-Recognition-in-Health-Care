"""
Synthetic healthcare claims data generator for the payment-integrity POC.

Creates ~12 weeks of claims across a set of providers/specialties, with a
handful of providers deliberately drifting into anomalous billing behavior
(upcoding / overutilization) in the later weeks so the detection logic in
agent.py has real signal to find.
"""

import numpy as np
import pandas as pd

SPECIALTIES = {
    "Cardiology": (450, 90),
    "Orthopedics": (600, 120),
    "Primary Care": (150, 30),
    "Dermatology": (200, 40),
    "Physical Therapy": (110, 20),
}

N_PROVIDERS_PER_SPECIALTY = 6
N_WEEKS = 12
BASE_WEEKLY_CLAIMS = 18  # avg claims/week for a normal provider
ANOMALOUS_PROVIDER_COUNT = 3  # planted anomalies


def generate_claims(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    providers = []
    pid = 1
    for specialty in SPECIALTIES:
        for _ in range(N_PROVIDERS_PER_SPECIALTY):
            providers.append({"provider_id": f"P{pid:03d}", "specialty": specialty})
            pid += 1
    providers = pd.DataFrame(providers)

    anomalous_ids = set(
        rng.choice(providers["provider_id"], size=ANOMALOUS_PROVIDER_COUNT, replace=False)
    )

    rows = []
    claim_id = 1
    for _, prov in providers.iterrows():
        mean_amt, std_amt = SPECIALTIES[prov["specialty"]]
        is_anomalous = prov["provider_id"] in anomalous_ids

        for week in range(N_WEEKS):
            weekly_claims = max(1, int(rng.normal(BASE_WEEKLY_CLAIMS, 3)))
            amt_mean = mean_amt

            # Drift anomalous providers upward in the back half of the window,
            # simulating gradual upcoding / overutilization creep.
            if is_anomalous and week >= N_WEEKS // 2:
                drift = 1 + 0.12 * (week - N_WEEKS // 2 + 1)
                weekly_claims = int(weekly_claims * (1 + 0.15 * (week - N_WEEKS // 2 + 1)))
                amt_mean = mean_amt * drift

            for _ in range(weekly_claims):
                billed = max(20, rng.normal(amt_mean, std_amt))
                rows.append(
                    {
                        "claim_id": f"C{claim_id:06d}",
                        "provider_id": prov["provider_id"],
                        "specialty": prov["specialty"],
                        "week": week,
                        "billed_amount": round(float(billed), 2),
                    }
                )
                claim_id += 1

    df = pd.DataFrame(rows)
    df.attrs["planted_anomalies"] = sorted(anomalous_ids)
    return df


if __name__ == "__main__":
    df = generate_claims()
    df.to_csv("synthetic_claims.csv", index=False)
    print(f"Generated {len(df)} claims across {df['provider_id'].nunique()} providers.")
    print("Planted anomalous providers (ground truth, for demo validation only):",
          df.attrs["planted_anomalies"])
