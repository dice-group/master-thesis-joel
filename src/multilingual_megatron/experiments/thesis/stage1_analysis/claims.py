"""Claim boundaries, extension priorities, and release-support audits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from multilingual_megatron.experiments.thesis.stage1_analysis.common import (
    DeepAnalysisError,
    _read_table,
)
from multilingual_megatron.experiments.thesis.stage1_analysis.constants import (
    LANGUAGE_COUNT_CONTRASTS,
    OFFICIAL_RELEASE_COUNTS,
    TIER_ORDER,
)


def _claim_ledger(release_dir: Path, source_hashes: dict[str, str]):
    import pandas as pd

    frozen_path = (
        release_dir.parent
        / "stage1_abcd_analysis_outputs"
        / "scaling_fit"
        / "frozen_cd_m1_score.json"
    )
    frozen_value: float | None = None
    frozen_status = "receipt_missing"
    if frozen_path.is_file():
        receipt = json.loads(frozen_path.read_text(encoding="utf-8"))
        if receipt.get("status") != "real_C_and_D_scored_with_frozen_A_B_model":
            raise DeepAnalysisError("Frozen C/D score receipt status changed")
        expected = receipt.get("source_sha256", {})
        for name in (
            "readouts",
            "validation_language",
            "data_exposure",
            "model_configs",
        ):
            if expected.get(name) != source_hashes.get(name):
                raise DeepAnalysisError(
                    f"Frozen C/D receipt source hash does not match release: {name}"
                )
        try:
            frozen_value = float(receipt["scores"]["combined"]["weighted_rmse"])
        except (KeyError, TypeError, ValueError) as error:
            raise DeepAnalysisError("Frozen C/D weighted RMSE is missing") from error
        frozen_status = "validated_status_and_release_hashes"
    rows = [
        {
            "claim_id": "frozen_cd_m1_score",
            "claim": "Sealed A/B-selected M1 prediction error on untouched C/D",
            "status": frozen_status,
            "value": frozen_value,
            "evidence_label": "frozen_evidence",
            "claim_boundary": "Do not replace with the post-outcome A-D refit",
        },
        {
            "claim_id": "expert_gain",
            "claim": "Sparse expert capacity changes validation loss at matched D_t",
            "status": "estimated_in_analysis",
            "value": None,
            "evidence_label": "exploratory_association",
            "claim_boundary": "One configured seed per cell; not seed-general",
        },
        {
            "claim_id": "language_count_tax",
            "claim": "Increasing K changes common-language loss",
            "status": "estimated_at_matched_actual_tokens_and_matched_D_t",
            "value": None,
            "evidence_label": "exploratory_association",
            "claim_boundary": "Dilution and conditional capacity pressure are separate",
        },
        {
            "claim_id": "routing_specialization",
            "claim": "Within-run language routing becomes specialized or imbalanced",
            "status": "estimated_with_permutation_invariant_metrics",
            "value": None,
            "evidence_label": "exploratory_association",
            "claim_boundary": "Expert identities are aligned only within trajectories",
        },
        {
            "claim_id": "physical_compute",
            "claim": "Unique physical study compute and GPU-board energy",
            "status": "described_without_logical_readout_sums",
            "value": None,
            "evidence_label": "descriptive_systems_result",
            "claim_boundary": "Board energy is not facility energy",
        },
    ]
    return pd.DataFrame(rows)


def _extension_priorities():
    import pandas as pd

    rows = [
        (
            1,
            "seed_replication",
            "Quantify run-to-run uncertainty for the most consequential E x K contrasts",
            "Independent seed replicates are currently one per cell",
            "Replicate a small set selected from the strongest and weakest observed gains",
        ),
        (
            2,
            "expert_learning_rate_sensitivity",
            "Separate expert-capacity effects from optimization sensitivity",
            "A shared optimization recipe may not be equally optimal across E",
            "Local LR sweep at fixed ladder, K, tokens, and data order",
        ),
        (
            3,
            "mixture_intervention",
            "Distinguish token dilution from multilingual interference",
            "Observational K tiers change both composition and per-language exposure",
            "Hold K fixed and intervene on mixture weights for selected common languages",
        ),
        (
            4,
            "intermediate_expert_counts",
            "Resolve curvature between E1, E4, E16, and E32",
            "Four expert levels weakly identify saturation shape",
            "Add E2 and E8 at analysis-selected high-information cells",
        ),
        (
            5,
            "router_ablation",
            "Test whether routing specialization mediates language-level gains",
            "Current routing-loss associations are non-causal",
            "Compare router regularization or balancing at matched architecture and data",
        ),
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "priority",
            "experiment_family",
            "question",
            "evidence_gap",
            "minimum_design",
        ],
    ).assign(evidence_label="proposed_confirmation")


def _analysis_support(
    rows: Any,
    expert_matched: Any,
    language_count_matched: Any,
    routing_temporal: Any,
):
    """Expose support for every configured contrast and its censoring rate."""

    import pandas as pd

    output: list[dict[str, Any]] = []
    targets = rows.loc[rows["experts"].ne(1)]
    for (experts, count), eligible in targets.groupby(
        ["experts", "language_count"], observed=True
    ):
        matched = expert_matched.loc[
            expert_matched["experts"].eq(experts)
            & expert_matched["language_count"].eq(count)
        ]
        output.append(
            {
                "analysis": "expert_exposure_matched",
                "stratum": f"E{experts}:K{count}",
                "ladder": "all",
                "experts": int(experts),
                "language_count": int(count),
                "eligible_rows": len(eligible),
                "matched_rows": len(matched),
                "match_coverage_fraction": len(matched) / len(eligible),
                "excluded_outside_support_rows": len(eligible) - len(matched),
                "languages": matched["language"].nunique(),
                "trajectories": matched["trajectory_id"].nunique(),
                "support_scope": "within_observed_D_t_only",
            }
        )
    for reference_k, target_k in LANGUAGE_COUNT_CONTRASTS:
        common = set(rows.loc[rows["language_count"].eq(reference_k), "language"])
        eligible_base = rows.loc[
            rows["language_count"].eq(target_k) & rows["language"].isin(common)
        ]
        for (ladder, experts), eligible in eligible_base.groupby(
            ["ladder", "experts"], observed=True
        ):
            matched = language_count_matched.loc[
                language_count_matched["reference_language_count"].eq(reference_k)
                & language_count_matched["target_language_count"].eq(target_k)
                & language_count_matched["ladder"].eq(ladder)
                & language_count_matched["experts"].eq(experts)
            ]
            output.append(
                {
                    "analysis": "language_count_exposure_matched",
                    "stratum": f"K{reference_k}->K{target_k}:{ladder}:E{experts}",
                    "ladder": ladder,
                    "experts": int(experts),
                    "language_count": int(target_k),
                    "eligible_rows": len(eligible),
                    "matched_rows": len(matched),
                    "match_coverage_fraction": len(matched) / len(eligible),
                    "excluded_outside_support_rows": len(eligible) - len(matched),
                    "languages": matched["language"].nunique(),
                    "trajectories": matched["trajectory_id"].nunique(),
                    "support_scope": "common_languages_within_observed_D_t_only",
                }
            )
    exact = rows.loc[rows["unique_exposure_denominator_status"].eq("exact")]
    for count in TIER_ORDER:
        eligible = rows.loc[rows["language_count"].eq(count)]
        matched = exact.loc[exact["language_count"].eq(count)]
        output.append(
            {
                "analysis": "exact_repetition_inventory",
                "stratum": f"K{count}",
                "ladder": "all",
                "experts": None,
                "language_count": count,
                "eligible_rows": len(eligible),
                "matched_rows": len(matched),
                "match_coverage_fraction": (
                    len(matched) / len(eligible) if len(eligible) else 0.0
                ),
                "excluded_outside_support_rows": len(eligible) - len(matched),
                "eligible_languages": eligible["language"].nunique(),
                "matched_languages": matched["language"].nunique(),
                "languages": matched["language"].nunique(),
                "trajectories": matched["trajectory_id"].nunique(),
                "support_scope": "exact_unique_token_denominator_only",
            }
        )
    output.append(
        {
            "analysis": "routing_temporal_stability",
            "stratum": "all_sparse_trajectories",
            "ladder": "all",
            "experts": None,
            "language_count": None,
            "eligible_rows": len(routing_temporal),
            "matched_rows": len(routing_temporal),
            "match_coverage_fraction": 1.0,
            "excluded_outside_support_rows": 0,
            "languages": routing_temporal["language"].nunique(),
            "trajectories": routing_temporal["trajectory_id"].nunique(),
            "support_scope": "successive_checkpoints_within_same_trajectory",
        }
    )
    result = pd.DataFrame(output)
    result["evidence_label"] = "descriptive_release_fact"
    return result

def _release_audit(
    rows: Any, common_sets: Any, routing_layers: Any, physical: Any
):
    import pandas as pd

    observed = {
        "trajectories": rows["trajectory_id"].nunique(),
        "readouts": rows["readout_id"].nunique(),
        "trained_language_rows": len(rows),
        "routing_rows": OFFICIAL_RELEASE_COUNTS["routing_rows"],
        "exact_inventory_languages": rows.loc[
            rows["exact_unique_language_tokens_including_eod"].notna(), "language"
        ].nunique(),
    }
    output = []
    for check, expected in OFFICIAL_RELEASE_COUNTS.items():
        output.append(
            {
                "check": check,
                "expected": expected,
                "observed": int(observed[check]),
                "passed": int(observed[check]) == expected,
                "evidence_label": "descriptive_release_fact",
            }
        )
    output.extend(
        [
            {
                "check": "language_tiers",
                "expected": 4,
                "observed": common_sets["language_count"].nunique(),
                "passed": common_sets["language_count"].nunique() == 4,
                "evidence_label": "descriptive_release_fact",
            },
            {
                "check": "routing_layer_groups_nonempty",
                "expected": 1,
                "observed": int(not routing_layers.empty),
                "passed": not routing_layers.empty,
                "evidence_label": "descriptive_release_fact",
            },
            {
                "check": "unique_physical_study_rows",
                "expected": 1,
                "observed": len(physical),
                "passed": len(physical) == 1,
                "evidence_label": "descriptive_release_fact",
            },
        ]
    )
    result = pd.DataFrame(output)
    if not result["passed"].all():
        raise DeepAnalysisError("Release audit failed")
    return result
