"""Frozen constants for the Stage 1 deep-analysis release."""

SCHEMA_VERSION = "stage1-ad-deep-analysis-v2"
DEFAULT_SEED = 20260730
PRIMARY_METRIC = "trained_equal_language_atlas_tao_unigram_adjusted_loss"
OUTCOME_EQUIVALENCE_TOLERANCE = 1e-12
PARAMETER_SENSITIVITY_STARTS = 4
PARAMETER_SENSITIVITY_MAX_NFEV = 2_000
OFFICIAL_VALIDATION_LANGUAGE_ROWS = 46_200
OFFICIAL_RELEASE_COUNTS = {
    "trajectories": 64,
    "readouts": 400,
    "trained_language_rows": 26_300,
    "routing_rows": 504_504,
    "exact_inventory_languages": 74,
}
TIER_ORDER = (1, 12, 50, 200)
LANGUAGE_COUNT_CONTRASTS = (
    (1, 12),
    (12, 50),
    (50, 200),
    (12, 200),
)
EXPERT_ORDER = (1, 4, 16, 32)
