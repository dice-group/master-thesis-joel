"""Frozen seed transfer and cohort fairness; no coefficient fitting or selection."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .common import context, load_export_module, read_json, sha256, write_json

MODELS = ("M6-ND", "M5-ND", "J0-ND", "M6")
FOLDS = ("E32", "K200_common_languages")
COORDINATES = ["ladder", "E", "K", "D_total", "language"]
KEYS = ["trajectory_id", "readout_id", "language"]
COMPONENTS = ["D_t", "D_family", "D_script", "D_other"]
PRACTICAL_TIE = 0.001


def _verify_inputs(repo: Path, paths: list[Path]) -> list[dict]:
    """Require each input to agree with its existing portable-transfer seal."""
    ctx = context(repo)
    manifest = read_json(ctx["sidecar"] / "bundle_manifest.json")["files"]
    receipts = []
    for path in sorted(set(paths)):
        relative = path.resolve().relative_to(ctx["repo"]).as_posix()
        entry = manifest.get("repo_overlay/" + relative)
        if entry is None:
            raise ValueError(f"Input absent from portable-transfer manifest: {relative}")
        digest = sha256(path)
        if digest != entry["sha256"]:
            raise ValueError(f"Input hash mismatch: {relative}")
        receipts.append({"path": relative, "sha256": digest})
    return receipts


def join_seed_features(
    fit: pd.DataFrame, seeds: pd.DataFrame, validation: pd.DataFrame,
) -> pd.DataFrame:
    """Attach primary features only after exact exposure and evaluation checks.

    Other-language components can be reused because *every* trained language's
    realized exposure agrees at the same recipe/horizon. Raw report input hashes
    have different semantics between exports; target-ID and unigram-count hashes
    identify the scored token domain independently of the observed model loss.
    """
    trained = seeds.loc[seeds.metric_role.eq("trained")].copy()
    if trained.empty or (trained.D_t <= 0).any():
        raise ValueError("Seed challenge requires positive trained-language exposure")
    if trained.duplicated(["model_seed", *COORDINATES]).any():
        raise ValueError("Duplicate seed observation")
    if fit.duplicated(COORDINATES).any():
        raise ValueError("Primary physical observation keys are not unique")
    reference = fit.rename(columns={
        "trajectory_id": "primary_trajectory_id", "readout_id": "primary_readout_id",
        "model_seed": "primary_model_seed", "D_t": "primary_D_t",
        "adjusted_loss": "primary_adjusted_loss", "raw_nll": "primary_raw_nll",
        "validation_token_count": "primary_validation_token_count",
        "unigram_nll": "primary_unigram_nll",
    })
    rows = trained.merge(reference, on=COORDINATES, how="left", validate="many_to_one", indicator=True)
    if not rows._merge.eq("both").all():
        raise ValueError("Seed observation has no exact primary recipe/horizon match")
    rows = rows.drop(columns="_merge")
    for name, expected in (("D_t", "primary_D_t"),
                           ("validation_token_count", "primary_validation_token_count")):
        if not np.array_equal(rows[name], rows[expected]):
            raise ValueError(f"Seed/primary {name} mismatch")
    np.testing.assert_allclose(rows.unigram_nll, rows.primary_unigram_nll, rtol=0, atol=1e-12)
    np.testing.assert_allclose(rows.raw_nll - rows.adjusted_loss, rows.unigram_nll, rtol=0, atol=1e-12)
    np.testing.assert_allclose(rows[COMPONENTS].sum(axis=1), rows.D_total, rtol=0, atol=1e-6)
    exposure = rows.groupby(["model_seed", "readout_id"]).agg(exposure=("D_t", "sum"), total=("D_total", "first"))
    if not np.array_equal(exposure.exposure, exposure.total):
        raise ValueError("Seed trained-language exposure does not reconstruct total tokens")
    identities = validation[["readout_id", "language", "target_token_ids_sha256", "unigram_counts_sha256", "token_count"]].rename(columns={
        "readout_id": "primary_readout_id", "target_token_ids_sha256": "primary_target_token_ids_sha256",
        "unigram_counts_sha256": "primary_unigram_counts_sha256", "token_count": "canonical_token_count",
    })
    rows = rows.merge(identities, on=["primary_readout_id", "language"], how="left", validate="many_to_one")
    for field in ("target_token_ids_sha256", "unigram_counts_sha256"):
        if rows[field].isna().any() or not rows[field].eq(rows["primary_" + field]).all():
            raise ValueError(f"Seed/primary validation identity mismatch: {field}")
    if not np.array_equal(rows.validation_token_count, rows.canonical_token_count):
        raise ValueError("Canonical scored-token count differs")
    return rows.sort_values(["model_seed", *COORDINATES]).reset_index(drop=True)


def load_seed_rows(repo: Path) -> tuple[pd.DataFrame, dict]:
    """Return all trained added-seed observations with checked physical features.

    Own readout/trajectory IDs remain seed-qualified. ``primary_readout_id`` and
    ``primary_trajectory_id`` allow exact original-fold membership filtering.
    """
    ctx = context(repo)
    paths = [ctx["supp"] / "evidence/fits/fit_rows.parquet",
             ctx["sidecar"] / "seeds/observations.parquet",
             ctx["sidecar"] / "seeds/sources.json",
             ctx["release"] / "tables/validation_language.parquet"]
    bindings = _verify_inputs(repo, paths)
    fit = pd.read_parquet(paths[0])
    seeds = pd.read_parquet(paths[1])
    rows = join_seed_features(fit, seeds, pd.read_parquet(paths[3]))
    if (len(rows), rows.readout_id.nunique(), rows.trajectory_id.nunique(), set(rows.model_seed)) != (7668, 108, 18, {5678, 91011}):
        raise ValueError("Unexpected added-seed population")
    # The source index must bind every retained readout and its exact physical
    # coordinates. The portable-transfer seal also binds the source reports.
    jobs = read_json(paths[2])["jobs"]
    source_rows = pd.DataFrame([{
        "readout_id": j["readout_id"], "model_seed": j["model_seed"],
        "E": j["experts"], "K": j["K"], "D_total": j["D_total"],
    } for j in jobs])
    job_keys = list(source_rows.columns)
    observed = rows[job_keys].drop_duplicates().sort_values("readout_id").reset_index(drop=True)
    expected = source_rows.sort_values("readout_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(observed, expected, check_dtype=False)
    per_seed = rows.groupby("model_seed").apply(
        lambda f: set(map(tuple, f[COORDINATES].to_numpy())), include_groups=False)
    if per_seed.iloc[0] != per_seed.iloc[1]:
        raise ValueError("Added seeds have different physical scoring support")
    receipt = {
        "status": "passed", "source_bindings": bindings, "trained_rows": len(rows),
        "readouts": rows.readout_id.nunique(), "trajectories": rows.trajectory_id.nunique(),
        "zero_shot_rows_excluded": int(seeds.metric_role.ne("trained").sum()),
        "exact_target_exposure_parity": True, "composition_partition_parity": True,
        "target_token_and_unigram_hash_parity": True, "validation_token_count_parity": True,
        "input_hash_note": "Outcome-inclusive/version-dependent report input hashes are not compared across model runs.",
        "interpretation": "Repeated endpoints within 18 added trajectories; two added seeds, not a population uncertainty estimate.",
    }
    return rows, receipt


def balanced_metrics(rows: pd.DataFrame, weighting: str = "trajectory") -> dict:
    """Score conditional on the supplied panel, with explicit hierarchical weights."""
    if rows.empty or rows.duplicated(KEYS).any():
        raise ValueError("Empty or duplicated scoring panel")
    residual = rows.prediction.to_numpy() - rows.adjusted_loss.to_numpy()
    if not np.isfinite(residual).all():
        raise ValueError("Nonfinite prediction or response")
    errors = rows[["trajectory_id", "language"]].assign(mse=residual**2, mae=np.abs(residual), bias=residual)
    if weighting == "trajectory":
        totals = errors.groupby("trajectory_id")[["mse", "mae", "bias"]].mean().mean()
    elif weighting == "language_macro":
        totals = errors.groupby(["language", "trajectory_id"])[["mse", "mae", "bias"]].mean().groupby("language").mean().mean()
    else:
        raise ValueError(f"Unknown weighting: {weighting}")
    return {"rmse": float(np.sqrt(totals.mse)), "mae": float(totals.mae), "bias": float(totals.bias),
            "rows": len(rows), "trajectories": rows.trajectory_id.nunique(), "languages": rows.language.nunique(),
            "readouts": rows.readout_id.nunique()}


def _seed_predictions(seeds: pd.DataFrame, cached: pd.DataFrame, selected: dict, predict) -> tuple[pd.DataFrame, float]:
    records, maximum = [], 0.0
    for fold in FOLDS:
        for model in MODELS:
            original = cached.loc[cached.model.eq(model) & cached.fold.eq(fold) & cached.split.eq("test")].copy()
            replay = predict(model, selected[fold][model], original)
            error = float(np.abs(replay - original.prediction).max())
            maximum = max(maximum, error)
            np.testing.assert_allclose(replay, original.prediction, rtol=0, atol=1e-10)
            allowed = original[["readout_id", "language", "prediction"]].rename(columns={
                "readout_id": "primary_readout_id", "prediction": "cached_prediction"})
            matched = seeds.merge(allowed, on=["primary_readout_id", "language"], how="inner", validate="many_to_one")
            if matched.empty:
                raise ValueError(f"No added-seed test support for {fold}/{model}")
            values = predict(model, selected[fold][model], matched)
            np.testing.assert_allclose(values, matched.cached_prediction, rtol=0, atol=1e-10)
            matched["prediction"], matched["model"], matched["fold"] = values, model, fold
            reference = matched.loc[matched.model_seed.eq(5678)].copy()
            reference["model_seed"] = 1234
            reference["readout_id"] = reference.primary_readout_id
            reference["trajectory_id"] = reference.primary_trajectory_id
            reference["adjusted_loss"] = reference.primary_adjusted_loss
            records.extend([matched, reference])
    return pd.concat(records, ignore_index=True), maximum


def _paired_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    pairs = [("M6-ND", "M5-ND"), ("M6-ND", "J0-ND"), ("M5-ND", "J0-ND"), ("M6-ND", "M6")]
    keys = ["model_seed", "fold", "weighting"]
    if "nominal_tokens" in metrics:
        keys.append("nominal_tokens")
    records = []
    for candidate, reference in pairs:
        a = metrics.loc[metrics.model.eq(candidate)].set_index(keys)
        b = metrics.loc[metrics.model.eq(reference)].set_index(keys)
        if set(a.index) != set(b.index):
            raise ValueError("Paired score supports differ")
        difference = a[["rmse", "mae", "bias"]] - b[["rmse", "mae", "bias"]]
        difference.columns = ["delta_" + c for c in difference.columns]
        difference = difference.reset_index().assign(candidate=candidate, reference=reference)
        difference["practical_status"] = np.where(
            difference.delta_rmse.abs() <= PRACTICAL_TIE, "within_0.001_nats",
            np.where(difference.delta_rmse < 0, "candidate_better", "reference_better"))
        records.append(difference)
    return pd.concat(records, ignore_index=True)


def cohort_metrics(rows: pd.DataFrame, common12: set[str]) -> pd.DataFrame:
    """Cohort RMSEs and additive contributions under unchanged full-fold weights."""
    records = []
    for model, group in rows.groupby("model"):
        if group.duplicated(KEYS).any():
            raise ValueError("Duplicate baseline prediction")
        weights = 1.0 / (group.trajectory_id.nunique() * group.groupby("trajectory_id").trajectory_id.transform("size"))
        group = group.assign(_weight=weights, _residual=group.prediction - group.adjusted_loss)
        for cohort, mask in (("common12", group.language.isin(common12)),
                             ("added38", ~group.language.isin(common12)),
                             ("all50", pd.Series(True, index=group.index))):
            part = group.loc[mask]
            mass = float(part._weight.sum())
            if mass <= 0:
                raise ValueError("Empty baseline cohort")
            contribution = float(np.sum(part._weight * part._residual**2))
            records.append({"model": model, "cohort": cohort, "weight_mass": mass,
                            "mse_contribution": contribution, "rmse": float(np.sqrt(contribution / mass)),
                            "mae": float(np.sum(part._weight * part._residual.abs()) / mass),
                            "bias": float(np.sum(part._weight * part._residual) / mass),
                            "rows": len(part), "languages": part.language.nunique(),
                            "trajectories": part.trajectory_id.nunique()})
    return pd.DataFrame(records)


def language_support(fit: pd.DataFrame, fold: dict, common12: set[str], scoring: set[str]) -> pd.DataFrame:
    """Expose the exact local amplitude/breadth confounding, not a fitted Jacobian."""
    train = fit.loc[fit.trajectory_id.isin(fold["membership"]["train_trajectory_ids"])]
    records = []
    for language in sorted(scoring):
        group = train.loc[train.language.eq(language)]
        log_k = np.log(group.K.to_numpy())
        matrix = np.column_stack([np.ones(len(group)), np.log(group.N_act), np.log(group.D_t), log_k])
        centered = log_k - log_k.mean()
        records.append({"language": language, "cohort": "common12" if language in common12 else "added38",
                        "training_rows": len(group), "training_trajectories": group.trajectory_id.nunique(),
                        "training_K_values": ";".join(map(str, sorted(group.K.unique()))),
                        "training_K_count": group.K.nunique(),
                        "log_feature_rank_of_4": int(np.linalg.matrix_rank(matrix)),
                        "within_language_log_K_range": float(np.ptp(log_k)),
                        "within_language_centered_log_K_norm": float(np.linalg.norm(centered)),
                        "local_breadth_exponents_confounded_with_amplitudes": bool(group.K.nunique() == 1)})
    return pd.DataFrame(records)


def run(repo: Path, output: Path) -> dict:
    ctx = context(repo)
    destination = Path(output) / "frozen"
    destination.mkdir(parents=True, exist_ok=True)
    fit_root = ctx["supp"] / "evidence/fits"
    literature_path = ctx["supp"] / "paper/tables/literature_v10/predictions.parquet"
    paths = [fit_root / "predictions.parquet", fit_root / "selected.json", fit_root / "folds.json",
             ctx["supp"] / "scripts/regenerate.py", literature_path, ctx["release"] / "tables/languages.parquet"]
    bindings = _verify_inputs(repo, paths)
    seeds, verification = load_seed_rows(repo)
    verification["source_bindings"].extend(bindings)
    cached = pd.read_parquet(paths[0], filters=[("split", "==", "test"), ("fold", "in", list(FOLDS)),
                                               ("model", "in", [*MODELS, "M0"])])
    selected, folds = read_json(paths[1]), read_json(paths[2])
    for fold in FOLDS:
        membership = folds[fold]["membership"]
        if set(membership["train_trajectory_ids"]) & set(membership["test_trajectory_ids"]):
            raise ValueError("Original fold has trajectory leakage")
        if not set(cached.loc[cached.fold.eq(fold), "trajectory_id"]) <= set(membership["test_trajectory_ids"]):
            raise ValueError("Cached test prediction outside frozen fold membership")
    predictor = load_export_module(paths[3], "stage1_saturation_frozen_replay").model_prediction
    predictions, maximum = _seed_predictions(seeds, cached, selected, predictor)
    verification["maximum_primary_prediction_replay_error"] = maximum
    metrics, horizons, repeatability = [], [], []
    for (seed, fold, model), rows in predictions.groupby(["model_seed", "fold", "model"]):
        for weighting in ("trajectory", "language_macro"):
            identity = {"model_seed": int(seed), "fold": fold, "model": model, "weighting": weighting}
            metrics.append({**identity, **balanced_metrics(rows, weighting)})
            for nominal, group in rows.groupby("nominal_tokens"):
                horizons.append({**identity, "nominal_tokens": int(nominal), **balanced_metrics(group, weighting)})
            if model == MODELS[0]:
                repeated = rows.assign(prediction=rows.primary_adjusted_loss)
                repeatability.append({**identity, "model": "observed_seed1234_reference", **balanced_metrics(repeated, weighting)})
    metrics, horizons = pd.DataFrame(metrics), pd.DataFrame(horizons)
    pairs = _paired_metrics(metrics)
    prediction_columns = ["model_seed", "fold", "model", "trajectory_id", "readout_id", "primary_trajectory_id",
                          "primary_readout_id", "language", "nominal_tokens", "E", "K", "D_total", *COMPONENTS,
                          "N_act", "adjusted_loss", "primary_adjusted_loss", "prediction"]
    predictions[prediction_columns].to_csv(destination / "seed_prediction_rows.csv", index=False)
    metrics.to_csv(destination / "seed_metrics.csv", index=False)
    horizons.to_csv(destination / "seed_horizon_metrics.csv", index=False)
    pairs.to_csv(destination / "seed_pairs.csv", index=False)
    _paired_metrics(horizons).to_csv(destination / "seed_horizon_pairs.csv", index=False)
    pd.DataFrame(repeatability).to_csv(destination / "seed_repeatability.csv", index=False)

    fit = pd.read_parquet(fit_root / "fit_rows.parquet")
    metadata = pd.read_parquet(paths[-1], columns=["language", "in_k12", "in_k50"])
    common12 = set(metadata.loc[metadata.in_k12, "language"])
    scoring = set(metadata.loc[metadata.in_k50, "language"])
    baseline = cached.loc[cached.fold.eq("K200_common_languages") & cached.model.isin(["M0", "M5-ND", "M6-ND"])].copy()
    local = pd.read_parquet(literature_path, filters=[("model", "==", "ATLAS-capacity-local"), ("fold", "==", "K200_common_languages")])
    reference = baseline.loc[baseline.model.eq("M0"), [*KEYS, "adjusted_loss", "prediction"]]
    parity = local.merge(reference.drop(columns="prediction"), on=KEYS, how="outer", validate="one_to_one", indicator=True, suffixes=("", "_reference"))
    if not parity._merge.eq("both").all():
        raise ValueError("Local/shared baseline scoring memberships differ")
    np.testing.assert_allclose(parity.adjusted_loss, parity.adjusted_loss_reference, rtol=0, atol=1e-12)
    replay = predictor("M0", selected["K200_common_languages"]["M0"], baseline.loc[baseline.model.eq("M0")])
    np.testing.assert_allclose(replay, reference.prediction, rtol=0, atol=1e-10)
    baseline = pd.concat([baseline, local], ignore_index=True)
    for model, group in baseline.groupby("model"):
        if set(group.language) != scoring or len(group) != 5000:
            raise ValueError(f"Unexpected K200 baseline scoring population: {model}")
    cohort = cohort_metrics(baseline, common12)
    for _, group in cohort.groupby("model"):
        np.testing.assert_allclose(group.loc[group.cohort.ne("all50"), "mse_contribution"].sum(),
                                   group.loc[group.cohort.eq("all50"), "mse_contribution"].iloc[0], rtol=0, atol=1e-12)
    support = language_support(fit, folds["K200_common_languages"], common12, scoring)
    cohort.to_csv(destination / "baseline_cohort_metrics.csv", index=False)
    support.to_csv(destination / "baseline_language_support.csv", index=False)
    report = {
        "status": "complete", "scope": "Frozen retrospective seed challenge and baseline fairness audit; no fitting.",
        "practical_tie_nats": PRACTICAL_TIE,
        "interpretation": "A practical tie is descriptive, not statistical equivalence; no seed-population confidence intervals.",
        "seed_panel_counts": metrics.loc[metrics.model.eq(MODELS[0]) & metrics.weighting.eq("trajectory"),
                                            ["model_seed", "fold", "rows", "trajectories", "readouts", "languages"]].to_dict("records"),
        "trajectory_weighted_pairs": pairs.loc[pairs.weighting.eq("trajectory")].to_dict("records"),
        "baseline_cohort_metrics": cohort.to_dict("records"),
        "baseline_identification": {
            "constant_K_training_languages": int(support.local_breadth_exponents_confounded_with_amplitudes.sum()),
            "total_scoring_languages": len(support),
            "explanation": "At constant K, local A*K**phi and B*K**psi are exactly confounded with language-specific amplitudes. A local floor also absorbs asymptotic offsets; neither a log-feature rank nor convergence certifies the full nonlinear model's identifiability.",
            "shared_M0": "Already present with shared alpha,beta,phi,psi; languages observed at several K anchor shared breadth terms. This audit does not fit another shared ATLAS baseline.",
            "comparison_limit": "Frozen M0 and local ATLAS capacity differ in pooling and fitting contracts; their difference is descriptive, not a matched pooling intervention.",
            "mse_accounting": "common12 and added38 contributions sum to all50 MSE under original full-fold trajectory weights; cohort RMSEs do not add.",
        },
        "limitations": ["Only B-size seed transfer; no largest-size or 32B-tail test.",
                        "E32 and K200 panels overlap and must not be pooled as independent evidence.",
                        "Original holdouts and seed outcomes were inspected during development.",
                        "The empirical seed1234 reference is a repeatability diagnostic, not a scaling-law extrapolator."],
    }
    write_json(destination / "verification.json", verification)
    write_json(destination / "report.json", report)
    return report
