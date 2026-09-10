"""Bounded, descriptive benchmark contrasts from immutable Stage 1 evidence.

The endpoint fallback does not infer missing K50 newcomer losses or independent
document outcomes. No model evaluation, training, or remote write is performed.
"""
from __future__ import annotations

from pathlib import Path
import re
import zipfile

import numpy as np
import pandas as pd

from multilingual_megatron.contracts.hashing import canonical_json_sha256
from .common import check_bindings, context, read_json, sha256, write_json
from .frozen import _verify_inputs


TASKS = (
    "belebele_cloze", "okapi_hellaswag", "xstorycloze", "xcopa",
    "uhura_arc_easy", "global_mmlu_cloze",
)
COHORT_TASKS = TASKS[:-1]
CHOICES = dict(zip(TASKS, (4, 4, 2, 2, 4, 4)))
PAIR_KEYS = ["ladder", "seed", "nominal_tokens", "K", "task", "language"]


def _reference(path: Path) -> dict:
    return {"path": str(path.resolve()), "sha256": sha256(path)}


def _verify_benchmark_inputs(paths: dict, *, endpoint: bool) -> dict:
    """Bind every consumed endpoint input to the pre-existing transfer seal."""
    inputs = [paths["release"] / "tables" / f"{name}.parquet"
              for name in ("validation_language", "data_exposure", "readouts")]
    mapping = paths["paper"] / "tables/benchmark_training_membership_map.json"
    mapping_relative = mapping.relative_to(paths["repo"]).as_posix()
    # Paper tables were transferred under reference_tables, not at their live
    # manuscript paths. Bind the consumed map to that sealed original copy.
    sealed_mapping = paths["sidecar"] / "reference_tables" / mapping_relative
    inputs.append(sealed_mapping)
    if endpoint:
        index_path = paths["sidecar"] / "benchmarks/index.json"
        # Verify the index before trusting any path selected by its contents.
        _verify_inputs(paths["repo"], [index_path])
        index = read_json(index_path)
        inputs.extend([index_path, *[paths["sidecar"] / model["metrics"] for model in index["models"]],
                       *[paths["sidecar"] / relative for relative in index["requests"].values()]])
    bindings = _verify_inputs(paths["repo"], inputs)
    sealed_relative = sealed_mapping.relative_to(paths["repo"]).as_posix()
    expected = next(row["sha256"] for row in bindings if row["path"] == sealed_relative)
    if sha256(mapping) != expected:
        raise ValueError(f"Input hash mismatch: {mapping_relative}")
    bindings.append({"path": mapping_relative, "sha256": expected, "seal_reference": sealed_relative})
    return {
        "manifest": _reference(paths["sidecar"] / "bundle_manifest.json"),
        "bindings": bindings,
        "verified_before_read": True,
    }


def _recheck_benchmark_inputs(verification: dict, repo: Path) -> None:
    manifest = verification["manifest"]
    if sha256(Path(manifest["path"])) != manifest["sha256"]:
        raise ValueError("Portable-transfer manifest changed during benchmark analysis")
    check_bindings(verification["bindings"], repo)
    verification["verified_before_output"] = True


def _recovery(repo: Path) -> dict:
    """Check the documented local/original locators and local archive indexes."""
    document = repo / "docs/stage1_jointmoe_benchmark_initial_results.md"
    text = document.read_text()
    file_hash = re.search(r"Manifest file SHA-256:\s*`([a-f0-9]{64})`", text)[1]
    payload_hash = re.search(r"Manifest payload SHA-256:\s*`([a-f0-9]{64})`", text)[1]
    profile_path = repo / "configs/benchmarks/stage1_abcd_jointmoe_all_readouts_a40_v2.json"
    profile = read_json(profile_path)
    relative = Path("outputs/stage1_benchmark_jointmoe") / profile["campaign_id"]
    candidates = [(profile_path.parent / profile["output_root"]).resolve()]
    note = repo / "external/research/research-vault/000 Inbox/Agent Sessions/2026-08-31-stage1-all-readout-benchmark-results.md"
    if note.is_file():
        match = re.search(r"- Repo: `([^`]+)`", note.read_text())
        if match:
            candidates.append(Path(match[1]) / relative)
    checks = []
    available = None
    for candidate in dict.fromkeys(candidates):
        manifest = candidate / "scientific_analysis_v1/manifest.json"
        row = {"path": str(manifest), "exists": manifest.is_file()}
        if manifest.is_file():
            payload = read_json(manifest)
            actual_payload = canonical_json_sha256({k: v for k, v in payload.items() if k != "manifest_sha256"})
            row.update(file_sha256=sha256(manifest), payload_sha256=actual_payload)
            if row["file_sha256"] != file_hash or actual_payload != payload_hash:
                raise ValueError(f"Documented benchmark seal mismatch: {manifest}")
            available = str(candidate)
        checks.append(row)
    archives = []
    for path in sorted(repo.glob("*stage1*.zip")):
        with zipfile.ZipFile(path) as archive:
            matches = [name for name in archive.namelist() if
                       profile["campaign_id"] in name and
                       (name.endswith("/manifest.json") or "analysis_tables/" in name)]
        archives.append({"path": str(path), "matching_members": matches})
    return {
        "status": "documented_bundle_accessible" if available else "endpoint_fallback",
        "document": _reference(document), "profile": _reference(profile_path),
        "expected_file_sha256": file_hash, "expected_payload_sha256": payload_hash,
        "checked_locators": checks, "checked_archive_indexes": archives,
        "available_campaign_root": available,
        "remote_config_present": (Path.home() / ".ssh/config").is_file(),
        "search_scope": "Documented current and original filesystem locators; workspace *stage1*.zip central directories.",
        "dependency": None if available else (
            "The documented 508-readout campaign is not at these accessible locators. "
            "Restore its scientific_analysis_v1 and sealed analysis_tables, plus frozen requests. "
            "No remote transport is specified by the campaign profile; no remote request, benchmark, or training was run."
        ),
    }


def _checked_blob(sidecar: Path, relative: str, sources: list) -> dict:
    path = sidecar / relative
    if sha256(path) != path.stem:
        raise ValueError(f"Content-addressed benchmark input changed: {path}")
    sources.append(_reference(path))
    return read_json(path)


def _request_contract(requests: pd.DataFrame) -> pd.DataFrame:
    keys = ["request_kind", "task", "language"]
    if requests.duplicated(["request_kind", "request_id"]).any():
        raise ValueError("Duplicate frozen request IDs")
    records = []
    for key, rows in requests.groupby(keys, sort=True):
        # Global MMLU restarts document IDs in each leaf subject task.
        choices = rows.groupby(["leaf_task", "doc_id"]).choice_index.nunique()
        if not (choices == CHOICES[key[1]]).all():
            raise ValueError(f"Frozen choice multiplicity changed: {key}")
        records.append(dict(zip(keys, key)) | {
            "request_digest": canonical_json_sha256(sorted(rows.request_id.tolist())),
            "request_documents": int(len(choices)),
        })
    return pd.DataFrame(records)


def _endpoint_inputs(paths: dict, sources: list) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    sidecar = paths["sidecar"]
    index_path = sidecar / "benchmarks/index.json"
    index = read_json(index_path)
    sources.append(_reference(index_path))
    rows = []
    for model in index["models"]:
        expected = f"d_jointmoe_x1_e{model['E']}_k{model['K']:03d}_32b"
        if model["model_id"] != expected:
            raise ValueError("Endpoint model identity changed")
        metrics = _checked_blob(sidecar, model["metrics"], sources)
        for task in metrics["benchmarks"]:
            for language in task["per_language"]:
                rows.append({
                    "model_id": model["model_id"], "ladder": "D", "seed": 1234,
                    "nominal_tokens": 32_000_000_000, "E": model["E"], "K": model["K"],
                    "request_kind": model["request_kind"], "task": task["benchmark"],
                    "language": language["language"], "documents": language["documents"],
                    "acc_norm": language["acc_norm"], "acc": language["acc"],
                })
    requests = []
    request_fields = set()
    for kind, relative in index["requests"].items():
        payload = _checked_blob(sidecar, relative, sources)
        for row in payload["requests"]:
            request_fields.update(row)
            requests.append({"request_kind": kind, "task": row["benchmark"], "leaf_task": row["task"],
                             **{key: row[key] for key in ("language", "request_id", "doc_id", "choice_index")}})
        del payload
    frame = pd.DataFrame(rows)
    if len(index["models"]) != 16 or frame.duplicated(PAIR_KEYS + ["E"]).any():
        raise ValueError("Endpoint benchmark panel changed")
    return frame, _request_contract(pd.DataFrame(requests)), {
        "mode": "D_32B_single_seed_endpoints", "models": 16,
        "request_record_fields": sorted(request_fields),
        "document_outcomes_available": False,
        "longitudinal_and_seed_task_tests": "unavailable_without_completed_campaign_restore",
    }


def _complete_inputs(campaign: Path, sources: list) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Read the sealed normalized tables when the documented campaign is mounted."""
    scientific = read_json(campaign / "scientific_analysis_v1/manifest.json")
    table_manifest_path = campaign / "analysis_tables/manifest.json"
    reference = scientific["inputs"]["canonical_table_manifest"]
    if sha256(table_manifest_path) != reference["sha256"]:
        raise ValueError("Restored benchmark table manifest seal mismatch")
    manifest = read_json(table_manifest_path)
    payload = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    if canonical_json_sha256(payload) != reference["payload_sha256"]:
        raise ValueError("Restored benchmark table payload seal mismatch")
    sources.append(_reference(table_manifest_path))
    spec = manifest["tables"]["language_metrics"]
    path = campaign / "analysis_tables/language_metrics.csv"
    if sha256(path) != spec["csv"]["sha256"]:
        raise ValueError("Restored benchmark language table seal mismatch")
    sources.append(_reference(path))
    frame = pd.read_csv(path).rename(columns={"experts": "E", "languages": "K", "benchmark": "task"})
    if len(frame) != 73_728 or frame.model_id.nunique() != 508:
        raise ValueError("Restored benchmark panel must contain 508 models and 73728 language rows")
    requests = []
    for kind, ref in scientific["inputs"]["request_manifests"].items():
        original = Path(ref["path"])
        relocated = campaign / "requests" / kind / original.name
        path = relocated if relocated.is_file() else original
        if sha256(path) != ref["sha256"]:
            raise ValueError("Restored frozen requests seal mismatch")
        sources.append(_reference(path))
        for row in read_json(path)["requests"]:
            requests.append({"request_kind": kind, "task": row["benchmark"], "leaf_task": row["task"],
                             **{key: row[key] for key in ("language", "request_id", "doc_id", "choice_index")}})
    frame["request_kind"] = np.where(frame.K == 1, "english", "multilingual")
    return frame, _request_contract(pd.DataFrame(requests)), {
        "mode": "completed_508_readout_campaign", "models": 508,
        "document_outcomes_available": False,
        "longitudinal_and_seed_task_tests": "descriptive_task_contrasts_available",
    }


def _corpus_id(task: str, language: str, short_codes: dict) -> str | None:
    if task == "belebele_cloze":
        if language == "zho_Hant":
            return None
        return "cmn_Hani" if language == "zho_Hans" else language
    return short_codes.get(language)


def _attach_losses(frame: pd.DataFrame, validation: pd.DataFrame, exposure: pd.DataFrame,
                   readouts: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    frame = frame.copy()
    frame["corpus_language"] = [_corpus_id(t, l, mapping) for t, l in zip(frame.task, frame.language)]
    memberships = {int(k): set(rows.language) for k, rows in validation.loc[
        validation.metric_role == "trained"].groupby("language_count")}
    frame["training_membership"] = [
        "unmapped" if language is None else "trained" if language in memberships[k]
        else "out_of_mixture" if language in memberships[200] else "outside_study"
        for k, language in zip(frame.K, frame.corpus_language)]
    model_keys = ["ladder", "E", "K", "nominal_tokens"]
    models = readouts.rename(columns={"experts": "E", "language_count": "K"})[
        model_keys + ["readout_id", "trajectory_id", "actual_tokens"]]
    # The canonical NLL release contains only seed 1234. Never borrow its NLL
    # for an added benchmark seed; such outcomes remain explicitly missing.
    models["seed"] = 1234
    if "actual_tokens" in frame:
        frame = frame.rename(columns={"actual_tokens": "benchmark_actual_tokens"})
    frame = frame.drop(columns=[c for c in ["readout_id", "trajectory_id"] if c in frame])
    frame = frame.merge(models, on=model_keys + ["seed"], how="left", validate="many_to_one")
    if "benchmark_actual_tokens" in frame:
        known = frame.actual_tokens.notna() & frame.benchmark_actual_tokens.notna()
        if not (frame.loc[known, "actual_tokens"] == frame.loc[known, "benchmark_actual_tokens"]).all():
            raise ValueError("Benchmark and validation actual-token identities differ")
        frame["actual_tokens"] = frame.actual_tokens.fillna(frame.benchmark_actual_tokens)
    columns = ["readout_id", "language", "metric_role", "atlas_tao_unigram_adjusted_loss",
               "input_sha256", "validation_input_identity_sha256", "target_token_ids_sha256",
               "unigram_counts_sha256", "token_count"]
    losses = validation[columns].merge(exposure[["readout_id", "language", "realized_self_exposure_tokens"]],
                                     on=["readout_id", "language"], validate="one_to_one")
    losses = losses.rename(columns={"language": "corpus_language", "atlas_tao_unigram_adjusted_loss": "nll",
                                    "metric_role": "nll_role", "realized_self_exposure_tokens": "D_t"})
    frame = frame.merge(losses, on=["readout_id", "corpus_language"], how="left", validate="many_to_one")
    frame["nll_status"] = np.where(frame.nll.notna(), "observed", "not_evaluated_in_primary_validation")
    return frame


def _pairs(frame: pd.DataFrame, axis: str, low: int, high: int) -> pd.DataFrame:
    keys = [key for key in PAIR_KEYS + (["E"] if axis == "K" else []) if key != axis]
    pair = frame.loc[frame[axis] == low].merge(frame.loc[frame[axis] == high], on=keys,
                                              suffixes=("_low", "_high"), validate="one_to_one")
    if not (pair.request_digest_low == pair.request_digest_high).all():
        raise ValueError("Contrasts require identical frozen task-language requests")
    if not (pair.documents_low == pair.documents_high).all():
        raise ValueError("Paired document count changed")
    pair["delta_acc_norm_pp"] = 100 * (pair.acc_norm_high - pair.acc_norm_low)
    # input_sha256 seals the outcome-inclusive record, not just its inputs.
    same_input = ((pair.validation_input_identity_sha256_low == pair.validation_input_identity_sha256_high)
                  & (pair.target_token_ids_sha256_low == pair.target_token_ids_sha256_high)
                  & (pair.unigram_counts_sha256_low == pair.unigram_counts_sha256_high)
                  & (pair.token_count_low == pair.token_count_high))
    supported = pair.nll_low.notna() & pair.nll_high.notna()
    pair["same_actual_tokens"] = pair.actual_tokens_low == pair.actual_tokens_high
    pair["same_realized_target_exposure"] = pair.D_t_low == pair.D_t_high
    valid = supported & same_input & pair.same_actual_tokens
    if axis == "E":
        valid &= pair.same_realized_target_exposure & (pair.nll_role_low == pair.nll_role_high)
    pair["nll_pair_valid"] = valid
    pair["delta_nll"] = (pair.nll_high - pair.nll_low).where(valid)
    pair["nll_gain"] = -pair.delta_nll
    pair["nll_pair_status"] = np.select(
        [~supported, ~same_input, ~pair.same_actual_tokens,
         (axis == "E") & ~pair.same_realized_target_exposure,
         (axis == "E") & (pair.nll_role_low != pair.nll_role_high)],
        ["missing_validation", "evaluation_contract_mismatch", "total_token_mismatch",
         "target_exposure_mismatch", "training_membership_mismatch"],
        default="matched_observed")
    return pair


def _task_summaries(pairs: pd.DataFrame) -> pd.DataFrame:
    records = []
    for key, rows in pairs.groupby(["ladder", "seed", "nominal_tokens", "K", "task", "training_membership_low"], sort=True):
        matched = rows.loc[rows.nll_pair_valid]
        correlation = None
        if len(matched) >= 3 and matched.nll_gain.nunique() > 1 and matched.delta_acc_norm_pp.nunique() > 1:
            correlation = float(matched.nll_gain.corr(matched.delta_acc_norm_pp, method="spearman"))
        records.append(dict(zip(["ladder", "seed", "nominal_tokens", "K", "task", "training_membership"], key)) | {
            "languages": len(rows), "mean_delta_acc_norm_pp": rows.delta_acc_norm_pp.mean(),
            "nll_matched_languages": len(matched), "mean_delta_nll": matched.delta_nll.mean(),
            "mean_delta_acc_norm_pp_nll_panel": matched.delta_acc_norm_pp.mean(),
            "descriptive_language_spearman": correlation,
            "independent_model_pairs": 1,
        })
    return pd.DataFrame(records)


def _cohort_summaries(pairs: pd.DataFrame, memberships: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pairs = pairs.copy()
    pairs["cohort"] = pairs.corpus_language_low.map(
        lambda l: "incumbent" if l in memberships[50] else "newcomer" if l in memberships[200] else "excluded")
    keys = ["ladder", "seed", "nominal_tokens", "E", "task", "cohort"]
    task_rows = pairs.groupby(keys, sort=True).agg(
        languages=("language", "size"), mean_delta_acc_norm_pp=("delta_acc_norm_pp", "mean"),
    ).reset_index()
    composites = []
    eligible = task_rows.loc[task_rows.task.isin(COHORT_TASKS) & task_rows.cohort.isin(["incumbent", "newcomer"])]
    for key, rows in eligible.groupby(["ladder", "seed", "nominal_tokens", "E", "cohort"], sort=True):
        if set(rows.task) != set(COHORT_TASKS):
            raise ValueError("Both expansion cohorts must retain the same five task families")
        composites.append(dict(zip(["ladder", "seed", "nominal_tokens", "E", "cohort"], key)) | {
            "tasks": len(rows), "mean_delta_acc_norm_pp": rows.mean_delta_acc_norm_pp.mean(),
        })
    return pairs, task_rows, pd.DataFrame(composites)


def run(repo: Path, output: Path) -> dict:
    paths = context(repo)
    target = Path(output) / "benchmarks"
    target.mkdir(parents=True, exist_ok=True)
    recovery = _recovery(paths["repo"])
    verification = _verify_benchmark_inputs(paths, endpoint=not recovery["available_campaign_root"])
    sources = []
    if recovery["available_campaign_root"]:
        frame, requests, diagnostics = _complete_inputs(Path(recovery["available_campaign_root"]), sources)
    else:
        frame, requests, diagnostics = _endpoint_inputs(paths, sources)
    if not frame.acc_norm.between(0, 1).all():
        raise ValueError("Recorded acc_norm lies outside [0, 1]")
    frame = frame.merge(requests, on=["request_kind", "task", "language"], how="left", validate="many_to_one")
    if frame.request_digest.isna().any() or not (frame.documents == frame.request_documents).all():
        raise ValueError("Metrics are not bound to the complete frozen request population")
    table_root = paths["release"] / "tables"
    tables = {}
    for name in ("validation_language", "data_exposure", "readouts"):
        path = table_root / f"{name}.parquet"
        sources.append(_reference(path))
        tables[name] = pd.read_parquet(path)
    mapping_path = paths["paper"] / "tables/benchmark_training_membership_map.json"
    sources.append(_reference(mapping_path))
    mapping = read_json(mapping_path)["short_code_to_corpus"]
    frame = _attach_losses(frame, tables["validation_language"], tables["data_exposure"], tables["readouts"], mapping)
    memberships = {int(k): set(rows.language) for k, rows in tables["validation_language"].loc[
        tables["validation_language"].metric_role == "trained"].groupby("language_count")}
    del tables
    expert_pairs = _pairs(frame, "E", 1, 32)
    task_summary = _task_summaries(expert_pairs)
    all_language_tasks = expert_pairs.groupby(["ladder", "seed", "nominal_tokens", "K", "task"]).agg(
        languages=("language", "size"), mean_delta_acc_norm_pp=("delta_acc_norm_pp", "mean")
    ).reset_index()
    composites = all_language_tasks.groupby(["ladder", "seed", "nominal_tokens", "K"]).agg(
        tasks=("task", "nunique"), mean_delta_acc_norm_pp=("mean_delta_acc_norm_pp", "mean")
    ).reset_index()
    if not (composites.tasks == 6).all():
        raise ValueError("An expert composite is missing a task family")
    directions = expert_pairs.loc[expert_pairs.nll_pair_valid].groupby(
        ["ladder", "seed", "nominal_tokens", "K"]
    ).agg(
        task_language_slices=("delta_nll", "size"),
        nll_improves=("delta_nll", lambda x: int((x < 0).sum())),
        accuracy_improves=("delta_acc_norm_pp", lambda x: int((x > 1e-9).sum())),
        accuracy_ties=("delta_acc_norm_pp", lambda x: int((x.abs() <= 1e-9).sum())),
        accuracy_worsens=("delta_acc_norm_pp", lambda x: int((x < -1e-9).sum())),
    ).reset_index()
    cohort_pairs, cohort_tasks, cohort_summary = _cohort_summaries(_pairs(frame, "K", 50, 200), memberships)
    support = cohort_pairs[["task", "language", "corpus_language_low", "cohort"]].drop_duplicates()
    coverage = support.groupby(["task", "cohort"]).size().unstack(fill_value=0)
    counts = support.groupby("cohort").corpus_language_low.nunique().to_dict()
    diagnostics.update({
        "rows": len(frame), "statistical_unit": "training trajectory; task, language, and readout rows are dependent",
        "metric": "recorded length-normalized choice accuracy acc_norm; not chance-adjusted",
        "intervals": "none: per-document gold labels and paired correctness outcomes are unavailable",
        "scores_parquet_loaded": False, "scope": "descriptive existing-data contrasts; no causal or significance claims",
        "benchmark_evaluation_mode": "zero_shot", "membership_status_separate_from_evaluation_mode": True,
        "cohort_unique_languages": {str(k): int(v) for k, v in counts.items()},
        "cohort_population_denominators": {"incumbent": 50, "newcomer": 150},
        "common_cohort_tasks": list(COHORT_TASKS), "global_mmlu": "separate; no K50-to-K200 newcomers evaluated",
        "expert_pair_nll_status": {str(k): int(v) for k, v in expert_pairs.nll_pair_status.value_counts().items()},
        "nll_pair_identity": "outcome-free validation_input_identity_sha256, target tokens, unigram counts, and evaluation token count",
        "expert_e32_minus_e1_multilingual_equal_task_equal_K_pp": float(composites.loc[composites.K.isin([12, 50, 200]), "mean_delta_acc_norm_pp"].mean()),
        "expert_matched_nll_accuracy_directions": directions.to_dict("records"),
        "newcomer_k50_nll_available": int(cohort_pairs.loc[cohort_pairs.cohort == "newcomer", "nll_low"].notna().sum()),
        "contamination_audit": "not_available",
    })
    if diagnostics["newcomer_k50_nll_available"]:
        raise ValueError("Unexpected K50 newcomer NLL; recheck declared support before analysis")
    if counts.get("incumbent") != 43 or counts.get("newcomer") != 58:
        raise ValueError("Expansion benchmark denominator drift; expected 43 incumbents and 58 newcomers")
    _recheck_benchmark_inputs(verification, paths["repo"])
    for reference in sources:
        if sha256(Path(reference["path"])) != reference["sha256"]:
            raise ValueError(f"Benchmark source changed during analysis: {reference['path']}")
    write_json(target / "recovery.json", recovery)
    artifacts = {}
    for name, table in {
        "observations": frame, "expert_contrasts": expert_pairs, "expert_task_summary": task_summary,
        "expert_all_language_task_summary": all_language_tasks, "expert_composite_summary": composites,
        "expert_nll_accuracy_directions": directions,
        "expansion_contrasts": cohort_pairs, "expansion_task_summary": cohort_tasks,
        "expansion_common_five_tasks": cohort_summary, "cohort_support": support,
        "cohort_coverage": coverage.reset_index(),
    }.items():
        path = target / f"{name}.csv"
        table.to_csv(path, index=False)
        artifacts[name] = _reference(path) | {"rows": len(table)}
    write_json(target / "diagnostics.json", diagnostics)
    report = {
        "schema": "stage1_saturation_benchmarks/v1", "status": "complete_with_endpoint_fallback" if recovery["status"] == "endpoint_fallback" else "complete",
        "recovery": recovery, "verification": verification, "diagnostics": diagnostics,
        "sources": sources, "artifacts": artifacts,
        "result": "Task-language matched descriptive expert and expansion contrasts; unavailable longitudinal evidence stays an explicit dependency.",
    }
    write_json(target / "report.json", report)
    return report
