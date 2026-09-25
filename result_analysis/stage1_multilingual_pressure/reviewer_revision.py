"""Reviewer-facing diagnostics and portable literature fits, without refitting.

The historical joint-story and v8 campaigns are immutable inputs. All group
comparisons retain the original fold populations and trajectory weighting.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "external/research/master_thesis/stage1_paper_naacl2027_scaling_laws"
PREVIOUS = ROOT / "result_analysis/stage1_joint_story_v1"
ATLAS = ROOT / "result_analysis/stage1_atlas_comparison_v8_parallel"
OUTPUT = ROOT / "result_analysis/stage1_reviewer_revision_v1"
KEYS = ["fold", "trajectory_id", "readout_id", "language"]
LANGUAGE_METADATA = Path(__file__).resolve().parent / "reference_data/language_tier_metadata.csv"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def matched_rows(left, right):
    """Reject missing, extra, or duplicate observations before comparing laws."""
    if left.duplicated(KEYS).any() or right.duplicated(KEYS).any():
        raise ValueError("duplicate prediction membership")
    joined = left.merge(right, on=KEYS, how="outer", validate="one_to_one",
                        suffixes=("_5", "_6"), indicator=True)
    if not joined._merge.eq("both").all():
        raise ValueError("prediction scoring populations differ")
    return joined.drop(columns="_merge")


def composition_diagnostics(predictions, metadata):
    heldout = predictions.loc[predictions.split.eq("test")]
    columns = KEYS + ["squared_error"]
    paired = matched_rows(heldout.loc[heldout.model.eq("M5-ND"), columns],
                          heldout.loc[heldout.model.eq("M6-ND"), columns])
    meta = metadata.loc[metadata.tier.eq("K200")].copy()
    if meta.language.duplicated().any():
        raise ValueError("duplicate language metadata")
    paired = paired.merge(meta, on="language", how="left", validate="many_to_one")
    if paired["name"].isna().any():
        raise ValueError("missing language metadata")
    paired["family"] = paired.family.fillna("Unassigned")
    paired["resource_availability"] = paired.resource_availability.fillna("UNKNOWN").str.upper()
    records = []
    for fold, rows in paired.groupby("fold", sort=True):
        rows = rows.copy()
        rows["w"] = 1 / (rows.trajectory_id.nunique() * rows.groupby("trajectory_id").language.transform("size"))
        if not np.isclose(rows.w.sum(), 1):
            raise ValueError("fold weights do not sum to one")
        for dimension in ("all", "language", "resource_availability", "family", "production_script"):
            groups = [("All", rows)] if dimension == "all" else rows.groupby(dimension, sort=True, dropna=False)
            for group, part in groups:
                weight = float(part.w.sum())
                mse5 = float(np.sum(part.w * part.squared_error_5) / weight)
                mse6 = float(np.sum(part.w * part.squared_error_6) / weight)
                records.append(dict(fold=fold, dimension=dimension, group=group,
                    rows=len(part), languages=part.language.nunique(), trajectories=part.trajectory_id.nunique(),
                    scoring_weight=weight, rmse_m5=np.sqrt(mse5), rmse_m6=np.sqrt(mse6),
                    rmse_change=np.sqrt(mse6)-np.sqrt(mse5),
                    fold_mse_contribution=weight*(mse6-mse5)))
    result = pd.DataFrame(records)
    for fold, rows in result.groupby("fold"):
        total = rows.loc[rows.dimension.eq("all"), "fold_mse_contribution"].iloc[0]
        for dimension, part in rows.loc[~rows.dimension.eq("all")].groupby("dimension"):
            np.testing.assert_allclose(part.fold_mse_contribution.sum(), total, rtol=1e-10, atol=1e-14)
    return result


def horizon_diagnostics(predictions):
    rows = predictions.loc[predictions.split.eq("test")]
    keys = ["model", "fold", "D_total", "trajectory_id"]
    main = rows.groupby(keys)[["squared_error", "residual"]].mean().groupby(keys[:-1]).mean().reset_index()
    main["rmse"] = np.sqrt(main.squared_error)
    tail = rows.loc[rows.ladder.eq("D") & rows.E.eq(32) & rows.K.isin([12, 50])]
    keys = ["model", "fold", "K", "D_total", "trajectory_id"]
    tail = tail.groupby(keys)[["squared_error", "residual"]].mean().groupby(keys[:-1]).mean().reset_index()
    tail["rmse"] = np.sqrt(tail.squared_error)
    return main, tail


def preservation_diagnostics(frame, policies, metadata, penalty):
    from .smoothing import LearningCurve
    policies = policies.query("base_K == 50 and target_K == 200 and cap == 2200000000 and baseline_F == 2 and method == 'smooth' and tolerance == 0")
    meta = metadata.loc[metadata.tier.eq("K50")].set_index("language")
    records, input_rows = [], []
    for row in policies.itertuples():
        old_ladder, old_e = row.baseline_config.split("/E")
        new_ladder, new_e = row.config.split("/E")
        old_tokens = row.baseline_F*1e18/(6*row.baseline_N_act)
        for language in meta.index:
            values = []
            for role, ladder, experts, tier, tokens in (("reference", old_ladder, int(old_e), 50, old_tokens),
                    ("expanded", new_ladder, int(new_e), 200, row.D_total)):
                group = frame.loc[frame.ladder.eq(ladder) & frame.E.eq(experts) & frame.K.eq(tier) & frame.language.eq(language)].sort_values("D_total")
                curve = LearningCurve.fit(group.D_total.to_numpy(), group.adjusted_loss.to_numpy(), penalty)
                if tokens < group.D_total.min() or tokens > group.D_total.max():
                    raise ValueError("preservation interpolation outside support")
                values.append(float(curve(np.array([tokens]))[0]))
                for point in group.itertuples():
                    input_rows.append(dict(objective=row.objective, role=role, language=language,
                        D_total=point.D_total, adjusted_loss=point.adjusted_loss, query_tokens=tokens))
            records.append(dict(objective=row.objective, language=language, name=meta.loc[language, "name"],
                resource=meta.loc[language, "resource_availability"], family=meta.loc[language, "family"],
                script=meta.loc[language, "production_script"], reference_loss=values[0], expanded_loss=values[1],
                loss_delta=values[1]-values[0], compute_multiplier=row.compute_multiplier,
                config=row.config, unknown_continuations=row.unknown_continuations))
    result = pd.DataFrame(records)
    for row in policies.itertuples():
        delta = result.loc[result.objective.eq(row.objective), "loss_delta"]
        np.testing.assert_allclose([delta.mean(), delta.max()], [row.mean_delta, row.worst_delta], atol=1e-10, rtol=0)
    return result, pd.DataFrame(input_rows)


def allocation_margins(frame):
    rows = frame.query("cap == 400000000 and method == 'smooth'")
    records = []
    for k, group in rows.groupby("K"):
        for budget in (2., 4.):
            values = []
            for recipe, part in group.groupby("config"):
                part = part.sort_values("F")
                if not part.F.min() <= budget <= part.F.max():
                    raise ValueError("margin query outside support")
                values.append((recipe, float(np.interp(np.log(budget), np.log(part.F), part.loss))))
            best = min(loss for _, loss in values)
            for recipe, loss in values:
                records.append(dict(K=k, F=budget, config=recipe, loss=loss, regret=loss-best,
                                    near_005=loss-best <= .005, near_010=loss-best <= .01))
    return pd.DataFrame(records)


def export_literature(destination):
    """Release the exact selected coefficients and loss-blind inputs for all completed variants."""
    plan = json.loads((ATLAS/"plan.json").read_text())
    audit = json.loads((ATLAS/"audit.json").read_text())
    report = json.loads((ATLAS/"reports/report.json").read_text())
    if report["sha256"] != "c16de32eb0c5b0932469029a445351cc0338aebc6449469b2b7327c7757ba4bd":
        raise ValueError("v8 literature report changed")
    if audit["plan_sha256"] != plan["sha256"] or report["audit_sha256"] != audit["sha256"]:
        raise ValueError("literature lineage mismatch")
    status = pd.read_csv(ATLAS/"reports/model_status.csv")
    complete = set(status.loc[status.status.eq("certified"), "model"])
    if len(complete) != 21:
        raise ValueError("unexpected v8 completed population")
    packets = {}
    for binding in plan["packets"]:
        path = Path(binding["path"])
        if sha(path) != binding["file_sha256"]:
            raise ValueError("ATLAS packet drift")
        packet = json.loads(path.read_text())
        packets[(packet["fold"], packet["language"])] = packet
    exported = []
    for receipt in audit["coverage"]:
        if receipt["model"] not in complete:
            continue
        if not receipt["certified"]:
            raise ValueError("incomplete variant cannot be scored")
        path = Path(receipt["receipt"]["path"])
        if sha(path) != receipt["receipt"]["file_sha256"]:
            raise ValueError("selected literature receipt drift")
        selected = json.loads(path.read_text())
        packet = packets[(receipt["fold"], receipt["language"])]
        if selected["packet_sha256"] != packet["sha256"]:
            raise ValueError("selected fit belongs to different packet")
        exported.append(dict(model=receipt["model"], fold=receipt["fold"], language=receipt["language"],
            spec=selected["spec"], coordinates=selected["selected"]["coordinates"],
            training_objective=selected["selected"]["objective"], receipt_sha256=sha(path)))
    destination.mkdir(parents=True)
    (destination/"selected.json").write_text(json.dumps(exported)+"\n")
    (destination/"packets.json").write_text(json.dumps([dict(fold=p["fold"], language=p["language"],
        donors=p["donors"], train=p["train"], test=p["test"], unigram_nll=p["unigram_nll"])
        for p in packets.values()])+"\n")
    predictions = pd.read_parquet(ATLAS/"reports/predictions.parquet")
    reference = predictions.loc[predictions.model.eq("M6-ND")]
    for name in sorted(complete):
        matched_rows(reference[KEYS], predictions.loc[predictions.model.eq(name), KEYS])
    predictions.loc[predictions.model.isin(complete)].to_parquet(destination/"predictions.parquet", index=False)
    for name in ("model_status.csv", "numerical_coverage.csv", "prediction_sensitivity.csv"):
        shutil.copyfile(ATLAS/"reports"/name, destination/name)
    (destination/"report.json").write_text(json.dumps(dict(source_file_sha256=sha(ATLAS/"reports/report.json"),
        **{k:report[k] for k in ("statistics", "decision", "status", "unresolved_models")}))+"\n")
    # Relative, executable specification; no cluster configuration or user paths.
    protocol = {k:plan["protocol"][k] for k in ("data", "family", "loss", "N_total", "numerics", "panel", "deferred_panel")}
    (destination/"protocol.json").write_text(json.dumps(protocol, indent=2)+"\n")
    return complete


def export_training_spec(destination):
    """Export measured release records and explicit configuration provenance."""
    from sentencepiece import SentencePieceProcessor, sentencepiece_model_pb2
    release = ROOT/"result_analysis/stage1_abcd_jointmoe_x1_v1/tables"
    destination.mkdir(parents=True)
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(v) for v in value]
        if isinstance(value, str) and value.startswith('/'):
            return dict(artifact_name=Path(value).name, deployment_path_removed=True)
        return value
    dataset = pd.read_parquet(release/'dataset_release.parquet').iloc[0]
    inputs = json.loads(dataset.inputs_json)
    tokenizer = inputs['tokenizer_model']
    tokenizer_path = Path(tokenizer['path'])
    if sha(tokenizer_path) != tokenizer['sha256']:
        raise ValueError('tokenizer differs from the observed dataset release')
    proto = sentencepiece_model_pb2.ModelProto()
    proto.ParseFromString(tokenizer_path.read_bytes())
    original = SentencePieceProcessor(model_proto=proto.SerializeToString())
    del proto.trainer_spec.input[:]
    proto.trainer_spec.model_prefix = 'tokenizer'
    model_path = destination/'tokenizer.model'
    model_path.write_bytes(proto.SerializeToString())
    sanitized = SentencePieceProcessor(model_file=str(model_path))
    probes = [' '.join(p.piece for p in proto.pieces[j:j+64]) for j in range(0, len(proto.pieces), 64)]
    if original.encode(probes) != sanitized.encode(probes):
        raise ValueError('anonymous tokenizer changed segmentation')
    spec = json.loads((ROOT/'configs/scaling_law/multilingual_moe_ab_v2/study_spec.json').read_text())
    source = json.loads((ROOT/'configs/data_sources/fineweb2_v2_1_1_source_lock.json').read_text())
    result = json.loads((tokenizer_path.parent/'tokenizer_training_result.json').read_text())
    training = pd.read_parquet(release/'training_configs.parquet')
    observed = []
    for row in training.itertuples():
        observed.append(dict(job=row.training_job_id, trajectory=row.trajectory_id, role=row.job_role,
            configuration=clean(json.loads(row.run_configuration_json)),
            metadata=clean(json.loads(row.training_metadata_json)), manifest_sha256=row.training_manifest_sha256))
    (destination/'training_configurations.json').write_text(json.dumps(observed)+'\n')
    launches = pd.read_parquet(release/'launch_provenance.parquet')
    columns = ['source_family','orchestration_commit','orchestration_tracked_diff_sha256',
               'bridge_commit','bridge_tracked_diff_sha256','bridge_dirty']
    launches[columns].to_csv(destination/'software_versions.csv', index=False)
    for name, columns in {
        'readout_training_bindings':['readout_id','training_job_id','trajectory_id','ladder','experts','language_count','lineage_status'],
        'unique_physical_study_compute':None,
        'unique_physical_job_compute':None,
        'training_jobs':['training_job_id','trajectory_id','source_family','ladder','experts','language_count','job_role','parent_training_job_id','target_tokens','actual_end_tokens','expected_consumed_samples','end_to_end_seconds','peak_learning_rate','resource'],
        'model_configs':['model_config_id','ladder','experts','num_layers','hidden_size','ffn_hidden_size','num_attention_heads','sequence_length','vocab_size','moe_router_topk','dropless','declared_active_parameters','configured_design_total_parameters'],
    }.items():
        frame = pd.read_parquet(release/(name+'.parquet'))
        (frame if columns is None else frame[columns]).to_csv(destination/(name+'.csv'), index=False)
    validation = pd.read_parquet(release/'validation_language.parquet')
    columns = ['readout_id','trajectory_id','language','metric_role','actual_tokens','token_count',
               'raw_nll','atlas_tao_unigram_adjusted_loss','unigram_log_probability_sum',
               'validation_input_identity_sha256','target_token_ids_sha256','unigram_counts_sha256']
    validation[columns].to_parquet(destination/'validation_observations.parquet', index=False)
    public = dict(schema_version='stage1_training_specification/v1',
        data_sources={k: {v:source[k][v] for v in ['dataset','dataset_revision']} for k in ['english_corpus','non_english_corpus']},
        tokenizer_policy=spec['tokenizer_policy'], validation_policy=spec['validation_policy'],
        selection_contract=json.loads(dataset.selection_contract_json),
        tokenizer=dict(original_sha256=tokenizer['sha256'], anonymous_sha256=sha(model_path),
            change='trainer input/model-prefix metadata only; tokenizer pieces and normalizer unchanged',
            segmentation_parity_probes=len(probes), trainer_spec=str(proto.trainer_spec),
            normalizer=proto.normalizer_spec.name),
        tokenizer_training_result=clean(result),
        optimizer=spec['optimizer_policy'],
        learning_rate='exp(8.39 - 0.81*ln(N_act_nonembedding) - 0.25*ln(E)); JointMoE-x1 production overlay',
        training_policy={k:spec['training_policy'][k] for k in ['model_seed','dataset_shuffle_seed','warmup_tokens','readout_protocol','global_batch_ramp']},
        release_manifest_sha256=dataset.manifest_file_sha256,
        reproduction_scope='Exact released configurations and analysis observations; raw corpus acquisition and the complete original training environment are separate from fixed-fit replay.')
    (destination/'specification.json').write_text(json.dumps(public, indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("reviewer outputs are create-only; choose a fresh directory")
    from .joint_story import load_evidence
    from .derive import load_primary
    report, predictions, _, _, _, smooth, bindings = load_evidence()
    previous = json.loads((PREVIOUS/"manifest.json").read_text())
    for name, digest in previous["output_sha256"].items():
        if sha(PREVIOUS/name) != digest:
            raise ValueError("historical analysis changed")
    metadata = pd.read_csv(LANGUAGE_METADATA)
    args.output.mkdir(parents=True)
    for source in PREVIOUS.glob("*.csv"):
        shutil.copyfile(source, args.output/source.name)
    composition_diagnostics(predictions, metadata).to_csv(args.output/"composition_groups.csv", index=False)
    horizons, tails = horizon_diagnostics(predictions)
    pd.testing.assert_frame_equal(horizons, pd.read_csv(PREVIOUS/"horizon_metrics.csv"), check_exact=False, atol=1e-12, rtol=1e-12)
    tails.to_csv(args.output/"tail_metrics.csv", index=False)
    preservation, inputs = preservation_diagnostics(load_primary(ROOT), pd.read_csv(PREVIOUS/"expansion_policies.csv"), metadata, smooth["smoothing_strengths"]["smooth"])
    preservation.to_csv(args.output/"preservation_languages.csv", index=False)
    inputs.to_csv(args.output/"preservation_inputs.csv", index=False)
    allocation_margins(pd.read_csv(PREVIOUS/"allocation_regret.csv")).to_csv(args.output/"allocation_margins.csv", index=False)
    completed = export_literature(args.output/"literature")
    export_training_spec(args.output/'training')
    manifest = dict(schema_version="stage1_reviewer_revision/v1", evidence="structured internal prediction; observed-support allocation",
        units=previous["units"], source_files=bindings+[dict(path=str(path), file_sha256=sha(path)) for path in
            [PREVIOUS/"manifest.json", LANGUAGE_METADATA,
             ROOT/"configs/scaling_law/multilingual_moe_ab_v2/study_spec.json",
             ROOT/"configs/data_sources/fineweb2_v2_1_1_source_lock.json",
             *sorted((ROOT/"result_analysis/stage1_abcd_jointmoe_x1_v1/tables").glob("*.parquet"))]],
        code_sha256=sha(Path(__file__)), literature_complete=sorted(completed),
        output_sha256={str(f.relative_to(args.output)):sha(f) for f in sorted(args.output.rglob("*")) if f.is_file()})
    (args.output/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(f"Exported {len(manifest['output_sha256'])} reviewer artifacts; {len(completed)} completed literature variants", flush=True)


if __name__ == "__main__":
    main()
