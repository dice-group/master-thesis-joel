"""Bounded Stage 2 H100 calibration using subsets of the complete native caches.

No scheduler submissions or changes to checkpoint, tokenizer, target tokens,
metrics or complete benchmark membership. Subset scores are diagnostic only.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import gc
import json
from pathlib import Path
import resource
import subprocess
import time

import numpy as np

from . import stage2_extended_benchmarks as api
from multilingual_megatron.pipeline.stages.benchmarking.native_token_cache import TokenCacheWriter, load_cached_sequences
from multilingual_megatron.pipeline.stages.benchmarking.native_megatron_scoring import ScoredSequence


def select_documents(payload, widths, metadata, rng, *, uniform, per_bucket):
    """Cover every task, whole answer/window groups, width strata and truncations."""
    rows = payload['requests']
    if len(rows) != len(widths) or len(rows) != len(metadata):
        raise ValueError('native cache and request counts differ')
    selected = set(rng.choice(len(rows), size=min(uniform, len(rows)), replace=False).tolist())
    selected.add(int(np.argmax(widths)))
    selected.update(np.flatnonzero(metadata[:, 2]).tolist())
    for lower, upper in ((0, 64), (64, 128), (128, 256), (256, 512), (512, 1024), (1024, 2048)):
        indices = np.flatnonzero((widths > lower) & (widths <= upper))
        selected.update(rng.choice(indices, size=min(per_bucket, len(indices)), replace=False).tolist())
    selected_ids = {rows[i]['request_id'] for i in selected}
    keep = {(rows[i]['task'], rows[i]['doc_id']) for i in selected}
    for task in payload['tasks']:
        doc = task['documents'][int(rng.integers(len(task['documents'])))]
        keep.add((task['task'], doc['doc_id']))
    tasks, required_ids, implicit_groups = [], set(), set()
    for task in payload['tasks']:
        documents = []
        for doc in task['documents']:
            # PMI requests use different document IDs; native text windows may
            # also have their own IDs. The document's explicit references own
            # the group. Core harness manifests use task/document IDs instead.
            references = doc.get('conditional', []) + doc.get('unconditional', [])
            group = (task['task'], doc['doc_id'])
            if group in keep or selected_ids.intersection(references):
                documents.append(doc)
                if references:
                    required_ids.update(references)
                else:
                    implicit_groups.add(group)
        tasks.append({**task, 'documents': documents})
    indices = [i for i, row in enumerate(rows) if row['request_id'] in required_ids
               or (row['task'], row['doc_id']) in implicit_groups]
    retained_ids = {rows[i]['request_id'] for i in indices}
    if not selected_ids <= retained_ids or not required_ids <= retained_ids:
        raise ValueError('calibration selection lost a request or document dependency')
    return indices, tasks


def aggregate_checks(manifest, by_id, families):
    results = {}
    for name, data in families.items():
        tasks = [t for t in manifest['tasks'] if t['benchmark'] == name]
        requests = [r for r in manifest['requests'] if r['benchmark'] == name]
        part = {**manifest, 'tasks': tasks, 'requests': requests}
        aggregator = {'core': api.aggregate_metrics, 'candidate': api.aggregate_candidate,
                      'extension': api.aggregate_extension}[data['group']]
        metrics = aggregator(part, [by_id[r['request_id']] for r in requests])
        results[name] = dict(status='scoring_and_aggregation_passed', requests=len(requests),
            tasks=len(tasks), metric_rows=len(metrics),
            maximum_input_tokens=max(by_id[r['request_id']]['input_tokens'] for r in requests))
    return results


def initialize(profile_path, root):
    profile = api.read(profile_path)
    if profile['schema'] != 'stage2_h100_calibration/v1':
        raise ValueError('unsupported calibration profile')
    repo = (profile_path.resolve().parent / profile['repo_root']).resolve()
    root.mkdir(parents=True, exist_ok=False)
    parent = api.load(repo / profile['parent_campaign'])
    source, source_ref = api.runtime._snapshot(repo, root,
        dict(parent['profile'], model_runtime=parent['runtimes']))
    plan = dict(profile=profile, profile_reference=api.save(root / 'profile.json', profile),
                root=str(root), repo=str(repo), source=source, source_manifest=source_ref,
                parent_campaign=api.ref(repo / profile['parent_campaign']),
                purpose='runtime_calibration_not_benchmark_performance', jobs_submitted=0)
    api.save(root / 'plan.json', plan)


def prepare_model(root, model):
    plan = api.read(root / 'plan.json'); profile = plan['profile']; repo = Path(plan['repo'])
    parent = api.load(api.checked(plan['parent_campaign']))
    previous = repo / profile['validated_attempts'][model]
    attempt = api.read(previous / 'attempt.json')
    original = api.read(api.checked(attempt['spec']))
    original_receipt = api.read(api.checked(attempt['data_receipt']))
    api.runtime.validate_scores(attempt['spec'], expected_truncation=original_receipt['expected_truncation'])
    directory = root / 'data' / model
    directory.mkdir(parents=True, exist_ok=False)
    writer = TokenCacheWriter(directory / 'token_cache')
    combined = dict(schema='stage1_lm_eval_frozen_requests/v1', protocol='stage2_runtime_calibration',
                    purpose='diagnostic scoring and cost estimation only',
                    sampling='fixed-seed requests, every task, width strata, longest and all truncated inputs; whole documents',
                    tasks=[], requests=[])
    families, truncated, synthetic = {}, {}, {}
    rng = np.random.default_rng(profile['seed'])
    for name, family in parent['families'].items():
        receipt_path = Path(parent['root']) / 'data' / model / 'full' / name / 'receipt.json'
        receipt = api.read(receipt_path)
        payload = api.read(api.checked(receipt['requests']))
        cache = api.read(api.checked(receipt['token_cache']))
        arrays = {key: api.checked(value) for key, value in cache['files'].items()}
        offsets = np.load(arrays['offsets.npy'], mmap_mode='r', allow_pickle=False)
        metadata = np.load(arrays['metadata.npy'], mmap_mode='r', allow_pickle=False)
        tokens = np.memmap(arrays['tokens.i32'], mode='r', dtype='<i4')
        widths = np.diff(offsets) - 1
        if len(widths) != receipt['request_count'] or np.any(widths < 1) or np.any(widths > 2048):
            raise ValueError('full cache width or count mismatch')
        if np.any(metadata[:, 0] + metadata[:, 1] != widths) or offsets[-1] != len(tokens):
            raise ValueError('full cache continuation boundaries mismatch')
        indices, tasks = select_documents(payload, widths, metadata, rng,
            uniform=profile['uniform_requests_per_family'], per_bucket=profile['requests_per_length_bucket'])
        selected_rows = [payload['requests'][i] for i in indices]
        combined['tasks'].extend(tasks)
        for i, row in zip(indices, selected_rows, strict=True):
            start, stop = int(offsets[i]), int(offsets[i + 1])
            seq = ScoredSequence(request_index=len(combined['requests']), request_id=row['request_id'],
                input_ids=tokens[start:stop-1], labels=tokens[start+1:stop],
                continuation_start=int(metadata[i, 0]), continuation_tokens=int(metadata[i, 1]),
                truncated_tokens=int(metadata[i, 2]))
            writer.append(seq); combined['requests'].append(row)
            synthetic[row['request_id']] = dict(request_id=row['request_id'],
                loglikelihood=-float(seq.continuation_tokens), scored_tokens=seq.continuation_tokens,
                input_tokens=len(seq.input_ids), truncated_tokens=seq.truncated_tokens)
            if seq.truncated_tokens: truncated[row['request_id']] = seq.truncated_tokens
        families[name] = dict(group=family['group'], full_receipt=api.ref(receipt_path),
            full_requests=receipt['request_count'], full_documents=receipt['documents'],
            full_width_histogram=receipt['width_histogram'], calibration_requests=len(indices),
            calibration_documents=sum(len(t['documents']) for t in tasks), tasks=len(tasks),
            calibration_width_histogram=dict(Counter(map(int, widths[indices]))))
        print(f'{model}/{name}: {len(indices)} requests across {len(tasks)} tasks', flush=True)
        del payload, offsets, metadata, tokens, widths, selected_rows, tasks
        gc.collect()
    # Exercise the real aggregators before reserving GPU time. Synthetic values
    # check structure only and are never retained as scientific observations.
    aggregate_checks(combined, synthetic, families)
    requests_ref = api.save(directory / 'requests.json', combined, 'manifest_sha256')
    cache_ref = writer.finish(request_sha256=requests_ref['sha256'], tokenizer=original['tokenizer'],
                              sequence_length=original['evaluation']['sequence_length'])
    receipt = dict(requests=requests_ref, token_cache=cache_ref, expected_truncation=truncated,
                   families=families, parent_spec=attempt['spec'], requests_total=len(combined['requests']))
    api.save(directory / 'receipt.json', receipt)
    old_source = str(Path(attempt['source_manifest']['path']).parent / 'source')
    for phase in ('fixed', 'auto'):
        job = root / 'jobs' / model / phase; job.mkdir(parents=True)
        spec = copy.deepcopy(original)
        spec.update(request_manifest=requests_ref, token_cache=cache_ref, output_dir=str(job / 'scores'))
        spec['evaluation']['max_gpu_hours'] = profile['maximum_gpu_hours_per_attempt']
        if phase == 'auto': spec['evaluation']['batching'] = profile['batching']
        spec_ref = api.save(job / 'spec.json', spec, 'spec_sha256')
        api.runtime.load_native_benchmark_score_spec(Path(spec_ref['path']))
        run = Path(api.checked(attempt['run'])).read_text().replace(str(previous), str(job)).replace(old_source, plan['source'])
        (job / 'run.sh').write_text(run)
        subprocess.run(['bash', '-n', str(job / 'run.sh')], check=True)
        api.save(job / 'attempt.json', dict(spec=spec_ref, run=api.ref(job / 'run.sh'),
            data_receipt=api.ref(directory / 'receipt.json'), source_manifest=plan['source_manifest'],
            parent_attempt=api.ref(previous / 'attempt.json'), phase=phase, model=model))
    print(f'{model}: preparation complete', flush=True)


def validate_model(root, model, phase):
    job = root / 'jobs' / model / phase
    receipt = api.read(root / 'data' / model / 'receipt.json')
    scores = api.runtime.validate_scores(api.ref(job / 'spec.json'), expected_truncation=receipt['expected_truncation'])
    manifest = api.read(api.checked(receipt['requests']))
    cache = api.read(api.checked(receipt['token_cache']))
    metadata = np.load(api.checked(cache['files']['metadata.npy']), mmap_mode='r')
    by_id = {r['request_id']: r for r in scores['scores']}
    for request, row in zip(manifest['requests'], metadata, strict=True):
        if by_id[request['request_id']]['scored_tokens'] != int(row[1]):
            raise ValueError('target-token coverage changed')
    families = aggregate_checks(manifest, by_id, receipt['families'])
    comparison = None
    if phase == 'auto':
        reference = api.runtime.validate_scores(api.ref(root / 'jobs' / model / 'fixed/spec.json'),
                                               expected_truncation=receipt['expected_truncation'])
        delta = max(abs(r['loglikelihood'] - by_id[r['request_id']]['loglikelihood']) for r in reference['scores'])
        comparison = dict(maximum_request_difference=delta, tolerance=0.01, passed=delta <= 0.01)
    report = dict(model=model, phase=phase, families=families, total_requests=len(by_id),
        peak_vram_GiB=scores['timing']['peak_vram_bytes']/2**30,
        scoring_seconds=scores['timing']['scoring_seconds'], setup_seconds=scores['timing']['setup_seconds'],
        batching_comparison=comparison, full_suite_validated=False,
        status='passed' if comparison is None or comparison['passed'] else 'batch_change_rejected')
    api.save(job / 'validation.json', report)
    print(json.dumps({k:v for k,v in report.items() if k != 'families'}, indent=2))


def estimate_model(root, model, phase):
    """Weight measured batch times by each full workload's actual native lengths."""
    job = root / 'jobs' / model / phase
    validation = api.read(job / 'validation.json')
    if validation['status'] != 'passed':
        raise ValueError('runtime estimates require a validated scoring phase')
    spec = api.read(job / 'spec.json')
    scores = api.read(Path(spec['output_dir']) / 'scores.json')
    receipt = api.read(root / 'data' / model / 'receipt.json')
    timing = scores['timing']; measurements = timing['forward_batches']
    batch_policy = scores['batching']
    # Length-specific medians reduce launch/JIT outliers. Percentile scenarios
    # describe measured timing spread; they are not confidence intervals.
    groups = {}
    for row in measurements[1:]:
        if row['requests'] < 2:
            continue
        key = (max(64, 1 << (row['width']-1).bit_length()), row['requests'], (row['width']+31)//32)
        groups.setdefault(key, []).append(row)
    points = []
    for (upper, batch, _bin), rows in sorted(groups.items()):
        seconds = [r['seconds'] for r in rows]
        points.append(dict(upper=upper, batch=batch, width=float(np.median([r['width'] for r in rows])),
            seconds=float(np.median(seconds)), low=float(np.quantile(seconds, .1)),
            high=float(np.quantile(seconds, .9)), observations=len(rows)))
    python_seconds = max(0, timing['scoring_seconds']-sum(r['seconds'] for r in measurements)) / scores['counts']['requests']
    startup_timing = timing
    startup_output = Path(spec['output_dir'])
    if phase == 'auto':
        # Hold startup costs constant so filesystem cache warmth is not
        # credited as a batching improvement.
        fixed_spec = api.read(root / 'jobs' / model / 'fixed/spec.json')
        startup_output = Path(fixed_spec['output_dir'])
        startup_timing = api.read(startup_output / 'scores.json')['timing']
    launcher_path = startup_output / 'launcher_result.json'
    launcher_seconds = api.read(launcher_path)['runtime_seconds'] if launcher_path.exists() else startup_timing['total_seconds']
    startup = max(120, launcher_seconds-startup_timing['scoring_seconds']-startup_timing.get('calibration_seconds', 0))
    families = {}
    for family, data in receipt['families'].items():
        histogram = sorted((int(w), n) for w, n in data['full_width_histogram'].items())
        lengths = np.repeat([w for w,n in histogram], [n for w,n in histogram])
        total = dict(seconds=0., low=0., high=0.)
        if phase == 'fixed':
            selections = [(None, spec['evaluation']['micro_batch_size'])]
        else:
            selections = [(b['upper_length'], b['batch_size']) for b in batch_policy['buckets']]
        covered = 0
        for upper, batch in selections:
            selected = lengths if upper is None else lengths[(lengths <= upper) & (lengths > (0 if upper == 64 else upper//2))]
            if len(selected) == 0:
                continue
            covered += len(selected)
            widths = selected[batch-1::batch]
            if len(selected) % batch:
                widths = np.append(widths, selected[-1])
            local = sorted((p for p in points if p['batch'] == batch and (upper is None or p['upper'] == upper)), key=lambda p:p['width'])
            if not local:
                raise ValueError(f'no measured timing support for {model}/{family}, batch={batch}, upper={upper}')
            for key in total:
                total[key] += float(np.interp(widths, [p['width'] for p in local], [p[key] for p in local]).sum())
        if covered != data['full_requests']:
            raise ValueError('calibration length buckets do not cover the full workload')
        # Each family is a separate job. Account for a model load per job and
        # an explicit five-minute large-manifest/cache/output I/O allowance.
        overhead = startup + 300 + python_seconds*data['full_requests']
        families[family] = dict(requests=data['full_requests'], documents=data['full_documents'],
            hours=(total['seconds']+overhead)/3600, low_hours=(total['low']+overhead)/3600,
            high_hours=(total['high']+overhead)/3600, startup_seconds=startup,
            io_allowance_seconds=300, python_seconds_per_request=python_seconds,
            planning_wall_minutes=max(30, int(np.ceil(1.25*(total['high']+overhead)/900))*15))
    return dict(model=model, phase=phase, requests=sum(x['requests'] for x in families.values()),
        hours=sum(x['hours'] for x in families.values()), low_hours=sum(x['low_hours'] for x in families.values()),
        high_hours=sum(x['high_hours'] for x in families.values()), benchmarks=families,
        validation=api.ref(job / 'validation.json'), scoring_spec=api.ref(job / 'spec.json'), timing_points=points,
        peak_vram_GiB=validation['peak_vram_GiB'], measured_scoring_seconds=timing['scoring_seconds'],
        measured_requests=scores['counts']['requests'])


def check_full_input(root, model):
    """Measure full-size CPU loading on the largest request manifest, without a model."""
    receipt = api.read(root / 'data' / model / 'receipt.json')
    family = max(receipt['families'], key=lambda name: Path(api.read(
        api.checked(receipt['families'][name]['full_receipt']))['requests']['path']).stat().st_size)
    full = api.read(api.checked(receipt['families'][family]['full_receipt']))
    job = root / 'cpu_checks' / model; job.mkdir(parents=True, exist_ok=False)
    spec = api.read(root / 'jobs' / model / 'fixed/spec.json')
    spec.update(request_manifest=full['requests'], token_cache=full['token_cache'], output_dir=str(job / 'unused_scores'))
    api.save(job / 'spec.json', spec, 'spec_sha256')
    started = time.perf_counter()
    native = api.runtime.load_native_benchmark_score_spec(job / 'spec.json')
    rows = api.read(api.checked(full['requests']))['requests']
    sequences = load_cached_sequences(full['token_cache'], native, rows)
    if len(sequences) != full['request_count']:
        raise ValueError('full CPU request coverage differs')
    result = dict(status='full_input_load_passed', model=model, benchmark=family, requests=len(sequences),
        seconds=time.perf_counter()-started, peak_host_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
        gpu_execution=False, source_receipt=receipt['families'][family]['full_receipt'])
    api.save(job / 'validation.json', result)
    print(json.dumps(result, indent=2))


def report(root):
    plan = api.read(root / 'plan.json'); results = {}
    for model in plan['profile']['validated_attempts']:
        phases = {}
        for phase in ('fixed', 'auto'):
            path = root / 'jobs' / model / phase / 'validation.json'
            if path.exists() and api.read(path)['status'] == 'passed':
                phases[phase] = estimate_model(root, model, phase)
        if not phases:
            continue
        selected = 'fixed' if 'fixed' in phases else 'auto'
        if 'auto' in phases and phases['auto']['hours']*1.02 < phases[selected]['hours']:
            selected = 'auto'
        results[model] = dict(selected=selected, estimates=phases)
    artifact = dict(status='measured_calibration_with_workload_extrapolation', models=results,
        method='Native full-length histograms weighted by measured median forward times; independent model loading per benchmark; five minutes I/O allowance per job. Projections hold the measured batch sizes per length bucket fixed; separate full-job calibration can select different sizes.',
        validation_scope='Fixed runs verify execution and aggregation. Auto runs additionally require all calibration scores to agree with the fixed run. This does not establish equivalence across hardware or parallelism settings.',
        units='Wall hours equal GPU-hours for one GPU; queue waiting and calibration cost excluded.',
        uncertainty='10th/90th timing percentile scenarios, not statistical confidence intervals. Full-job I/O and performance drift remain estimates.',
        scheduling='Suggested limits add 25 percent to the high timing scenario and round up to 15 minutes, with a 30-minute minimum; these are planning allowances, not measured costs.',
        hardware=api.ref(root / 'hardware.csv') if (root / 'hardware.csv').exists() else None,
        analysis_source=api.ref(Path(__file__)), full_suite_validated=False, jobs_submitted=0)
    api.save(root / 'runtime_estimates.json', artifact)
    lines = ['# Single-H100 benchmark calibration', '', artifact['units'], '',
             '| Model | Measured batch policy | Hours | Timing scenarios |', '| --- | --- | ---: | ---: |']
    for model, entry in results.items():
        r = entry['estimates'][entry['selected']]
        lines.append(f"| {model} | {entry['selected']} | {r['hours']:.1f} | {r['low_hours']:.1f}–{r['high_hours']:.1f} |")
    lines += ['', artifact['method'], '', artifact['uncertainty'], '', artifact['scheduling'], '', artifact['validation_scope'], '',
              'These are diagnostic subset checks and runtime projections, not full benchmark results.']
    for model, entry in results.items():
        lines += ['', f'## {model}', '', '| Benchmark | Requests | Hours | Suggested limit (h) |', '| --- | ---: | ---: | ---: |']
        for name, value in entry['estimates'][entry['selected']]['benchmarks'].items():
            lines.append(f"| {name} | {value['requests']:,} | {value['hours']:.2f} | {value['planning_wall_minutes']/60:.2f} |")
    (root / 'runtime_estimates.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({m: e['estimates'][e['selected']]['hours'] for m,e in results.items()}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('initialize', 'prepare', 'validate', 'report', 'check-full-input'))
    parser.add_argument('--profile', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model')
    parser.add_argument('--phase', choices=('fixed', 'auto'), default='fixed')
    args = parser.parse_args(); root = args.output.resolve()
    if args.command == 'initialize': initialize(args.profile, root)
    elif args.command == 'prepare': prepare_model(root, args.model)
    elif args.command == 'report': report(root)
    elif args.command == 'check-full-input': check_full_input(root, args.model)
    else: validate_model(root, args.model, args.phase)


if __name__ == '__main__':
    main()
