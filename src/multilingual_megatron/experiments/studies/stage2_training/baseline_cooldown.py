"""Prepare and validate a source-sealed baseline compute-budget continuation.

Preparation is CPU-only. Submission is an explicit, one-shot action. The existing
Bridge wrapper owns full-state loading, all-rank resume guards and endpoint audits.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tarfile
import tempfile

from multilingual_megatron.pipeline.stages.training.checkpoint_state import (
    inspect_full_state_checkpoint, _load_torch_dict, _load_distributed_common_state,
)
from multilingual_megatron.repo import find_repo_root

MODULE = 'multilingual_megatron.experiments.studies.stage2_training.baseline_cooldown'
RUNNER = 'multilingual_megatron.pipeline.backends.megatron_bridge.run_megatron_bridge_training'


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def schedule(cfg):
    p, e = cfg['parent'], cfg['endpoint']
    gbs, seq = 128, 2048
    if p['tokens'] != p['samples'] * seq or e['tokens'] != e['samples'] * seq:
        raise ValueError('Token/sample mismatch')
    if e['samples'] - p['samples'] != (e['step'] - p['step']) * gbs:
        raise ValueError('Continuation step/sample mismatch; do not ignore the batch ramp')
    if e['cooldown_start_samples'] - p['samples'] != (e['cooldown_start_step'] - p['step']) * gbs:
        raise ValueError('Cooldown start step/sample mismatch')
    decay = e['samples'] - e['cooldown_start_samples']
    if decay != round(e['samples'] / (5 * gbs)) * gbs or decay * seq != e['cooldown_tokens']:
        raise ValueError('Expected final-20-percent cooldown rounded to the nearest update')
    if not p['samples'] < e['cooldown_start_samples'] < e['samples']:
        raise ValueError('Parent must precede cooldown')
    if e['samples'] % gbs or decay % gbs:
        raise ValueError('Schedule must use complete updates')
    return {'scheduler.lr_decay_iters': str(e['samples'] // gbs),
            'scheduler.lr_wsd_decay_iters': str(decay // gbs)}


def command(cfg, repo, source, root):
    # Reuse the actual recorded invocation, not a reconstructed approximation.
    with (repo / cfg['source_log']).open() as stream:
        first = stream.readline().strip()
    args = shlex.split(first.split(' cmd=', 1)[1])
    if args[1:3] != ['-m', RUNNER]:
        raise ValueError('Unexpected recorded runner')
    pairs, flags, overrides = {}, [], {}
    i = 3
    while i < len(args):
        key = args[i]
        if key == '--extra-override':
            k, v = args[i + 1].split('=', 1)
            overrides[k] = v
            i += 2
        elif i + 1 < len(args) and not args[i + 1].startswith('--'):
            pairs[key] = args[i + 1]
            i += 2
        else:
            flags.append(key)
            i += 1
    # The log is human-readable; recover exact quoting from the JSON invocation.
    recorded = read(repo / cfg['source_command'])['cmd']
    for item in recorded:
        if '=' in item and item.split('=', 1)[0] in overrides:
            key, value = item.split('=', 1)
            overrides[key] = value
    if (pairs['--train-iters'], pairs['--global-batch-size'], pairs['--seq-length']) != ('269634', '128', '2048'):
        raise ValueError('Recorded baseline scientific contract changed')
    if float(overrides['optimizer.lr']) != cfg.get('peak_learning_rate', 0.0002):
        raise ValueError('Recorded command learning rate differs from the requested baseline')
    e, p = cfg['endpoint'], cfg['parent']
    output = root / 'train'
    pairs.update({'--bridge-root': str(source / 'external/Megatron-Bridge'),
                  '--output-dir': str(output), '--python-executable': cfg['python'],
                  '--save-interval': str(e['step']), '--expected-end-step': str(e['step']),
                  '--expected-consumed-samples': str(e['samples']),
                  '--data-manifest': str(repo / cfg['manifest']),
                  '--resume-checkpoint-root': str(repo / p['root']),
                  '--resume-checkpoint-step': str(p['step']),
                  '--resume-checkpoint-consumed-samples': str(p['samples'])})
    overrides.update(schedule(cfg))
    overrides.update({'train.exit_interval': str(e['step']),
                      'checkpoint.save': str(output / 'checkpoints'),
                      'checkpoint.save_interval': str(e['step']),
                      'logger.wandb_project': 'thesis_stage_2',
                      'logger.wandb_exp_name': cfg['id'],
                      'logger.wandb_save_dir': str(root / 'wandb'),
                      'tokenizer.tokenizer_model': str(repo / cfg['tokenizer'])})
    # The wrapper pins an absolute iteration directory and installs the guard.
    overrides.pop('checkpoint.load', None)
    overrides.pop('checkpoint.ckpt_step', None)
    result = [cfg['python'], '-m', RUNNER]
    for k, v in pairs.items():
        result += [k, v]
    result += flags
    for k, v in overrides.items():
        result += ['--extra-override', k + '=' + v]
    return result


def audit_parent(cfg, repo):
    p = cfg['parent']
    state = inspect_full_state_checkpoint(checkpoint_root=repo / p['root'],
        checkpoint_step=p['step'], expected_step=p['step'], expected_consumed_samples=p['samples'])
    if not state.valid_full_state:
        raise ValueError(f'Invalid parent: {state.errors}')
    result = state.to_dict()
    if cfg.get('schema') == 'stage2_baseline_budget_cooldown/v2':
        result['baseline_identity'] = audit_identity(cfg, repo, Path(state.checkpoint_path))
    return result


def audit_identity(cfg, repo, checkpoint):
    """Bind parent, recorded command and final benchmark reference to one trajectory."""
    import yaml

    trajectory = (repo / cfg['trajectory_root']).resolve()
    reference = (repo / cfg['baseline_reference_checkpoint']).resolve()
    for path in (checkpoint, reference, repo / cfg['source_log'], repo / cfg['source_command'],
                 repo / cfg['endpoint']['selected_original_budget_checkpoint']):
        if not path.resolve().is_relative_to(trajectory):
            raise ValueError(f'Baseline trajectory mismatch: {path}')
    if (repo / cfg['source_command']).resolve().parent != checkpoint.parent.parent:
        raise ValueError('Recorded command must belong to the selected parent segment')
    peak = cfg['peak_learning_rate']
    parent_cfg = yaml.safe_load((checkpoint / 'run_config.yaml').read_text())
    reference_cfg = yaml.safe_load((reference / 'run_config.yaml').read_text())
    for label, config in (('parent', parent_cfg), ('final reference', reference_cfg)):
        if config['optimizer']['lr'] != peak:
            raise ValueError(f'{label} checkpoint learning rate differs from requested baseline')
    common = _load_torch_dict(checkpoint / 'common.pt') or _load_distributed_common_state(checkpoint)
    if common['opt_param_scheduler']['max_lr'] != peak:
        raise ValueError('Saved parent scheduler learning rate differs from requested baseline')
    return {'trajectory': str(trajectory), 'peak_learning_rate': peak,
            'final_reference': str(reference), 'parent_and_reference_lr_match': True,
            'saved_scheduler_lr_matches': True}


def archive(repo, revision, dest):
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile() as stream:
        subprocess.run(['git', '-C', str(repo), 'archive', revision], stdout=stream, check=True)
        stream.seek(0)
        with tarfile.open(fileobj=stream) as tar:
            tar.extractall(dest, filter='data')


def prepare(config):
    repo = find_repo_root()
    cfg = read(config)
    schedule(cfg)
    root = repo / cfg['output_root']
    if root.exists():
        raise ValueError(f'Refusing to overwrite existing package: {root}')
    audit = audit_parent(cfg, repo)
    for key in ('manifest', 'tokenizer'):
        if sha(repo / cfg[key]) != cfg[key + '_sha256']:
            raise ValueError(f'{key} hash mismatch')
    root.mkdir(parents=True)
    source = root / 'source'
    source.mkdir()
    for folder in ('src', 'configs'):
        shutil.copytree(repo / folder, source / folder, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    bridge = source / 'external/Megatron-Bridge'
    archive(repo / 'external/Megatron-Bridge', cfg['bridge_commit'], bridge)
    archive(repo / 'external/Megatron-Bridge/3rdparty/Megatron-LM', cfg['mcore_commit'], bridge / '3rdparty/Megatron-LM')
    (source / 'outputs').symlink_to(repo / 'outputs', target_is_directory=True)
    write(root / 'parent_audit.json', audit)
    cmd = command(cfg, repo, source, root)
    bundle = {'schema': cfg['schema'], 'config': cfg, 'repo': str(repo), 'root': str(root),
              'source': str(source), 'command': cmd,
              'prepared_at': dt.datetime.now(dt.timezone.utc).isoformat(),
              'git_commit': subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
              'source_hashes': {str(p): sha(p) for p in source.rglob('*') if p.is_file() and not p.is_symlink()},
              'input_hashes': {str(repo / cfg[k]): sha(repo / cfg[k]) for k in
                               ('manifest','tokenizer','source_log','source_command','historical_endpoint_accounting','base_profile')}}
    checkpoint = Path(audit['checkpoint_path'])
    bundle['parent_files'] = {str(p): p.stat().st_size for p in checkpoint.rglob('*') if p.is_file()}
    if not bundle['parent_files'] or any(size <= 0 for size in bundle['parent_files'].values()):
        raise ValueError('Missing/empty checkpoint files')
    for name in ('common.pt', 'train_state.pt', 'run_config.yaml', '.metadata', 'metadata.json'):
        path = checkpoint / name
        if path.is_file():
            bundle['input_hashes'][str(path)] = sha(path)
    for relative in cfg.get('accounting_sources', []):
        path = repo / relative
        bundle['input_hashes'][str(path)] = sha(path)
    if cfg.get('baseline_reference_checkpoint'):
        path = repo / cfg['baseline_reference_checkpoint'] / 'run_config.yaml'
        bundle['input_hashes'][str(path)] = sha(path)
    e = cfg['executor']
    env = dict(cfg['runtime_env'], PYTHONPATH=f'{source}/src:{source}',
               PROOF_PIPELINE_REPO_ROOT=str(source), PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', SLURM_EXPORT_ENV='ALL')
    lines = ['#!/usr/bin/env bash', 'set -euo pipefail', 'set +u',
             f'source {shlex.quote(e["module_init"])}', 'module purge',
             'module load ' + shlex.join(e['modules']),
             f'source {shlex.quote(e["conda_base"] + "/etc/profile.d/conda.sh")}',
             'conda activate ' + shlex.quote(e['conda_env']), 'set -u']
    lines += ['export ' + key + '=' + shlex.quote(value) for key, value in env.items()]
    lines += ['cd ' + shlex.quote(str(source)), 'exec ' + shlex.join([
        cfg['python'], '-m', MODULE, 'run', '--bundle', str(root / 'bundle.json')])]
    script = root / 'run.sh'
    script.write_text('\n'.join(lines) + '\n')
    script.chmod(0o755)
    bundle['source_hashes'][str(script)] = sha(script)
    bundle_path = root / 'bundle.json'
    write(bundle_path, bundle)
    (root / 'bundle.sha256').write_text(sha(bundle_path) + '\n')
    verify(bundle_path)
    print(root)


def verify(path):
    path = Path(path).resolve()
    if sha(path) != path.with_name('bundle.sha256').read_text().strip():
        raise ValueError('Bundle changed')
    b = read(path)
    schedule(b['config'])
    for group in ('source_hashes', 'input_hashes'):
        for p, expected in b[group].items():
            if sha(p) != expected:
                raise ValueError(f'Changed input/source: {p}')
    for p, size in b['parent_files'].items():
        if Path(p).stat().st_size != size:
            raise ValueError(f'Changed parent shard: {p}')
    audit = audit_parent(b['config'], Path(b['repo']))
    write(path.with_name('verified_parent_audit.json'), audit)
    return b


def submission_command(b):
    e, root = b['config']['executor'], Path(b['root'])
    return [e['slurm_bin'] + '/sbatch', '--parsable', '--job-name=' + b['config']['id'],
            '--partition=' + e['partition'], '--gres=' + e['gres'], '--nodes=2',
            '--ntasks-per-node=1', '--cpus-per-task=' + str(e['cpus_per_task']),
            '--mem=' + e['mem'], '--time=' + e['time'], '--account=' + e['account'],
            '--export=ALL', '--output=' + str(root / 'slurm-%j.log'), str(root / 'run.sh')]


def validate_cpu(path):
    """Materialize the sealed wrapper and replay the real saved scheduler on CPU."""
    import ast
    import sys
    from types import SimpleNamespace
    from unittest.mock import patch
    from multilingual_megatron.pipeline.backends.megatron_bridge import run_megatron_bridge_training as runner

    b = verify(path)
    source, root, repo = Path(b['source']), Path(b['root']), Path(b['repo'])
    if not Path(runner.__file__).resolve().is_relative_to(source):
        raise ValueError('Run validation with PYTHONPATH set to the sealed source/src')
    cfg, dry = b['config'], root / 'cpu_dry_run'
    if dry.exists():
        raise ValueError('CPU validation already exists; preserve its original receipt')
    cmd = list(b['command'])
    cmd[cmd.index('--output-dir') + 1] = str(dry)
    cmd = ['checkpoint.save=' + str(dry / 'checkpoints') if x.startswith('checkpoint.save=') else x for x in cmd]

    class LaunchIntercepted(BaseException):
        pass

    def intercept(*args, **kwargs):
        raise LaunchIntercepted()

    # Intercept all subprocess launches, including srun; no allocation is used.
    with patch.object(sys, 'argv', ['runner'] + cmd[3:]), patch.dict(os.environ, {
        'PROOF_PIPELINE_REPO_ROOT': str(source), 'MASTER_ADDR': 'cpu-dry-run.invalid', 'MASTER_PORT': '29500',
    }), patch.object(runner, '_run_cuda_preflight', return_value=None), patch.object(runner.subprocess, 'run', side_effect=intercept):
        try:
            runner.main()
        except LaunchIntercepted:
            pass
        else:
            raise ValueError('Expected GPU launch interception')
    materialized = read(dry / 'bridge_command.json')['cmd']
    p, e = cfg['parent'], cfg['endpoint']
    checkpoint = repo / p['root'] / f"iter_{p['step']:07d}"
    expected = ['--expected-resume-step', '--expected-resume-consumed-samples',
                'train.train_iters=269634', f"train.exit_interval={e['step']}",
                'checkpoint.load_optim=true', 'checkpoint.load_rng=true',
                'checkpoint.load=' + str(checkpoint), 'checkpoint.ckpt_step=null']
    expected += [k + '=' + v for k, v in schedule(cfg).items()]
    if any(x not in materialized for x in expected):
        raise ValueError('Materialized continuation command failed validation')
    old = read((repo / cfg['source_command']).with_name('bridge_overrides.json'))
    new = read(dry / 'bridge_overrides.json')
    if {k: v for k, v in old.items() if k != 'dataset.path_to_cache'} != {
        k: v for k, v in new.items() if k != 'dataset.path_to_cache'
    }:
        raise ValueError('Data blend changed')
    scheduler_path = source / 'external/Megatron-Bridge/3rdparty/Megatron-LM/megatron/core/optimizer_param_scheduler.py'
    tree = ast.parse(scheduler_path.read_text())
    # Replace only the distributed logging import; execute the actual scheduler.
    tree.body = [n for n in tree.body if not (isinstance(n, ast.ImportFrom) and n.module == 'megatron.core.utils')]
    namespace = {'log_single_rank': lambda *args, **kwargs: None}
    exec(compile(tree, str(scheduler_path), 'exec'), namespace)
    peak = cfg.get('peak_learning_rate', .0002)
    optimizer = SimpleNamespace(param_groups=[{}])
    scheduler = namespace['OptimizerParamScheduler'](optimizer=optimizer, init_lr=0., max_lr=peak,
        min_lr=0., lr_warmup_steps=496*128, lr_decay_steps=e['samples'], lr_decay_style='WSD',
        start_wd=.1, end_wd=.1, wd_incr_steps=269634*128, wd_incr_style='constant',
        use_checkpoint_opt_param_scheduler=False, override_opt_param_scheduler=True,
        wsd_decay_steps=e['samples']-e['cooldown_start_samples'], lr_wsd_decay_style='linear')
    common = _load_torch_dict(checkpoint / 'common.pt') or _load_distributed_common_state(checkpoint)
    scheduler.load_state_dict(common['opt_param_scheduler'])
    if scheduler.num_steps != p['samples'] or abs(optimizer.param_groups[0]['lr'] - peak) > 1e-15:
        raise ValueError('Saved scheduler failed resume continuity')
    checks = []
    for samples, expected_lr in [(p['samples'], peak), (e['cooldown_start_samples'], peak),
                                ((e['samples']+e['cooldown_start_samples'])//2, peak/2), (e['samples'], 0.)]:
        scheduler.num_steps = samples
        lr = scheduler.get_lr({})
        if abs(lr - expected_lr) > 1e-15:
            raise ValueError('LR boundary check failed')
        checks.append({'samples': samples, 'lr': lr})
    receipt = {'status': 'passed', 'gpu_execution': False, 'real_parent_scheduler_loaded': True,
               'data_blend_matches_original': True, 'original_train_iters_preserved': 269634,
               'resume_guard_materialized': True, 'scheduler_checks': checks,
               'bundle_sha256': sha(path)}
    write(root / 'cpu_validation.json', receipt)
    print(json.dumps(receipt, indent=2))


def run(path):
    b = verify(path)
    if not os.environ.get('SLURM_JOB_ID') or int(os.environ.get('SLURM_NNODES', '0')) != 2:
        raise ValueError('Requires a two-node Slurm allocation')
    root = Path(b['root'])
    if (root / 'train').exists():
        raise ValueError('Refusing to overwrite prior training; recovery needs an audited package')
    e = b['config']['executor']
    nodes = subprocess.check_output([e['slurm_bin'] + '/scontrol', 'show', 'hostnames', os.environ['SLURM_JOB_NODELIST']], text=True).split()
    if len(nodes) != 2:
        raise ValueError('Expected exactly two nodes')
    receipt = {'job_id': os.environ['SLURM_JOB_ID'], 'allocated_nodes': nodes,
               'chosen_nodes': nodes, 'gpus': 8, 'started_at': dt.datetime.now(dt.timezone.utc).isoformat()}
    write(root / 'start_receipt.json', receipt)
    print(json.dumps(receipt), flush=True)
    result = subprocess.run(b['command'], cwd=b['source'])
    write(root / 'completion.json', {'returncode': result.returncode,
          'ended_at': dt.datetime.now(dt.timezone.utc).isoformat()})
    if result.returncode:
        raise SystemExit(result.returncode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'validate', 'plan', 'submit', 'run'])
    parser.add_argument('--config')
    parser.add_argument('--bundle')
    args = parser.parse_args()
    if args.action == 'prepare':
        if not args.config:
            parser.error('prepare requires --config')
        prepare(Path(args.config))
        return
    if not args.bundle:
        parser.error('action requires --bundle')
    if args.action == 'validate':
        validate_cpu(args.bundle)
        return
    if args.action == 'run':
        run(args.bundle)
        return
    b = verify(args.bundle)
    cmd = submission_command(b)
    if args.action == 'plan':
        print(shlex.join(cmd))
        return
    if os.environ.get('SLURM_JOB_ID'):
        raise ValueError('Submit from the login host, never a nested allocation')
    root = Path(b['root'])
    # Retain the intent on all failures, including ambiguous scheduler responses.
    with (root / 'submission_intent.json').open('x') as stream:
        json.dump({'command': cmd, 'at': dt.datetime.now(dt.timezone.utc).isoformat()}, stream)
    result = subprocess.run(cmd, text=True, capture_output=True)
    write(root / 'submission_receipt.json', {'returncode': result.returncode,
          'stdout': result.stdout, 'stderr': result.stderr})
    result.check_returncode()
    print(result.stdout.strip())


if __name__ == '__main__':
    main()
