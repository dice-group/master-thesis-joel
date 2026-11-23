"""Matched-token checkpoint selection and read-only reuse of corrected results."""
from __future__ import annotations

from pathlib import Path

from .campaign import identity, load_campaign, read, verify, write
from .recovery import _without_output


def validate_horizon(model, horizon):
    if (model['nominal_tokens'] != horizon['nominal_tokens']
            or model['tokens_seen'] != horizon['actual_tokens']
            or model['checkpoint_step'] != horizon['checkpoint_step']):
        raise ValueError(f"matched training horizon drift: {model['id']}")


def select_horizon_models(models, horizon):
    """Select cooled endpoints, including dense controls, from resolved readouts."""
    selected = [m for m in models if m['nominal_tokens'] == horizon['nominal_tokens']]
    if len(selected) != 82 or sum(m['experts'] == 1 for m in selected) != 22:
        raise ValueError('matched horizon requires 60 sparse checkpoints and 22 dense controls')
    for model in selected:
        validate_horizon(model, horizon)
        verify({'path': model['training_manifest'], 'sha256': model['training_manifest_sha256']})
        metadata = read(model['training_manifest'])['metadata']
        segments = metadata['segments']
        if (metadata['plan_role'] != 'branch'
                or metadata['branch_target_tokens'] != horizon['nominal_tokens']
                or metadata['expected_tokens'] != horizon['actual_tokens']
                or metadata['final_checkpoint_step'] != horizon['checkpoint_step']
                or segments[0]['actual_start_tokens'] != horizon['cooldown_start_tokens']
                or segments[-1]['actual_end_tokens'] != horizon['actual_tokens']
                or metadata['seq_length'] != 2048 or metadata['global_batch_size'] != 128):
            raise ValueError(f"selected checkpoint is not the declared cooled endpoint: {model['id']}")
    return selected


def _cell(model):
    return tuple(model[k] for k in ('ladder', 'experts', 'languages', 'seed'))


def _same_checkpoint(model, previous):
    keys = ('trajectory_id', 'readout_id', 'nominal_tokens', 'tokens_seen', 'checkpoint_step',
            'training_manifest', 'training_manifest_sha256', 'evaluation_manifest',
            'evaluation_manifest_sha256', 'evaluation_spec', 'evaluation_spec_sha256')
    return all(model[k] == previous[k] for k in keys)


def reuse_task(task, previous):
    """Bind a previous corrected evaluation only for the identical checkpoint."""
    candidates = [t for t in previous['tasks'] if t['kind'] == 'production'
                  and _cell(t['model']) == _cell(task['model'])
                  and _same_checkpoint(task['model'], t['model'])]
    if not candidates:
        return
    if len(candidates) != 1:
        raise ValueError('ambiguous corrected checkpoint reuse')
    old = candidates[0]
    result_path = Path(previous['root'])/'results'/f"{old['id']}.json"
    result = read(result_path)
    entry = old['specs'][str(result['attempt'])]['corrected']
    verify(entry)
    if (_without_output(task['source_spec']) != _without_output(read(entry['path']))
            or task['gpus'] != old['gpus'] or task['languages'] != old['languages']):
        raise ValueError('corrected reuse changed checkpoint execution or language coverage')
    task['reused_from'] = {'campaign': identity(Path(previous['root'])/'campaign.json'),
                           'task_id': old['id'], 'result': identity(result_path)}
    task['specs'] = {'1': {'corrected': entry}}
    verify_reused_task(task, previous)


def verify_reused_task(task, campaign):
    """Revalidate the old receipt and all language evidence without writing there."""
    from .execution import validate_attempt

    reuse = task['reused_from']
    verify(reuse['campaign'])
    previous = load_campaign(Path(reuse['campaign']['path']).parent)
    old = next(t for t in previous['tasks'] if t['id'] == reuse['task_id'])
    if (old['kind'] != 'production' or _cell(task['model']) != _cell(old['model'])
            or not _same_checkpoint(task['model'], old['model'])):
        raise ValueError('corrected reuse is not the identical checkpoint')
    verify(reuse['result'])
    result = read(reuse['result']['path'])
    if result['status'] != 'complete' or result['task_id'] != old['id']:
        raise ValueError('corrected reuse result is incomplete or belongs to another task')
    verify(result['receipt'])
    receipt = read(result['receipt']['path'])
    if (receipt['status'] != 'complete' or receipt['task_id'] != old['id']
            or receipt['attempt'] != result['attempt']):
        raise ValueError('corrected reuse receipt disagrees with selected result')
    checked = validate_attempt(previous, old, result['attempt'])
    if checked['manifests'] != result['manifests']:
        raise ValueError('corrected reuse manifests differ from the verified attempt')
    expected = {'1': {'corrected': old['specs'][str(result['attempt'])]['corrected']}}
    if task['specs'] != expected:
        raise ValueError('corrected reuse specification drift')
    return validate_attempt(campaign, task, 1)


def materialize_reuse(campaign, task_id):
    """CPU job: create a new receipt pointing to verified, immutable old artifacts."""
    from .execution import complete_task
    from .recovery import require_controls

    root = Path(campaign['root'])
    task = next(t for t in campaign['tasks'] if t['id'] == task_id)
    require_controls(campaign)
    receipt = verify_reused_task(task, campaign)
    receipt.update(reused_from=task['reused_from'], gpu_hours=0., model_evaluation_performed=False)
    path = root/'attempts'/task_id/'1/receipt.json'
    if path.exists():
        if read(path) != receipt:
            raise ValueError('existing reuse receipt differs')
    else:
        write(path, receipt)
    complete_task(campaign, task_id)


def verify_matched_execution(tasks):
    """Preserve original execution, checking matching K/seed settings explicitly."""
    groups = {}
    for task in tasks:
        model = task['model']
        verify({'path': model['evaluation_spec'], 'sha256': model['evaluation_spec_sha256']})
        original = read(model['evaluation_spec'])
        if task['kind'] == 'production':
            if task['languages'] != original['trained_languages']:
                raise ValueError('matched panel lost trained-language coverage')
            condition = (task['gpus'], original['eval_micro_batch_size'], original['model_recipe'])
            key = (model['ladder'], model['experts'])
            if key in groups and groups[key] != condition:
                raise ValueError(f'unmatched evaluation settings across K/seeds: {key}')
            groups[key] = condition
        for variants in task['specs'].values():
            for variant, entry in variants.items():
                verify(entry)
                expected = dict(original, required_languages=task['languages'],
                                trained_languages=task['languages'],
                                routing_diagnostics={'enabled': variant != 'baseline',
                                                     'extra_padding_batches': int(variant == 'extra_padding')},
                                require_moe_routing_diagnostics=variant != 'baseline')
                if _without_output(read(entry['path'])) != _without_output(expected):
                    raise ValueError(f"matched campaign changed historical execution: {task['id']}/{variant}")
    reused = [t for t in tasks if 'reused_from' in t]
    if len(reused) != 12 or any(t['model']['ladder'] != 'A' for t in reused):
        raise ValueError('matched campaign must reuse exactly the 12 corrected A endpoints')
