"""Register an idempotent Slurm DAG from the login host, then release its root."""
from __future__ import annotations

import fcntl
import getpass
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from multilingual_megatron.pipeline.executor import SlurmExecutor
from .campaign import read, sha, write

MODULE = 'multilingual_megatron.experiments.thesis.stage1_routing_repair'


def build_graph(campaign):
    nodes = [{'id':'seal','action':'seal','task':None,'attempt':None,'dependencies':[]}]
    def task_nodes(task, prerequisite):
        attempts = []
        for attempt in range(1,4):
            key = f"{task['id']}.a{attempt}"
            deps = [('afterok',prerequisite)]
            if attempts:
                # AND: if any preceding attempt succeeds, every later retry is
                # invalidated and cancelled by Slurm's kill-on-invalid-dep.
                deps += [('afternotok',p) for p in attempts]
            nodes.append({'id':key,'action':'run','task':task['id'],'attempt':attempt,'dependencies':deps})
            attempts.append(key)
        gate = f"{task['id']}.complete"
        nodes.append({'id':gate,'action':'complete','task':task['id'],'attempt':None,'dependencies':[('afterany',p) for p in attempts]})
        return gate
    by_id = {t['id']:t for t in campaign['tasks']}
    gate_b = task_nodes(by_id['pilot_b'],'seal')
    gate_c = task_nodes(by_id['pilot_c'],'seal')
    gate_d = task_nodes(by_id['pilot_d'],'seal')
    nodes.append({'id':'pilots','action':'pilots','task':None,'attempt':None,
        'dependencies':[('afterany',p) for p in (gate_b,gate_c,gate_d)]})
    gates = [task_nodes(task,'pilots') for task in campaign['tasks'] if task['kind']=='production']
    nodes.append({'id':'collect','action':'collect','task':None,'attempt':None,
        'dependencies':[('afterany',p) for p in gates+['pilots']]})
    return nodes


def dependency_text(node, jobs):
    groups = {}
    for kind, key in node['dependencies']:
        groups.setdefault(kind,[]).append(str(jobs[key]['job_id']))
    return ','.join(kind+':'+':'.join(ids) for kind,ids in groups.items()) or None


def executor_for(campaign,node):
    runtime = campaign['runtime']
    gpu = node['action']=='run'
    settings = dict(runtime['resources']['h100' if gpu else 'cpu'])
    flags = list(settings.pop('extra_sbatch_flags',[]))
    settings['time_limit'] = settings.pop('time')
    if gpu:
        task = next(t for t in campaign['tasks'] if t['id']==node['task'])
        settings['gres'] = f"gpu:h100:{task['gpus']}"
        settings['cpus_per_task'] = 64 if task['gpus']==4 else 32
        settings['mem'] = '256G' if task['model']['ladder']=='D' and task['gpus']>1 else '128G'
        minutes = task['time_minutes']
        settings['time_limit'] = f'{minutes//60:02d}:{minutes%60:02d}:00'
    else:
        settings['cpus_per_task'] = 8
        settings['mem'] = '64G'
    flags += [f"--account={runtime['account']}",f"--qos={runtime['qos']}",
        '--no-requeue','--kill-on-invalid-dep=yes']
    if node['id']=='seal':
        flags.append('--hold')
    return SlurmExecutor(**settings,extra_sbatch_flags=flags)


def recover_intent(comment, journal):
    """Recover a submit/receipt interruption without submitting a duplicate job."""
    user = getpass.getuser()
    queue = subprocess.check_output(['squeue','-h','-u',user,'-o','%i|%k'],text=True,timeout=30)
    accounting = subprocess.check_output(['sacct','-n','-X','-P','-u',user,'-S',journal['created_date'],
        '--format=JobIDRaw,Comment%200'],text=True,timeout=30)
    matches = set()
    for line in (queue+'\n'+accounting).splitlines():
        fields = line.strip().split('|')
        if len(fields)>1 and fields[1].strip()==comment:
            matches.add(fields[0].strip())
    if len(matches)>1:
        raise ValueError(f'duplicate scheduler identity: {comment}: {matches}')
    if matches:
        return matches.pop()
    # The absence of a receipt immediately after an ambiguous sbatch is not
    # sufficient evidence that no job exists. Require explicit recovery later.
    raise ValueError(f'unresolved submission intent {comment}; no duplicate submitted; inspect scheduler/log receipts')


def submit(campaign, *, dry_run=False):
    if os.environ.get('SLURM_JOB_ID'):
        raise ValueError('submit from the login host; nested sbatch is forbidden')
    root = Path(campaign['root'])
    graph = build_graph(campaign)
    write(root/'submission_plan.json',{'nodes':graph,'node_count':len(graph),
        'policy':'all eligible; production after all three pilots; at most three attempts; no automatic scientific retries'})
    if dry_run:
        return {'status':'dry_run','nodes':len(graph)}
    with (root/'submission.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path = root/'submission.json'
        journal = read(path) if path.exists() else {'created_date':datetime.now(timezone.utc).strftime('%Y-%m-%d'),
            'campaign_sha256':sha(root/'campaign.json'),'jobs':{},'released':False}
        if journal['campaign_sha256'] != sha(root/'campaign.json'):
            raise ValueError('submission belongs to a different campaign')
        prefix = journal['campaign_sha256'][:10]
        for index,node in enumerate(graph):
            key = node['id']
            previous = journal['jobs'].get(key)
            if previous and previous.get('job_id'):
                continue
            comment = f'rr2.{prefix}.{index}'
            if previous:
                previous['job_id'] = recover_intent(comment,journal)
                write(path,journal)
                continue
            journal['jobs'][key] = {'comment':comment,'state':'submitting'}
            write(path,journal)
            executor = executor_for(campaign,node)
            executor.extra_sbatch_flags.append(f'--comment={comment}')
            env = dict(campaign['runtime']['environment'])
            source = root/'source'
            env.update(PROOF_PIPELINE_REPO_ROOT=str(source),PYTHONPATH=f'{source}/src:{source}',
                LD_LIBRARY_PATH=str(Path(campaign['runtime']['python']).parent.parent/'lib'))
            command = [campaign['runtime']['python'],'-m',MODULE,node['action'],'--campaign',str(root)]
            if node['task']:
                command += ['--task',node['task']]
            if node['attempt']:
                command += ['--attempt',str(node['attempt'])]
            log_dir = root/'logs'/'attempts'/key
            job_id = executor.submit(command,env,False,log_dir/'submission.log',
                dependency=dependency_text(node,journal['jobs']),job_name=f'rr2_{prefix}_{index}',
                script_dir=log_dir,slurm_output=log_dir/'slurm.log')
            journal['jobs'][key].update(job_id=job_id,state='submitted')
            write(path,journal)
        if not journal['released']:
            root_id = journal['jobs']['seal']['job_id']
            state = subprocess.check_output(['scontrol','show','job',str(root_id)],text=True,timeout=30)
            if 'JobHeldUser' in state or 'JobHeldAdmin' in state:
                subprocess.run(['scontrol','release',str(root_id)],check=True,timeout=30)
            journal['released'] = True
            write(path,journal)
        return journal


def status(campaign):
    root = Path(campaign['root'])
    journal = read(root/'submission.json')
    ids = ','.join(str(j['job_id']) for j in journal['jobs'].values() if j.get('job_id'))
    result = subprocess.check_output(['sacct','-n','-X','-P','-j',ids,
        '--format=JobIDRaw,JobName%60,State,ElapsedRaw,AllocTRES%100,ExitCode'],text=True,timeout=30)
    (root/'scheduler_status.psv').write_text(result)
    return result
