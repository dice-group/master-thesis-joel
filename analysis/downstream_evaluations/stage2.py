"""Replay Stage 2 endpoint tables from checksum-bound collected summaries."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


def language_rows(summary, families):
    if summary.get('status') != 'complete' or summary.get('families') != len(families):
        raise ValueError('Incomplete benchmark summary')
    rows = {}
    for row in summary['language_metrics']:
        if row.get('group', 'all') != 'all':
            continue
        key = (row['benchmark'], row['language'])
        if key in rows:
            raise ValueError(f'Duplicate language metric: {key}')
        rows[key] = row
    if {key[0] for key in rows} != set(families):
        raise ValueError('Benchmark family membership differs')
    return rows


def compare(profile, inputs):
    """Return language-balanced tables, rejecting unmatched populations."""
    data, reference = {}, None
    families = profile['metrics']
    for endpoint, selections in profile['summaries'].items():
        if list(selections) != profile['models']:
            raise ValueError('Model membership/order differs')
        data[endpoint] = {}
        for model, selection in selections.items():
            raw = (inputs / selection['path']).read_bytes()
            if hashlib.sha256(raw).hexdigest() != selection['sha256']:
                raise ValueError(f'Summary checksum differs: {endpoint}/{model}')
            summary = json.loads(raw)
            if (summary['campaign_sha256'] != selection['campaign_sha256'] or
                    summary['model'] != selection['model_id']):
                raise ValueError('Summary campaign/model identity differs')
            rows = language_rows(summary, families)
            if reference is None:
                reference = rows
            if rows.keys() != reference.keys():
                raise ValueError('Language membership differs')
            for key, row in rows.items():
                if (row['samples'] != reference[key]['samples'] or
                        row.get('utf8_bytes') != reference[key].get('utf8_bytes')):
                    raise ValueError(f'Sample/byte population differs: {key}')
            data[endpoint][model] = rows
    tables = {}
    for endpoint, models in data.items():
        table = []
        for family, metric in families.items():
            keys = sorted(key for key in reference if key[0] == family)
            record = dict(benchmark=family, metric=metric, languages=len(keys))
            for model, rows in models.items():
                values = [rows[key][metric] for key in keys]
                if not all(math.isfinite(v) for v in values):
                    raise ValueError(f'Nonfinite metric: {endpoint}/{model}/{family}')
                record[model] = mean(values) * (100 if metric.startswith('acc') else 1)
            table.append(record)
        tables[endpoint] = table
    return tables


def write_csv(path, rows):
    with path.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, required=True,
                        help='Root containing the relative paths in the checksum manifest')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    profile = json.loads(args.profile.read_text())
    if profile['schema'] != 'stage2_endpoint_comparison/v1':
        raise ValueError('Unsupported comparison profile')
    tables = compare(profile, args.inputs)
    # Preserve prior results: a replay always creates a fresh directory.
    args.output.mkdir(parents=True, exist_ok=False)
    for endpoint, rows in tables.items():
        write_csv(args.output / f'{endpoint}.csv', rows)
    composite = []
    for model in profile['models']:
        means = {endpoint: mean(row[model] for row in rows
                                if row['benchmark'] in profile['composite_families'])
                 for endpoint, rows in tables.items()}
        composite.append(dict(model=model, budget_six_task_percent=means['cooled_budget'],
                              final_six_task_percent=means['final_tokens'],
                              change_percentage_points=means['final_tokens']-means['cooled_budget']))
    write_csv(args.output / 'six_task_composite.csv', composite)
    provenance = dict(profile_sha256=hashlib.sha256(args.profile.read_bytes()).hexdigest(),
                      inputs=str(args.inputs.resolve()), summaries=profile['summaries'])
    (args.output / 'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    print(f'Wrote both endpoint tables and six-task composite to {args.output}')


if __name__ == '__main__':
    main()
