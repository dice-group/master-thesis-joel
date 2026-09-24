"""Audit candidate benchmark language overlap from frozen public inventories.

This is a CPU-only metadata audit, not a benchmark runner. Pass the directory
containing the pinned Hugging Face API responses and XCOMPS GitHub tree.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

from result_analysis.stage1_multilingual_pressure.derive import (
    load_release_table,
    sha256_file,
)


SHORT_CODES = {
    "ar": "arb_Arab", "ca": "cat_Latn", "de": "deu_Latn",
    "el": "ell_Grek", "en": "eng_Latn", "es": "spa_Latn",
    "fa": "fas_Arab", "fr": "fra_Latn", "he": "heb_Hebr",
    "hi": "hin_Deva", "hu": "hun_Latn", "it": "ita_Latn",
    "ja": "jpn_Jpan", "jap": "jpn_Jpan", "jp": "jpn_Jpan",
    "ko": "kor_Hang", "nl": "nld_Latn", "pl": "pol_Latn",
    "pt": "por_Latn", "ru": "rus_Cyrl", "sw": "swh_Latn",
    "tr": "tur_Latn", "uk": "ukr_Cyrl", "ur": "urd_Arab",
    "vi": "vie_Latn", "zh": "cmn_Hani",
}
ALIASES = {
    "cmn_Hans": "cmn_Hani", "zho_Hans": "cmn_Hani",
    "est_Latn": "ekk_Latn", "pes_Arab": "fas_Arab",
    "tgl_Latn": "fil_Latn", "grn_Latn": "gug_Latn",
}
PROVISIONAL = {"yue_Hant": "yue_Hani", "zho_Hant": "cmn_Hani"}
ISO_ALIASES = {"est": "ekk", "lav": "lvs"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--existing-analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    trained = load_release_table(
        args.root, "validation_language", ["language_count", "language", "metric_role"]
    ).query("metric_role == 'trained'")
    inventories = {
        int(k): set(group.language) for k, group in trained.groupby("language_count")
    }
    assert {k: len(v) for k, v in inventories.items()} == {1: 1, 12: 12, 50: 50, 200: 200}
    assert inventories[12] <= inventories[50] <= inventories[200]
    membership_path = args.existing_analysis / "language_membership.csv"
    verification = json.loads((args.existing_analysis / "verification.json").read_text())
    assert sha256_file(membership_path) == verification["outputs"]["language_membership"]["sha256"]
    membership = pd.read_csv(membership_path)
    existing = set(membership.loc[membership.trained_at_K200, "corpus_language"])
    assert len(existing) == 103 and existing <= inventories[200]
    by_iso = defaultdict(list)
    for language in sorted(inventories[200]):
        by_iso[language.split("_")[0]].append(language)
    rows, revisions = [], {}

    def add(benchmark: str, code: str, mode: str) -> None:
        target, policy = "", "unmatched"
        if code == "default" or code.endswith(".zip"):
            policy = "excluded duplicate/default or nonlanguage metadata entry"
        elif mode == "short":
            target = SHORT_CODES[code]
            policy = "declared language-code mapping; script/variety preflight required"
        elif mode == "iso":
            mapped = ISO_ALIASES.get(code, code)
            matches = by_iso[mapped]
            if len(matches) == 1:
                target = matches[0]
                policy = "ISO language match; script preflight required"
                if mapped != code:
                    policy = "declared standard-language alias; script preflight required"
            elif len(matches) > 1:
                policy = "unresolved multiple corpus scripts"
        else:
            parts = code.split("_")
            normalized = parts[0].lower() + "_" + parts[1].title()
            if normalized in inventories[200]:
                target, policy = normalized, "language-script match"
            elif normalized in ALIASES:
                target, policy = ALIASES[normalized], "declared language/script alias"
            elif normalized in PROVISIONAL:
                policy = "provisional script alias excluded from primary coverage"
            if len(parts) > 2 and target:
                policy += "; regional variants collapsed for corpus coverage only"
        if target and target not in inventories[200]:
            target = ""
            policy = "not in sealed K200 training inventory"
        rows.append({
            "benchmark": benchmark, "dataset_code": code,
            "corpus_language": target, "mapping_policy": policy,
            **{f"in_K{k}": target in inventories[k] for k in (12, 50, 200)},
            "new_vs_current_suite": bool(target and target not in existing),
        })

    for key, mode in (
        ("multiblimp", "iso"), ("global_piqa_parallel", "script"),
        ("global_piqa_nonparallel", "script"), ("sib200", "script"),
        ("xcsr", "short"), ("xwinograd", "short"),
        ("lambada", "short"), ("lambada_stablelm", "short"),
    ):
        metadata = json.loads((args.sources / f"{key}_api.json").read_text())
        revisions[key] = {"repo": metadata["id"], "revision": metadata["sha"]}
        for config in metadata["cardData"]["configs"]:
            code = config["config_name"]
            benchmark = key
            if key == "xcsr":
                family, code = code.rsplit("-", 1)
                benchmark = family.lower().replace("-", "_")
            add(benchmark, code, mode)
    tree = json.loads((args.sources / "xcomps_tree.json").read_text())
    revisions["xcomps"] = {"repo": "LinyangHe/XCOMPS", "revision": tree["sha"]}
    for entry in tree["tree"]:
        path = Path(entry["path"])
        if path.parent == Path("data") and path.name.startswith("comps_") and path.suffix == ".json":
            add("xcomps", path.stem.removeprefix("comps_"), "short")
    flores = args.root / "external/lm-evaluation-harness/lm_eval/tasks/flores_en_perplexity/flores200_codes.tsv"
    for row in csv.DictReader(flores.open(), delimiter="\t"):
        add("flores200_external_loss", row["FLORES-200 code"], "script")
    frame = pd.DataFrame(rows).sort_values(["benchmark", "dataset_code"])
    frame.to_csv(args.output / "language_mapping.csv", index=False)
    coverage, sets = [], {}
    for benchmark, group in frame.groupby("benchmark"):
        languages = set(group.corpus_language) - {""}
        sets[benchmark] = languages
        coverage.append({
            "benchmark": benchmark,
            **{f"K{k}": len(languages & inventories[k]) for k in (12, 50, 200)},
            "new_vs_current_suite": len(languages - existing),
            "current_plus_candidate": len(languages | existing),
        })
    summary = pd.DataFrame(coverage)
    summary.to_csv(args.output / "coverage_summary.csv", index=False)
    (args.output / "training_languages.json").write_text(json.dumps(
        {k: sorted(v) for k, v in inventories.items()}, indent=2) + "\n")
    samples = []
    for receipt in json.loads((args.sources / "sample_receipts.json").read_text()):
        relative = "samples/" + receipt["path"].split("/samples/", 1)[1]
        path = args.sources / relative
        assert sha256_file(path) == receipt["sha256"]
        sample = {**receipt, "path": relative}
        data = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, sep="\t")
        sample["rows"] = len(data)
        if "answerKey" in data:
            sample["missing_answer_keys"] = int(data.answerKey.fillna("").eq("").sum())
        if "category" in data:
            sample["category_counts"] = {str(k): int(v) for k, v in data.category.value_counts().items()}
        samples.append(sample)
    pair_union = sets["multiblimp"] | sets["xcomps"]
    result = {
        "scope": "Candidate inventory overlap and representative-file checks; no model evaluation",
        "revisions": revisions, "aliases": ALIASES, "short_code_mappings": SHORT_CODES,
        "iso_aliases": ISO_ALIASES, "excluded_provisional_aliases": PROVISIONAL,
        "existing_suite_K200_languages": len(existing),
        "multiblimp_plus_xcomps": {f"K{k}": len(pair_union & inventories[k]) for k in (12, 50, 200)},
        "new_languages_by_candidate": {k: sorted(v - existing) for k, v in sets.items()},
        "sample_checks": samples,
        "source_sha256": {str(p.relative_to(args.sources)): sha256_file(p)
                          for p in sorted(args.sources.rglob("*")) if p.is_file()},
        "existing_membership_sha256": sha256_file(membership_path),
        "flores_inventory_sha256": sha256_file(flores),
        "script_sha256": sha256_file(Path(__file__)),
        "outputs_sha256": {name: sha256_file(args.output / name) for name in
                           ("language_mapping.csv", "coverage_summary.csv", "training_languages.json")},
    }
    (args.output / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(summary.to_string(index=False))
    print("MultiBLiMP + XCOMPS:", result["multiblimp_plus_xcomps"])
    print("Representative data files verified:", len(samples))


if __name__ == "__main__":
    main()
