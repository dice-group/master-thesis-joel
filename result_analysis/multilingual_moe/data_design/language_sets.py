"""Composition of the nested language sets and of the two alternative 12-language sets.

Outputs: pie charts of families and scripts (K=12, 50, 200), set sizes, and the sampling
shares of the languages shared by the compact and diverse sets.

    conda run -n bridge-train env PYTHONPATH=src:. python -m result_analysis.multilingual_moe.data_design.language_sets
"""
import math

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from result_analysis.multilingual_moe.data import language_names, language_set, languages, stage1
from result_analysis.multilingual_moe.plotting import save_figure
from result_analysis.multilingual_moe.reporting import Numbers

# Twenty languages lack a family label in the corpus metadata; filled from Glottolog/Ethnologue.
FAMILY_FILL = {
    "bam_Latn": "Niger-Congo", "fas_Arab": "Indo-European", "fil_Latn": "Austronesian",
    "gug_Latn": "Tupian", "hau_Latn": "Afro-Asiatic", "cmn_Hani": "Sino-Tibetan",
    "lvs_Latn": "Indo-European", "azj_Latn": "Turkic", "yue_Hani": "Sino-Tibetan",
    "hyw_Armn": "Indo-European", "gmh_Latn": "Indo-European", "cnh_Latn": "Sino-Tibetan",
    "anp_Deva": "Indo-European", "kiu_Latn": "Indo-European", "hac_Arab": "Indo-European",
    "uzs_Arab": "Turkic", "wuu_Hani": "Sino-Tibetan", "cfm_Latn": "Sino-Tibetan",
    "rmn_Latn": "Indo-European", "kaa_Cyrl": "Turkic",
}
FAMILIES = ["Indo-European", "Austronesian", "Turkic", "Afro-Asiatic", "Niger-Congo", "Sino-Tibetan"]
SCRIPTS = {"Latn": "Latin", "Cyrl": "Cyrillic", "Arab": "Arabic", "Deva": "Devanagari"}
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
OTHER = "#b9b7ae"


def grouped_languages():
    """All 200 languages with a family group and a script group (rare ones as "Other")."""
    table = languages().reset_index()
    table["family"] = table.family.fillna(table.language.map(FAMILY_FILL))
    assert table.family.notna().all()
    table["family_group"] = table.family.where(table.family.isin(FAMILIES), "Other")
    table["script_group"] = table.production_script.map(SCRIPTS).fillna("Other")
    return table


def pie_figure(table):
    rows = [("Language family", "family_group", FAMILIES + ["Other"], COLORS + [OTHER]),
            ("Script", "script_group", list(SCRIPTS.values()) + ["Other"], COLORS[:4] + [OTHER])]
    with plt.rc_context({"font.size": 8, "font.family": "sans-serif"}):
        fig, axes = plt.subplots(2, 3, figsize=(6.3, 3.9))
        for r, (title, column, categories, colors) in enumerate(rows):
            for c, k in enumerate((12, 50, 200)):
                ax = axes[r, c]
                counts = table[table[f"in_k{k}"]][column].value_counts().reindex(categories, fill_value=0)
                counts = counts[counts > 0]
                wedges, _ = ax.pie(counts.values, colors=[colors[categories.index(x)] for x in counts.index],
                                   startangle=90, counterclock=False, wedgeprops={"edgecolor": "white", "linewidth": 1.2})
                for wedge, value in zip(wedges, counts.values):
                    share = value / counts.sum()
                    if share >= .035:                    # label all but the thinnest wedges
                        angle = math.radians((wedge.theta1 + wedge.theta2) / 2)
                        radius = .68 if share >= .07 else .8
                        ax.text(radius * math.cos(angle), radius * math.sin(angle), str(value),
                                ha="center", va="center", fontsize=7.5, color="#0b0b0b")
                ax.set_aspect("equal")
                if r == 0:
                    ax.set_title(f"$K={k}$ ({counts.sum()} languages)", fontsize=9)
            handles = [Patch(facecolor=color, edgecolor="none", label=name) for name, color in zip(categories, colors)]
            axes[r, 2].legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, .5), frameon=False,
                              title=title, title_fontsize=8.5, fontsize=7.5, alignment="left")
        fig.subplots_adjust(left=.01, right=.76, top=.92, bottom=.02, wspace=.05, hspace=.02)
        save_figure(fig, "ch6_language_sets_pies.pdf")


def alternative_sets(numbers):
    """Sampling shares of the compact and diverse 12-language sets."""
    rows = stage1("language_composition").query("metric_role == 'trained' and arm in ('compact', 'diverse')")
    shares = (rows.D_t / rows.D_total).groupby([rows.arm, rows.language]).mean().unstack("arm")
    shared = shares.dropna()
    numbers.add("Languages shared by the compact and diverse sets", len(shared), "7")
    numbers.add("Shared languages", ", ".join(sorted(language_names(shared.index))), "")
    numbers.add("Max. share difference of shared languages (pp)", 100 * (shared.compact - shared.diverse).abs().max(), "< 0.5")
    for arm in ("compact", "diverse"):
        only = shares[arm].dropna().index.difference(shared.index)
        numbers.add(f"Only in the {arm} set", ", ".join(sorted(language_names(only))), "")


def main():
    numbers = Numbers("language_sets")
    table = grouped_languages()
    pie_figure(table)
    k12, k50, k200 = (set(language_set(k)) for k in (12, 50, 200))
    assert k12 < k50 < k200 and language_set(1) == ["eng_Latn"]
    numbers.add("Languages added to the K=50 set for K=200", len(k200 - k50), "150")
    numbers.add("Additional languages of a K=12 language at K=200", len(k200 - k12), "188")
    for k in (12, 50, 200):
        members = table[table[f"in_k{k}"]]
        numbers.add(f"K={k}: Indo-European / Latin-script languages",
                    f"{(members.family_group == 'Indo-European').sum()} / {(members.script_group == 'Latin').sum()}", "pie chart")
    alternative_sets(numbers)
    numbers.save()


if __name__ == "__main__":
    main()
