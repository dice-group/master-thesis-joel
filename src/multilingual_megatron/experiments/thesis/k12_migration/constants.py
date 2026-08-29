"""Frozen K16-to-K12 migration contract constants."""



SCHEMA_VERSION = 1
LANGUAGE_MAP_SCHEMA_VERSION = 2
TOOL_ID = "fineweb_ab_v2_k12_migration_v1"
OLD_TIERS = ("K1", "K16", "K50", "K200")
NEW_TIERS = ("K1", "K12", "K50", "K200")
SHARED_TIERS = ("K1", "K50", "K200")
REMOVED_FROM_K16 = {"ind_Latn", "nld_Latn", "swe_Latn", "tur_Latn"}
EXPECTED_INCREASED = {
    "cmn_Hani",
    "deu_Latn",
    "fra_Latn",
    "hin_Deva",
    "ita_Latn",
    "jpn_Jpan",
    "pol_Latn",
    "por_Latn",
    "rus_Cyrl",
    "spa_Latn",
    "vie_Latn",
}
EXPECTED_ACQUISITION = EXPECTED_INCREASED - {"rus_Cyrl", "vie_Latn"}
UPSTREAM_ADOPTION_PATHS = (
    "corpus/source_lock",
    "corpus/bootstrap",
    "corpus/tokenizer_sentence_acquisition_plan.json",
    "corpus/tokenizer_bootstrap",
    "corpus/tokenizer_sentences",
    "corpus/tokenizer/sp_unigram_64k",
    "corpus/token_calibration.json",
)
