import unittest
from unittest import mock
from collections import Counter

from multilingual_megatron.experiments.stage3 import parity_bpe as pb
from multilingual_megatron.experiments.stage3 import tokenizer_p1 as tp

EN = "the cat sat on the mat and the dog sat on the log " * 20
FI = "kissa istui matolla ja koira istui tukilla talossa " * 3


def _counts(language, text, premium=1.0):
    pre = tp.pre_tokenizer()
    words = Counter(piece for piece, _ in pre.pre_tokenize_str(text))
    return pb.LanguageCounts(language, dict(words), len(text.encode()), premium)


class ParityBpeTest(unittest.TestCase):
    def test_exported_tokenizer_reproduces_training_segmentation(self):
        langs = [_counts("eng_Latn", EN), _counts("fin_Latn", FI)]
        for num_global in (40, 10):
            result = pb.train(langs, 40, num_global=num_global)
            tok = tp.build_tokenizer(result.merges, ["<|endoftext|>"])
            for lang, text in (("eng_Latn", EN), ("fin_Latn", FI)):
                self.assertEqual(len(tok.encode(text, add_special_tokens=False).ids), result.final_tokens[lang])
            self.assertEqual(tok.decode(tok.encode(FI).ids), FI)

    def test_parity_mode_serves_the_worst_compressed_language(self):
        langs = [_counts("eng_Latn", EN), _counts("fin_Latn", FI)]
        classical = pb.train(langs, 30, num_global=30)
        parity = pb.train(langs, 30, num_global=0)
        self.assertEqual(set(classical.selected_language), {-1})
        self.assertGreater(parity.selected_language.count(1), 0)

        def cost(r, lang):
            return r.final_tokens[lang.language] / lang.utf8_bytes

        gap = lambda r: abs(cost(r, langs[0]) - cost(r, langs[1]))
        self.assertLess(gap(parity), gap(classical))

    def test_premium_shifts_merges_toward_the_language(self):
        langs = [_counts("eng_Latn", EN), _counts("fin_Latn", FI, premium=3.0)]
        base = pb.train([_counts("eng_Latn", EN), _counts("fin_Latn", FI)], 20, num_global=0)
        boosted = pb.train(langs, 20, num_global=0)
        self.assertGreater(boosted.selected_language.count(1), base.selected_language.count(1))

    def test_overlapping_pair_counts(self):
        langs = [pb.LanguageCounts("x", {"aaaa": 5, "aaa": 3}, 29)]
        result = pb.train(langs, 1, num_global=1)
        self.assertEqual(result.merges, [("a", "a")])
        tok = tp.build_tokenizer(result.merges, [])
        self.assertEqual(result.final_tokens["x"], 5 * 2 + 3 * 2)
        self.assertEqual(len(tok.encode("aaa", add_special_tokens=False).ids), 2)

    def test_core_matches_reference(self):
        import random

        rng = random.Random(0)
        alphabet = "abcdeéßक्ष "
        langs = [_counts("eng_Latn", EN), _counts("fin_Latn", FI, premium=1.4)]
        for i in range(3):
            text = "".join(rng.choice(alphabet) for _ in range(3000))
            langs.append(_counts(f"x{i}_Latn", text, premium=1 + i / 2))
        for num_global in (0, 60, 200):
            ref = pb.train_reference(langs, 200, num_global=num_global)
            core = pb.train(langs, 200, num_global=num_global)
            self.assertEqual(core.merges, ref.merges)
            self.assertEqual(core.selected_language, ref.selected_language)
            self.assertEqual(core.final_tokens, ref.final_tokens)
            self.assertEqual(core.stop_reason, ref.stop_reason)

    def test_gini(self):
        self.assertAlmostEqual(pb.gini([1, 1, 1]), 0.0)
        self.assertAlmostEqual(pb.gini([0, 0, 1]), 2 / 3)


class TokenizerP1Test(unittest.TestCase):
    def test_pre_tokenizer_keeps_marks_and_joiners_inside_words(self):
        pre = tp.pre_tokenizer()
        # Byte-level pieces: count words by decoding pieces back to text.
        dec = {v: k for k, v in pb._UNICODE_OF.items()}

        def words(text):
            return [bytes(dec[c] for c in p).decode() for p, _ in pre.pre_tokenize_str(text)]

        self.assertEqual(words("नमस्ते दुनिया"), ["नमस्ते", " दुनिया"])
        self.assertEqual(words("می‌خواهم"), ["می‌خواهم"])
        self.assertEqual(words("year 2024!"), ["year", " ", "2", "0", "2", "4", "!"])

    def test_bible_premium_rejects_misaligned_partial_bibles(self):
        # Regression: partial Bibles pairing one English verse with a whole
        # passage gave Latin-script premiums of 3-5x English.
        spec = {"min_verses": 20, "max_p90_p10_spread": 2.0}
        aligned = [("In the beginning was the word.", "Im Anfang war das Wort.")] * 30
        misaligned = [("He wept.", "Er weinte. " * k) for k in range(1, 31)]
        with mock.patch.object(tp, "_bible_pairs", return_value=aligned):
            self.assertAlmostEqual(tp._bible_premium(spec, "deu_Latn"), 23 / 30)
        with mock.patch.object(tp, "_bible_pairs", return_value=misaligned):
            self.assertIsNone(tp._bible_premium(spec, "deu_Latn"))
        with mock.patch.object(tp, "_bible_pairs", return_value=aligned[:10]):
            self.assertIsNone(tp._bible_premium(spec, "deu_Latn"))

    def test_sentencepiece_arm_round_trips_with_byte_fallback(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample = root / "out" / "sp_sample"
            sample.mkdir(parents=True)
            (sample / "x.txt").write_text((EN.strip() + "\n" + FI.strip() + "\n") * 50, encoding="utf-8")
            n_bytes = (sample / "x.txt").stat().st_size
            (sample / "manifest.json").write_text(
                '{"lines": 100, "utf8_bytes": %d, "languages": {"x": {"path": "%s"}}}' % (n_bytes, sample / "x.txt")
            )
            config = {
                "_repo_root": tmp,
                "output_root": "out",
                "tokenizer": {"vocab_size": 290, "special_tokens": ["<|endoftext|>", "<|pad|>", "<|bos|>", "<|eos|>"]},
                "arms": {
                    "sp": {
                        "type": "sentencepiece_unigram",
                        "character_coverage": 1.0,
                        "max_sentence_length": 4096,
                        "seed_sentencepiece_size": 10000,
                        "max_train_utf8_bytes": 10**9,
                    }
                },
            }
            with mock.patch.dict("os.environ", {"SLURM_CPUS_PER_TASK": "1"}):
                report = tp.train_arm(config, "sp")
            self.assertEqual(report["vocab_size"], 290)
            import sentencepiece as spm

            sp = spm.SentencePieceProcessor(model_file=str(root / "out" / "tokenizers" / "sp" / "tokenizer.model"))
            for text in ("kissa istui\nthe dog", "ዓለም नमस्ते 42"):
                self.assertEqual(sp.decode(sp.encode(text)), text)
            self.assertEqual(sp.id_to_piece(sp.eos_id()), "<|endoftext|>")

    def test_sample_budgets_water_fill(self):
        budgets = tp.sample_budgets({"a": 10**8, "b": 10**6, "c": 10**4}, {"a": 10**9, "b": 10**9, "c": 5}, 1000, 0.5)
        self.assertEqual(budgets["c"], 5)
        self.assertEqual(sum(budgets.values()), 999)
        self.assertGreater(budgets["a"], budgets["b"])


if __name__ == "__main__":
    unittest.main()
