import unittest

import torch

from multilingual_megatron.models.engram import hashing as eh

EOD = 0
SPEC = eh.HashSpec(orders=(2, 3), heads=4, rows_per_head=10007, vocab_size=1000, eod_token_id=EOD)


class EngramHashingTest(unittest.TestCase):
    def setUp(self):
        self.scripts = torch.zeros(1000, dtype=torch.long)
        self.scripts[500:] = 1

    def test_primes_are_distinct_and_coprime_with_vocab(self):
        for primes in SPEC.primes().values():
            self.assertEqual(len(set(primes)), 4)
            for p in primes:
                self.assertTrue(eh.is_prime(p))
                self.assertNotEqual(1000 % p, 0)

    def test_same_ngram_same_rows_anywhere_and_reset_at_eod(self):
        tokens = torch.tensor([[5, 6, 7, EOD, 6, 7, 8, 5, 6, 7]])
        out = eh.hash_ngrams(tokens, SPEC, self.scripts)
        rows2, valid2 = out[2]
        rows3, valid3 = out[3]
        self.assertEqual(valid2.tolist()[0], [False, True, True, True, False, True, True, True, True, True])
        self.assertEqual(valid3.tolist()[0], [False, False, True, True, False, False, True, True, True, True])
        self.assertTrue(torch.equal(rows2[0, 2], rows2[0, 5]))  # (6, 7) at t=2 and t=5
        self.assertTrue(torch.equal(rows3[0, 2], rows3[0, 9]))  # (5, 6, 7)
        self.assertTrue(torch.all(rows2[0, 4] == 0))  # first token of a document reads row 0, masked

    def test_deterministic_and_order_sensitive(self):
        a = eh.hash_ngrams(torch.tensor([[1, 2, 3, 4]]), SPEC, self.scripts)[2][0]
        b = eh.hash_ngrams(torch.tensor([[1, 2, 3, 4]]), SPEC, self.scripts)[2][0]
        c = eh.hash_ngrams(torch.tensor([[2, 1, 4, 3]]), SPEC, self.scripts)[2][0]
        self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.equal(a[0, 1], c[0, 1]))

    def test_script_namespace_changes_rows(self):
        flat = torch.zeros(1000, dtype=torch.long)
        tokens = torch.tensor([[1, 600]])
        with_ns = eh.hash_ngrams(tokens, SPEC, self.scripts)[2][0]
        without = eh.hash_ngrams(tokens, SPEC, flat)[2][0]
        self.assertFalse(torch.equal(with_ns[0, 1], without[0, 1]))

    def test_rows_spread_uniformly(self):
        torch.manual_seed(0)
        tokens = torch.randint(1, 1000, (64, 512))
        rows, valid = eh.hash_ngrams(tokens, SPEC, self.scripts)[2]
        counts = torch.bincount(rows[..., 0][valid], minlength=SPEC.primes()[2][0]).float()
        # Poisson-like spread: coefficient of variation near 1/sqrt(mean).
        mean = counts.mean()
        self.assertLess(abs(counts.std() / mean - 1 / mean.sqrt()) / (1 / mean.sqrt()), 0.15)

    def test_token_scripts(self):
        vocab = ["<s>", "the", " ना", "мир", "42", "日本"]
        table, names = eh.token_scripts(lambda i: vocab[i], len(vocab))
        self.assertEqual(names[table[1]], "Latin")
        self.assertEqual(names[table[2]], "Devanagari")
        self.assertEqual(names[table[3]], "Cyrillic")
        self.assertEqual(table[4].item(), 0)
        self.assertEqual(names[table[5]], "Han")


if __name__ == "__main__":
    unittest.main()
