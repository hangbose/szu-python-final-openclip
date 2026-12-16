import json
import unittest

import numpy as np

from full_gallery.retrieval_metrics import _duplicate_columns, evaluate


def reference_metrics(scores):
    ranks = []
    for i, row in enumerate(scores):
        order = sorted(range(len(row)), key=lambda j: -float(row[j]))
        ranks.append(1 + order.index(i))
    metrics = {f"R@{k}": sum(r <= k for r in ranks) / len(ranks) for k in (1, 5, 10)}
    metrics["mean_rank"] = sum(ranks) / len(ranks)
    metrics["median_rank"] = float(np.median(ranks))
    return metrics


class RetrievalMetricsTests(unittest.TestCase):
    def test_repeated_candidates_retain_all_ids_and_the_first_row_wins(self):
        x = np.array([[1, 0], [0, 1], [1, 0], [1, 0]], dtype=np.float32)
        self.assertEqual(_duplicate_columns(x), [(2, 0), (3, 0)])
        y = np.array([[1, 0], [0, 1], [0.8, 0.6], [0.6, 0.8]], dtype=np.float32)
        expected = reference_metrics(y.astype(float) @ x.astype(float).T)
        for size in (1, 2, 3, 4):
            self.assertEqual(evaluate(x, y, size)['text_to_image'], expected)

    def test_asymmetric_scores_match_complete_sort_in_both_directions(self):
        rng = np.random.default_rng(483)
        images = rng.integers(-2, 3, size=(17, 6)).astype(np.float32)
        texts = rng.integers(-3, 3, size=(17, 6)).astype(np.float32)
        scores = images @ texts.T
        expected = {
            "candidates": 17,
            "image_to_text": reference_metrics(scores),
            "text_to_image": reference_metrics(scores.T),
        }
        self.assertNotEqual(expected["image_to_text"], expected["text_to_image"])
        for size in (1, 3, 17, 256):
            with self.subTest(size=size):
                result = evaluate(images, texts, size)
                self.assertEqual(json.loads(json.dumps(result)), expected)

    def test_all_scores_tie_across_block_boundaries(self):
        embeddings = np.ones((12, 1), dtype=np.float32)
        result = evaluate(embeddings, embeddings, block_size=5)
        expected = {"R@1": 1 / 12, "R@5": 5 / 12, "R@10": 10 / 12,
                    "mean_rank": 6.5, "median_rank": 6.5}
        self.assertEqual(result["image_to_text"], expected)
        self.assertEqual(result["text_to_image"], expected)

    def test_single_pair(self):
        embeddings = np.ones((1, 1), dtype=np.float32)
        result = evaluate(embeddings, embeddings)
        self.assertEqual(result["image_to_text"],
                         dict.fromkeys(("R@1", "R@5", "R@10", "mean_rank", "median_rank"), 1.0))
        self.assertEqual(result["text_to_image"], result["image_to_text"])

    def test_invalid_inputs(self):
        valid = np.ones((2, 3), dtype=np.float32)
        for invalid in (valid.T, valid[1:], valid[0], valid.astype(np.float64)):
            with self.subTest(shape=invalid.shape, dtype=invalid.dtype):
                with self.assertRaises((TypeError, ValueError)):
                    evaluate(valid, invalid)
        for shape in ((0, 3), (2, 0)):
            empty = np.empty(shape, dtype=np.float32)
            with self.assertRaises(ValueError):
                evaluate(empty, empty)
        for value in (np.nan, np.inf):
            invalid = valid.copy()
            invalid[-1, -1] = value
            for images, texts in ((valid, invalid), (invalid, valid)):
                with self.assertRaises(ValueError):
                    evaluate(images, texts)
        for size in (0, -1, 2.5, True):
            with self.assertRaises((ValueError, TypeError)):
                evaluate(valid, valid, size)


if __name__ == "__main__":
    unittest.main()
