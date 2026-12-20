"""Tests using invented local fixtures. No frozen review text or identifiers."""

import unittest
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from cohort import AMBIGUOUS_ELLIPSIS_FLAG, prepare_real_records
from sentiment_benchmark import (
    MODELS,
    SEED,
    average_precision,
    budget_result,
    cross_validate,
    group_bootstrap,
    held_out_folds,
)


def fixture(index, **changes):
    critical = index % 2 == 0
    row = {
        "record_id": f"fictional-row-{index}",
        "record_role": "customer_text",
        "clean_text": f"Invented fixture {index}. " + ("Widget failed." if critical else "Widget worked."),
        "sentiment_4class": "campuran" if critical else "positif",
        "annotation_method": "assistant_manual_provisional",
        "label_status": "provisional",
        "rating_used_for_annotation": False,
        "review_text_complete": True,
        "main_domain_eligible": True,
        "quality_flags": [],
        "rating": 4 if critical else 5,
        "source": "fictional-platform",
        "source_identity_kind": "native_fictional",
        "source_review_id": f"fictional-source-{index}",
        "leakage_group": f"fictional-group-{index}",
        "venue_key": f"fictional-venue-{index % 5}",
    }
    return row | changes


class CohortTests(unittest.TestCase):
    def test_linkage_is_transitive_across_audit_text_and_native_identifier(self):
        records = [
            fixture(0, clean_text="Synthetic Example"),
            fixture(2, clean_text="synthetic  example"),
            fixture(4, source_review_id="fictional-source-2", leakage_group="shared"),
            fixture(6, leakage_group="shared"),
            fixture(8, source="different-platform", source_review_id="fictional-source-2"),
        ]
        kept, audit = prepare_real_records(records)
        self.assertEqual(audit["eligible_rows"], 5)
        group_ids = [row["ml_leakage_group"] for row in kept]
        self.assertEqual(len(set(group_ids[:4])), 1)
        self.assertNotEqual(group_ids[0], group_ids[4])

    def test_conflicting_duplicate_labels_raise(self):
        records = [fixture(0, clean_text="Same invented text"), fixture(1, clean_text="same invented text")]
        with self.assertRaisesRegex(ValueError, "Conflicting labels"):
            prepare_real_records(records)

    def test_exclusion_reasons_are_separate(self):
        records = [
            fixture(0),
            fixture(1, synthetic=True),
            fixture(2, training_eligible=False),
            fixture(3, quality_flags=[AMBIGUOUS_ELLIPSIS_FLAG]),
            fixture(4, review_text_complete=False),
            fixture(5, main_domain_eligible=False),
            fixture(6, label_status="pending_review"),
        ]
        kept, audit = prepare_real_records(records)
        self.assertEqual(len(kept), 1)
        self.assertEqual(audit["excluded"], {
            "not_real_customer_text": 1,
            "explicitly_ineligible_or_off_topic": 1,
            "potential_terminal_ellipsis_uncertainty": 1,
            "excerpt_or_incomplete": 1,
            "outside_verified_domain": 1,
            "pending_or_abstained": 1,
        })

    def test_star_derived_labels_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Rating-derived"):
            prepare_real_records([fixture(0, rating_used_for_annotation=True)])

    def test_holdout_removes_linked_training_bridge(self):
        venue = np.array(["V1", "V1", "V2", "V2", "V3"])
        groups = np.array(["g1", "g2", "g1", "g3", "g4"])
        result = {name: (train, test, bridges) for name, train, test, bridges in held_out_folds(venue, groups)}
        train, held, skipped = result["V1"]
        self.assertEqual(train.tolist(), [3, 4])
        self.assertEqual(held.tolist(), [0, 1])
        self.assertEqual(skipped, 1)


class MetricTests(unittest.TestCase):
    def test_noninterpolated_average_precision_with_tie(self):
        y = np.array([1, 0, 1, 0])
        scores = np.array([1.0, 0.5, 0.5, 0.0])
        self.assertAlmostEqual(average_precision(y, scores), 5/6)

    def test_budget_reports_expected_minimum_and_maximum_yield(self):
        y = np.array([1, 0, 1, 0] + [0] * 36)
        scores = np.array([1.0, 0.5, 0.5, 0.5] + [0.0] * 36)
        result = budget_result(y, scores)
        self.assertEqual(result["reviews"], 2)
        self.assertEqual(result["boundary_tie_size"], 3)
        self.assertEqual(result["boundary_tie_critical_n"], 1)
        self.assertEqual(result["minimum_complaint_bearing_found"], 1)
        self.assertEqual(result["maximum_complaint_bearing_found"], 2)
        self.assertAlmostEqual(result["expected_complaint_bearing_found"], 4/3)

    def test_fixed_prediction_cluster_bootstrap_is_seeded_and_paired(self):
        y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
        groups = np.repeat(np.arange(4), 2)
        scores = {model: y.astype(float) for model in MODELS}
        with patch("sentiment_benchmark.BOOTSTRAP_DRAWS", 40):
            result = group_bootstrap(y, groups, scores)
            self.assertEqual(result, group_bootstrap(y, groups, scores))
        self.assertEqual(result["usable_draws"], 40)
        self.assertEqual(result["word_char_minus_inverse_stars_ap_percentile_95"], [0, 0])

    def test_grouped_scoring_is_finite_and_uses_each_heldout_row_once(self):
        rows, _ = prepare_real_records([fixture(index) for index in range(40)])
        texts = np.array([row["clean_text"] for row in rows])
        y = np.array([row["sentiment_4class"] == "campuran" for row in rows], dtype=int)
        stars = np.array([row["rating"] for row in rows])
        groups = np.array([row["ml_leakage_group"] for row in rows])
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        folds = [(f"fixture-{i}", train, test, 0)
                 for i, (train, test) in enumerate(splitter.split(texts, y, groups))]
        predictions, summaries = cross_validate(folds, texts, y, groups, stars)
        self.assertEqual(sum(item["test_n"] for item in summaries), len(rows))
        self.assertTrue(all(np.isfinite(scores).all() for scores in predictions.values()))


if __name__ == "__main__":
    unittest.main()
