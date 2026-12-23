import unittest
from collections import Counter
from dataclasses import replace

from msawf.data import (
    InfeasibleKShotError,
    KShotProtocolError,
    fingerprint_records,
    select_multilabel_kshot,
)
from protocol_fixtures import make_pair_records, make_record


class MultiLabelKShotProtocolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.records = make_pair_records(class_count=6, replicas_per_pair=3)
        self.fingerprint = fingerprint_records(self.records)

    def select(self, k=2, **kwargs):
        return select_multilabel_kshot(
            self.records,
            tuple(range(6)),
            k=k,
            seed=1234,
            split_id="split-test",
            dataset_fingerprint=self.fingerprint,
            **kwargs,
        )

    def test_coverage_statistics_and_disjointness(self) -> None:
        query = (make_record("held-out", (0, 2), num_classes=6),)
        result = self.select(query_records=query)
        self.assertEqual(result.query_trace_ids, ("held-out",))
        coverage = dict(result.statistics.per_class_coverage)
        self.assertEqual(coverage, {i: 10 for i in range(6)})
        self.assertEqual(result.statistics.min_coverage, min(coverage.values()))
        self.assertEqual(result.statistics.max_coverage, max(coverage.values()))
        self.assertEqual(
            result.statistics.mean_coverage,
            sum(coverage.values()) / len(coverage),
        )
        self.assertEqual(result.statistics.support_record_count, len(result.support))
        self.assertEqual(result.statistics.query_record_count, len(result.query))
        self.assertFalse(set(result.support_trace_ids) & set(result.query_trace_ids))
        self.assertFalse(
            {record.root_provenance_id for record in result.support}
            & {record.root_provenance_id for record in result.query}
        )

    def test_selection_is_deterministic_under_input_reordering(self) -> None:
        first = self.select()
        second = select_multilabel_kshot(
            tuple(reversed(self.records)),
            tuple(range(6)),
            k=2,
            seed=1234,
            split_id="split-test",
            dataset_fingerprint=self.fingerprint,
        )
        self.assertEqual(first.support_trace_ids, second.support_trace_ids)
        self.assertEqual(first.statistics, second.statistics)

    def test_exact_group_budget_and_nested_subsets(self) -> None:
        previous = set()
        for k in (1, 2, 3):
            result = self.select(k)
            current = set(result.support_trace_ids)
            self.assertTrue(previous < current)
            self.assertEqual(len(current), 15 * k)
            counts = Counter(record.active_label_indices for record in result.support)
            self.assertEqual(set(counts.values()), {k})
            self.assertFalse(result.query)
            previous = current

    def test_two_ordered_groups_with_the_same_website_pair_remain_separate(self) -> None:
        records = tuple(
            replace(make_record(f"{group}-{i}", (0, 1), num_classes=100),
                    sampling_group_id=group)
            for group in ("A-B", "B-A") for i in range(3)
        )
        result = select_multilabel_kshot(
            records, tuple(range(100)), k=2, seed=18, split_id="split-0",
            dataset_fingerprint=fingerprint_records(records), expected_group_count=2,
        )
        self.assertEqual(Counter(r.sampling_group_id for r in result.support),
                         {"A-B": 2, "B-A": 2})
        self.assertEqual(result.statistics.min_coverage, 0)
        stripped = tuple(replace(r, sampling_group_id=None) for r in records)
        self.assertNotEqual(fingerprint_records(stripped), fingerprint_records(records))
        with self.assertRaisesRegex(KShotProtocolError, "sampling_group_id"):
            select_multilabel_kshot(
                stripped, tuple(range(100)), k=2, seed=18, split_id="split-0",
                dataset_fingerprint=fingerprint_records(stripped),
            )

    def test_query_must_be_disjoint_from_even_unselected_candidates(self) -> None:
        selected = self.select(1).support_trace_ids
        unused = next(r for r in self.records if r.trace_id not in selected)
        with self.assertRaisesRegex(KShotProtocolError, "overlaps"):
            self.select(1, query_records=(replace(unused, trace_id="other-id"),))

    def test_missing_group_cannot_silently_reduce_budget(self) -> None:
        with self.assertRaisesRegex(KShotProtocolError, "expected 16"):
            self.select(expected_group_count=16)

    def test_infeasible_k_lists_insufficient_groups(self) -> None:
        records = (
            make_record("only-zero", (0,), num_classes=2),
            make_record("only-one", (1,), num_classes=2),
        )
        with self.assertRaises(InfeasibleKShotError) as context:
            select_multilabel_kshot(
                records,
                (0, 1),
                k=2,
                seed=18,
                split_id="split-test",
                dataset_fingerprint=fingerprint_records(records),
            )
        self.assertEqual(context.exception.insufficient_groups, (("labels:0", 1), ("labels:1", 1)))


if __name__ == "__main__":
    unittest.main()
