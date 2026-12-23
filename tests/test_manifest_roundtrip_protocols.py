import tempfile
import unittest
from dataclasses import replace

from msawf.data import (
    build_synthetic_five_tab_corpus,
    fingerprint_records,
    generate_five_splits,
    load_manifest,
    save_content_addressed_manifest,
)
from protocol_fixtures import make_pair_records, make_record, make_single_tab_records


class ProtocolManifestRoundTripTests(unittest.TestCase):
    def test_synthetic_manifest_round_trip(self) -> None:
        records = make_single_tab_records(
            class_count=5, traces_per_class=1, length=4
        )
        fingerprint = fingerprint_records(records)
        corpus = build_synthetic_five_tab_corpus(
            records,
            tuple(range(5)),
            base_seed=18,
            dataset_fingerprint=fingerprint,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = save_content_addressed_manifest(corpus.manifest, directory)
            loaded = load_manifest(path, expected_digest=corpus.manifest.digest)
        self.assertEqual(loaded, corpus.manifest)

    def test_generated_target_manifest_round_trip(self) -> None:
        records = tuple(
            replace(r, sampling_group_id=r.trace_id.rsplit("-", 1)[0])
            for r in make_pair_records(class_count=6, replicas_per_pair=3)
        )
        query = (make_record("held-out", (1, 2), num_classes=6),)
        fingerprint = fingerprint_records(records)
        generated = generate_five_splits(
            records,
            tuple(range(6)),
            k=1,
            dataset_fingerprint=fingerprint,
            query_records=query,
        ).splits[0]
        self.assertEqual(len(generated.manifest.entries), 16)
        self.assertEqual(generated.selection.query_trace_ids, ("held-out",))
        self.assertEqual(len({e.sampling_group_id for e in generated.manifest.entries
                              if e.role == "support"}), 15)
        with tempfile.TemporaryDirectory() as directory:
            path = save_content_addressed_manifest(generated.manifest, directory)
            loaded = load_manifest(path, expected_digest=generated.manifest.digest)
        self.assertEqual(loaded, generated.manifest)


if __name__ == "__main__":
    unittest.main()
