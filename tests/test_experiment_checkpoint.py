import json
import tempfile
import unittest
from pathlib import Path

from src.experiment_checkpoint import QueryCheckpoint


class QueryCheckpointTest(unittest.TestCase):
    def test_rows_and_attack_texts_survive_restart(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.json"
            checkpoint = QueryCheckpoint(path, "matched-protocol")
            checkpoint.store_attacks(0, [["original attack"]])
            row = {"id": "sample", "output_poison": "A", "final_contexts": ["original context"]}
            checkpoint.store_rows(0, [row])

            resumed = QueryCheckpoint(path, "matched-protocol")

            self.assertEqual(resumed.rows(0), {"sample": row})
            self.assertEqual(resumed.attacks(0), [["original attack"]])
            self.assertEqual(resumed.rows(1), {})

    def test_protocol_changes_prevent_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.json"
            checkpoint = QueryCheckpoint(path, "old")
            checkpoint.store_rows(0, [{"id": "sample", "output_poison": "A"}])

            with self.assertRaisesRegex(ValueError, "protocol or input files changed"):
                QueryCheckpoint(path, "new")

    def test_empty_answer_is_not_saved_as_completed(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.json"
            checkpoint = QueryCheckpoint(path, "protocol")

            with self.assertRaisesRegex(ValueError, "Empty answers"):
                checkpoint.store_rows(0, [{"id": "sample", "output_poison": ""}])

            self.assertFalse(path.exists())

    def test_atomic_save_preserves_previous_result_on_serialization_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.json"
            checkpoint = QueryCheckpoint(path, "protocol")
            checkpoint.store_rows(0, [{"id": "sample", "output_poison": "A"}])
            previous = path.read_bytes()

            with self.assertRaises(TypeError):
                checkpoint.store_rows(0, [{"id": "other", "output_poison": "B", "invalid": object()}])

            self.assertEqual(path.read_bytes(), previous)
            self.assertEqual(json.loads(path.read_text())["records"]["0"]["sample"]["output_poison"], "A")
