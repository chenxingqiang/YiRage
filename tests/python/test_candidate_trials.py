"""Dependency-free regressions for candidate selection and decode measurements."""
import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2] / "python/yirage"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


profile = load("trial", "kernel/_candidate_profile.py")
# The archive validator does not need a model or a native extension.
with patch.dict(sys.modules, {"trialpkg.hf_qwen_cpu_e2e": Mock(),
                              "trialpkg.qwen_decode_bench": Mock()}):
    archive = load("trialpkg.archive", "serving/decode_bench_archive.py")


class Trials(unittest.TestCase):
    def test_cuda_times_every_graph(self):
        cuda = Mock()
        cuda.Event.return_value.elapsed_time.side_effect = [10, 2, 6]
        graphs = [Mock() for _ in range(3)]
        best = (None, float("inf"))
        for graph in graphs:
            best = profile.update_best(best, graph, [], 1, 2, cuda=cuda)
        self.assertEqual(best, (graphs[1], 1))
        self.assertEqual([g.call_count for g in graphs], [3, 3, 3])

    def test_cpu_failure_at_every_iteration(self):
        best = (None, float("inf"))
        for count in range(4):
            graph = Mock(side_effect=[None] * count + [RuntimeError("incomplete")])
            self.assertIs(profile.update_best(best, graph, [], 1, 3), best)

    def test_cpu_success(self):
        with patch.object(profile.time, "perf_counter", side_effect=[0, 0.006]):
            self.assertEqual(profile.measure_candidate(Mock(), 1, 3), 2)

    def test_invalid_timing(self):
        cuda = Mock()
        for t in (float("nan"), float("inf"), 0, -1):
            cuda.Event.return_value.elapsed_time.return_value = t
            with self.assertRaises(ValueError):
                profile.measure_candidate(Mock(), 0, 1, cuda=cuda)

    def setUp(self):
        self.data = dict(serving_qwen_decode_bench=True, version="s31", model_id="test",
                         device="cpu", parity_ok=True, speedup_yirage_vs_native=0.5,
                         rows=[dict(name=name, mean_ms=t, iters=10, device="cpu")
                               for name, t in (("native_decode_step", 1),
                                               ("yirage_rf_decode_step", 2))])

    def test_archive_is_not_performance(self):
        self.assertFalse(archive.validate_serving_qwen_decode_bench_archive(self.data))
        self.assertTrue(archive.validate_decode_performance(self.data, 1))
        self.data["speedup_yirage_vs_native"] = 2
        self.assertTrue(archive.validate_decode_performance(self.data, 1))
        self.data["rows"][1]["mean_ms"] = 0.5
        self.assertFalse(archive.validate_decode_performance(self.data, 1.1))
        self.assertTrue(archive.validate_decode_performance(self.data, float("nan")))
        self.data["rows"][1]["device"] = "cuda"
        self.assertTrue(archive.validate_decode_performance(self.data, 1.1))

    def test_invalid_speedup(self):
        for v in (True, False, float("nan"), float("inf"), 0, -1):
            self.data["speedup_yirage_vs_native"] = v
            self.assertTrue(archive.validate_serving_qwen_decode_bench_archive(self.data))


if __name__ == "__main__":
    unittest.main()
