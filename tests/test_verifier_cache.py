import json
import multiprocessing
import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import kickmix as km
import numpy as np

from vqcc_multi_agent.verifiers import _cache
from vqcc_multi_agent.verifiers.dfthcsos import verify as dfthcsos
from vqcc_multi_agent.verifiers.dqi import verify_submission_dqi as dqi
from vqcc_multi_agent.verifiers.invsqrt import verify_submission_invsqrt as invsqrt

ROOT = Path(__file__).resolve().parents[1]


class CacheTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory(dir=ROOT))
        self.enterContext(patch.dict(os.environ, HOME=folder, XDG_CACHE_HOME=folder))
        self.directory = Path(folder) / "vqcc-multi-agent/verifiers"

    def test_cache_location(self):
        self.assertIsNone(_cache.lookup("key"))
        self.assertFalse(self.directory.exists())
        _cache.store("key", {"status": "PASS"})
        self.assertTrue((self.directory / "key.json").is_file())
        fallback = Path.home() / ".cache/vqcc-multi-agent/verifiers"
        for index, value in enumerate((None, "", "relative")):
            if value is None:
                os.environ.pop("XDG_CACHE_HOME")
            else:
                os.environ["XDG_CACHE_HOME"] = value
            _cache.store(str(index), {"status": "PASS"})
            self.assertTrue((fallback / f"{index}.json").is_file())

    def test_concurrent_processes(self):
        def _write_and_read_cache():
            _cache.store("shared", {"status": "PASS"})
            assert _cache.lookup("shared") == {"status": "PASS"}

        ctx = multiprocessing.get_context("fork")
        processes = [ctx.Process(target=_write_and_read_cache) for _ in range(2)]
        for process in processes:
            process.start()
        for process in processes:
            process.join()
        self.assertEqual([proc.exitcode for proc in processes], [0, 0])
        self.assertEqual(_cache.lookup("shared"), {"status": "PASS"})
        self.assertEqual(
            list(self.directory.iterdir()), [self.directory / "shared.json"]
        )

    def test_storage_failures(self):
        result = {"status": "PASS"}
        _cache.store("key", result)
        path = self.directory / "key.json"
        with patch.object(os, "replace", side_effect=PermissionError):
            _cache.store("key", {"status": "PASS", "score": 1})
        self.assertEqual(_cache.lookup("key"), result)
        self.assertEqual(list(self.directory.iterdir()), [path])
        entry = json.loads(path.read_text())
        entry["result"]["score"] = 2
        path.write_text(json.dumps(entry))
        self.assertIsNone(_cache.lookup("key"))
        path.write_text("{")
        self.assertIsNone(_cache.lookup("key"))

    def test_key(self):
        values = np.array([1, 2])
        key = _cache.key("test", values, 1)
        self.assertIsNotNone(key)
        self.assertEqual(_cache.key("test", values.copy(), 1), key)
        self.assertNotEqual(_cache.key("test", values, 2), key)
        values[0] = 3
        self.assertNotEqual(_cache.key("test", values, 1), key)

    def test_result_cache(self):
        _cache.store("key", {"status": "FAIL"})
        self.assertFalse((self.directory / "key.json").exists())

        result = {"status": "PASS", "metrics": {"count": 1}}
        _cache.store("key", result)
        cached = _cache.lookup("key")
        assert isinstance(cached, dict)
        self.assertEqual(cached, result)
        cached["metrics"].clear()
        self.assertEqual(_cache.lookup("key"), result)

    def test_dfthcsos_cache(self):
        sample = ROOT / "docs/sample_submission/dfthcsos/submission.npz"
        circuits = [km.Circuit()]
        edges = dfthcsos.load_tree_edges(sample, circuits)
        with patch.object(dfthcsos, "load_reference", return_value={}):
            inputs = dfthcsos.load_inputs(sample)
        digest = dfthcsos.submission_sha256(circuits, sample, edges)
        evaluation = {
            "score": 1.0,
            "metrics": {
                "error_1": 0.0,
                "error_2": 0.0,
                "gap_in_domain": True,
                "lambda_eff": 1.0,
                "Lambda": 50.0,
                "E_gap": 4.0,
            },
            "resources": {"angles_qubits": 1, "toffoli": 1, "qubits": 1},
            "brot": 1,
            "batch_size": 1,
            "verified_shots": 1,
            "submission_sha256": digest,
        }
        with (
            patch.object(dfthcsos, "load_inputs", return_value=inputs),
            patch.object(dfthcsos, "_evaluate", return_value=evaluation) as evaluate,
        ):
            result = dfthcsos.verify(circuits, sample, edges)
            self.assertEqual(dfthcsos.verify(circuits, sample, edges), result)
            evaluate.assert_called_once()
            edges[0] = edges[0, ::-1]
            dfthcsos.verify(circuits, sample, edges)
            self.assertEqual(evaluate.call_count, 2)

    def test_dqi_cache(self):
        spec = dqi.ProblemSpecDQI(m=7, n=2, degree=3, r=3, num_shots=2048)
        builder = km.CircuitBuilder()
        for index in range(spec.n):
            builder.create_quantum_register(spec.degree, name=f"S{index}")
        for index in range(spec.m):
            builder.create_classical_register(spec.degree, name=f"E{index}")
        circuit = builder.finish_circuit()
        shots = (
            np.zeros((spec.num_shots, spec.n), dtype=np.uint16),
            np.zeros((spec.num_shots, spec.m), dtype=np.uint16),
            np.zeros(spec.num_shots, dtype=bool),
        )
        with patch.object(dqi, "_run_parallel", return_value=[(0, 0, 0, {})]) as run:
            result = dqi.verify(circuit, spec, shots=shots)
            self.assertEqual(dqi.verify(circuit, spec, shots=shots), result)
            run.assert_called_once()
            shots[0][0, 0] = 1
            dqi.verify(circuit, spec, shots=shots)
            self.assertEqual(run.call_count, 2)

    def test_invsqrt_cache(self):
        sample = ROOT / "docs/sample_submission/invsqrt.kmb"
        circuit = km.Circuit.from_file(str(sample), format="kmb")
        spec = replace(invsqrt.ProblemSpecInvSqrt.for_n_p(10), max_x=4)
        with patch.object(invsqrt, "_run_parallel", wraps=invsqrt._run_parallel) as run:
            result = invsqrt.verify(circuit, spec, seed=1)
            self.assertEqual(invsqrt.verify(circuit, spec, seed=1), result)
            run.assert_called_once()
            invsqrt.verify(circuit, spec, seed=2)
            self.assertEqual(run.call_count, 2)
