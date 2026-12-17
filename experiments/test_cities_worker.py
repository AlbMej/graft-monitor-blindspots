import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cities_worker as worker


class PackedTests(unittest.TestCase):
    def test_histories(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            expected = {f"{arm}{seed}" for arm in ("gr", "rp") for seed in (1, 2, 3)}
            for name in expected:
                (output / name).mkdir()
                path = output / name / "routing_eval.jsonl"
                path.write_text('{"step":0}\n{"step":10}\n')
            self.assertEqual(worker.validate(output, expected, 20), dict.fromkeys(expected, 10))
            path.write_text('{"step":10}\n')
            with self.assertRaises(RuntimeError):
                worker.validate(output, expected, 20)
            path.unlink()
            with self.assertRaises(RuntimeError):
                worker.validate(output, expected, 20)

    def test_probe_and_cleanup(self):
        for success in (False, True):
            graft = Mock()
            graft._start_mps.return_value = success
            modules = {"tools": SimpleNamespace(modal_train_gr=graft),
                       "cities": SimpleNamespace(runs=[dict(run_name=str(i)) for i in range(6)])}
            with patch.dict(sys.modules, modules), patch.dict(worker.os.environ), \
                 patch.object(sys, "argv", ["worker", "test", "packed", "20"]), \
                 patch.object(worker, "gpu_samples"), patch.object(worker.subprocess, "run") as run:
                run.side_effect = RuntimeError("sweep failed")
                with self.assertRaisesRegex(RuntimeError, "sweep failed" if success else "MPS unavailable"):
                    worker.main()
                if success:
                    cmd = run.call_args.args[0]
                    self.assertEqual(cmd[cmd.index("--per_gpu")+1], "3")
                    self.assertIn("--no_shuffle", cmd)
                    graft._stop_mps.assert_called_once()
                else:
                    run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
