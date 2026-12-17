"""Client-only dry check. No environment resolution or Modal app invocation."""

import json
from pathlib import Path
import tempfile

import modal_online as launch

print("Modal import", launch.modal.__version__)
assert launch.execute
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    manifest = Path("manifest.json")
    (root / "manifest.json").write_bytes(manifest.read_bytes())
    (root / "status.json").write_text(json.dumps({"status": "complete"}))
    (root / "lock.json").write_text("{}")
    for go in (False, True):
        (root / "result.json").write_text(
            json.dumps(dict(stage="calibrate", device="cuda", go=go, lock={}))
        )
        try:
            launch.check_prior("smoke", root, manifest)
        except ValueError:
            assert not go
        else:
            assert go


def check_pilot():
    """Exercise the real sequence with a fake worker and a local temporary volume."""
    from contextlib import redirect_stdout
    from io import StringIO
    from unittest.mock import Mock, patch

    assert launch.pilot
    cases = [
        ("ok", "complete", ["probe", "calibrate", "smoke"]),
        ("retry", "stopped", ["probe"]),
        ("no-go", "stopped", ["probe", "calibrate"]),
        ("error", "failed", ["probe", "calibrate"]),
        ("no-signal", "inconclusive", ["probe", "calibrate", "smoke"]),
    ]
    with tempfile.TemporaryDirectory() as tmp, patch.object(launch, "volume", Mock()):
        base = Path(tmp)
        for case, expected, order in cases:
            calls = []

            def stage(root, key, name, prior):
                assert key == name and prior == (calls[-1] if calls else "")
                calls.append(key)
                (root / name).mkdir()
                if key == "calibrate" and case == "error":
                    raise RuntimeError("worker error")
                result = dict(go=case != "no-go", signal_observed=case != "no-signal")
                if case == "retry":
                    result.update(reason="monitor retry")
                (root / name / "result.json").write_text(json.dumps(result))

            with patch.object(launch, "run_stage", stage), redirect_stdout(StringIO()):
                try:
                    launch.run_pilot(base, case)
                except RuntimeError:
                    assert case == "error"
            assert calls == order
            assert json.loads((base / case / "status.json").read_text())["status"] == expected
        for bad in ("ok", "../outside"):
            try:
                launch.run_pilot(base, bad)
            except (ValueError, FileExistsError):
                continue
            raise AssertionError("Invalid or duplicate ID accepted")


check_pilot()
print("Offline pilot sequence and stop conditions passed")
