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
