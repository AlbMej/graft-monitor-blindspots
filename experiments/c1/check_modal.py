"""Exercise the staged Modal client path locally. No remote calls."""

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import modal_c1 as app

source = Path.cwd()
assert Path(app.__file__).resolve().parent == source
data = (source.parent / "cities.jsonl").read_bytes()
manifest = json.loads((source / "manifest.json").read_text())
assert not (source / "data").exists()
assert {str(p.relative_to(source)) for p in source.rglob("*") if p.is_file()} == set(
    manifest["files"]
) | {"manifest.json"}
with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    (work / "manifest.json").write_text(json.dumps(dict(manifest, working_changes=False)))
    for path in manifest["files"]:
        dest = work / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(source / path)
    app.prepare(work, work / "runner", data)
    assert (work / "runner/data/cities.jsonl").read_bytes() == data
    try:
        app.prepare(work, work / "invalid", data + b"x")
    except ValueError:
        pass
    else:
        raise AssertionError("Tampered runtime data accepted")
with patch.object(app, "pilot") as fake, patch.object(app, "live_limit") as limit:
    if app.CONTINUE:
        limit.return_value = app.WORKER_LIMIT - 1
        try:
            app.submit("fake-local")
        except ValueError:
            pass
        else:
            raise AssertionError("Changed billing accepted")
        fake.spawn.assert_not_called()
    limit.return_value = app.WORKER_LIMIT
    for only in (False,) if app.CONTINUE else (True, False):
        fake.spawn.return_value.object_id = "offline"
        fake.spawn.return_value.get.return_value = "simulated"
        app.submit("fake-local", probe_only=only)
        fake.spawn.assert_called_with("fake-local", data, only)
print("Local Modal argument and manifest checks passed")
