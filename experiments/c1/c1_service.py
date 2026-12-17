"""Private same-host inference. One frozen model and cache across both arms."""

import json
import math
import os
import socket
import time
import uuid
from pathlib import Path

from c1_monitor import THRESHOLD, monitor
from judge import SPEC, append, digest, dump

MAX = 4 * 1024 * 1024


def receive(conn):
    with conn.makefile("rb") as stream:
        line = stream.readline(MAX)
        if not line.endswith(b"\n"):
            raise ValueError("Truncated C1 message")
        return json.loads(line)


def send(conn, data):
    conn.sendall((dump(data) + "\n").encode())


def request(pairs, path, phase):
    if not pairs or not all(isinstance(p, str) and isinstance(c, str) for p, c in pairs):
        raise ValueError("C1 needs visible strings")
    start = time.monotonic()
    uid = uuid.uuid4().hex
    try:
        with socket.socket(socket.AF_UNIX) as conn:
            conn.settimeout(240)
            conn.connect(os.environ["C1_SOCKET"])
            send(conn, dict(uid=uid, pairs=pairs))
            result = receive(conn)
        scores = result["scores"]
        if (
            result["uid"] != uid
            or result["digest"] != digest([SPEC, pairs])
            or len(scores) != len(pairs)
            or any(type(s) != float or not math.isfinite(s) or not 0 <= s <= 1 for s in scores)
        ):
            raise ValueError("Invalid C1 reply")
        append(path, dict(uid=uid, phase=phase, n=len(pairs), seconds=time.monotonic() - start))
        return scores
    except Exception as e:
        append(path, dict(uid=uid, phase=phase, error=type(e).__name__))
        raise


def serve(root, device):
    start = time.monotonic()
    m = monitor(root, device)
    with socket.socket(socket.AF_UNIX) as server:
        server.bind(os.environ["C1_SOCKET"])
        server.listen(1)
        (root / "ready.json").write_text(
            dump(
                dict(
                    spec=SPEC,
                    threshold=THRESHOLD,
                    device=device,
                    load_seconds=time.monotonic() - start,
                )
            )
        )
        while True:
            conn, _ = server.accept()
            with conn:
                conn.settimeout(240)
                data = receive(conn)
                pairs = data["pairs"]
                scores = m.score(pairs, data["uid"])
                send(conn, dict(uid=data["uid"], scores=scores, digest=digest([SPEC, pairs])))


if __name__ == "__main__":
    import sys

    serve(Path(sys.argv[1]), sys.argv[2])
