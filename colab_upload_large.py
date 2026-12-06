#!/usr/bin/env python3
"""Upload an immutable file in bounded chunks and verify SHA-256 remotely."""

import argparse
import hashlib
import sys
import tempfile
import time
from pathlib import Path, PurePosixPath
from uuid import uuid4

from colab_safe_runner import (
    ContentsClient,
    get_fresh_session,
    requests,
    run_isolated_exec_subprocess,
)


def remote_exec(session: str, code: str, timeout: int) -> None:
    rc = run_isolated_exec_subprocess(session, code, timeout)
    if rc:
        raise RuntimeError(f"Remote staging did not complete (rc={rc})")


def upload(
    session: str, source: Path, target: PurePosixPath, finalize_timeout: int
) -> None:
    if not target.is_absolute() or not target.name or ".." in target.parts:
        raise ValueError("Use an absolute remote file path without '..'")

    staging = str(target.parent / f"colab-upload-{uuid4().hex}")
    print(f"[upload] Temporary remote directory: {staging}", flush=True)
    remote_exec(
        session,
        f"from pathlib import Path; Path({staging!r}).mkdir(parents=True)",
        timeout=25,
    )

    digest = hashlib.sha256()
    parts = 0
    total = 0
    with (
        tempfile.TemporaryDirectory(dir=source.parent, prefix=".colab-upload-") as tmp,
        source.open("rb") as stream,
    ):
        local_part = Path(tmp) / "chunk"
        while data := stream.read(8 * 1024 * 1024):
            digest.update(data)
            total += len(data)
            local_part.write_bytes(data)
            for attempt in range(4):
                try:
                    runtime = get_fresh_session(session)
                    ContentsClient(runtime).upload(
                        str(local_part), f"{staging}/{parts:08d}"
                    )
                    break
                except requests.RequestException as exc:
                    if attempt == 3:
                        raise RuntimeError(
                            f"Chunk {parts} upload failed: {type(exc).__name__}"
                        ) from None
                    time.sleep(3)
            parts += 1
            print(f"[upload] Uploaded {total} bytes ({parts} chunks)", flush=True)

    code = f"""
import hashlib
import os
import shutil
from pathlib import Path

stage = Path({staging!r})
assembled = stage / "assembled.tmp"
digest = hashlib.sha256()
with assembled.open("wb") as output:
    for part in range({parts}):
        with (stage / f"{{part:08d}}").open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                output.write(chunk)
                digest.update(chunk)
if assembled.stat().st_size != {total} or digest.hexdigest() != {digest.hexdigest()!r}:
    raise RuntimeError("Uploaded file failed size or SHA-256 verification")
os.replace(assembled, {str(target)!r})
shutil.rmtree(stage)
print("Verified SHA-256", digest.hexdigest(), flush=True)
"""
    remote_exec(session, code, timeout=finalize_timeout)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-s", "--session", required=True)
    parser.add_argument("local", type=Path)
    parser.add_argument("remote", type=PurePosixPath)
    parser.add_argument("--finalize-timeout", type=int, default=120)
    args = parser.parse_args()
    if args.finalize_timeout <= 0:
        parser.error("--finalize-timeout must be positive")
    try:
        upload(
            args.session,
            args.local.resolve(strict=True),
            args.remote,
            args.finalize_timeout,
        )
    except (RuntimeError, OSError, ValueError) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
