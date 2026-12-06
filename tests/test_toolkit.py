"""Local transport and job-lifecycle checks. No Colab account or GPU required."""

import argparse
import contextlib
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from unittest.mock import patch

import colab_safe_runner as runner
import colab_upload_large as uploader


class Response:
    def __init__(self, status, body=b"", headers=None):
        self.status_code = status
        self.body = body
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def raise_for_status(self):
        if self.status_code >= 400:
            raise runner.requests.HTTPError(str(self.status_code))

    def iter_content(self, chunk_size):
        for offset in range(0, len(self.body), chunk_size):
            yield self.body[offset : offset + chunk_size]


class ToolkitTests(unittest.TestCase):
    def setUp(self):
        base = Path(__file__).resolve().parents[1] / "runs"
        base.mkdir(exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.session = SimpleNamespace(
            name="test", token="dummy", url="https://example.test"
        )

    def test_gpu_allowlist(self):
        self.assertEqual(
            runner.gpu_list("g4,A100,H100,l4"), ["G4", "A100", "H100", "L4"]
        )
        with self.assertRaises(argparse.ArgumentTypeError):
            runner.gpu_list("G4,T4")

    def test_l4_is_the_last_default_for_allocation_and_recovery(self):
        parser = runner.build_parser()
        expected = ["G4", "H100", "A100", "L4"]
        for command in ("allocate", "watch"):
            args = parser.parse_args(["-s", "test", command])
            self.assertEqual(args.gpus, expected)
            args = parser.parse_args(["-s", "test", command, "--gpus", "L4"])
            self.assertEqual(args.gpus, ["L4"])

        args = parser.parse_args(["-s", "test", "allocate"])
        with (
            patch.object(
                runner,
                "get_fresh_session",
                side_effect=[runner.SessionReclaimedError() for _ in expected]
                + [self.session],
            ),
            patch.object(runner, "state") as state,
            patch.object(runner.subprocess, "run") as run,
        ):
            state.store.get.return_value = None
            run.side_effect = [SimpleNamespace(returncode=rc) for rc in (1, 1, 1, 0)]
            self.assertEqual(runner.allocate_cascading_gpu("test", args.gpus), "L4")
            self.assertEqual(
                [call.args[0][1:] for call in run.call_args_list],
                [["new", "-s", "test", "--gpu", gpu] for gpu in expected],
            )

    def test_log_range_and_non_range_fallback(self):
        payload = b"prefix\nnext\n"
        for response in [
            Response(206, b"next\n", {"Content-Range": "bytes 7-11/12"}),
            Response(200, payload),
            Response(416),
        ]:
            with patch.object(runner.requests, "get", return_value=response) as get:
                offset = 12 if response.status_code == 416 else 7
                expected = b"" if offset == 12 else b"next\n"
                self.assertEqual(
                    runner.raw_http_read_range(self.session, "/content/my log", offset),
                    (expected, 12, response.status_code),
                )
                self.assertEqual(
                    get.call_args.kwargs["headers"]["Range"].split("-")[0],
                    f"bytes={offset}",
                )
                self.assertTrue(get.call_args.args[0].endswith("/content/my%20log"))

    def test_resume_download_discards_incomplete_chunk(self):
        group = 16 * 1024 * 1024
        original = b"a" * group + b"tail"
        target = self.root / "output"
        target.with_suffix(".part").write_bytes(original[:group] + b"bad")

        def response(_url, *, headers, **_):
            self.assertEqual(headers["Range"], f"bytes={group}-{len(original) - 1}")
            return Response(
                206,
                original[group:],
                {"Content-Range": f"bytes {group}-{len(original) - 1}/{len(original)}"},
            )

        with (
            patch.object(runner, "ContentsClient") as contents,
            patch.object(runner.requests, "Session") as http,
        ):
            contents.return_value._request.return_value = {
                "type": "file",
                "size": len(original),
            }
            http.return_value.__enter__.return_value.get.side_effect = response
            self.assertEqual(
                runner.raw_http_download(
                    self.session, "/content/output", str(target), resume=True
                ),
                len(original),
            )
            contents.return_value.download.assert_not_called()
        self.assertEqual(
            hashlib.sha256(target.read_bytes()).digest(),
            hashlib.sha256(original).digest(),
        )

    def test_detached_job_can_reattach_without_restart(self):
        job_script = self.root / "task.py"
        tally = self.root / "tally"
        job_script.write_text(
            f"with open({str(tally)!r}, 'a') as output:\n    output.write('ran\\n')\n"
            "print('job output')\n",
            encoding="utf-8",
        )
        pid, log, rc = (
            self.root / name for name in ("test.pid", "test.log", "test.rc")
        )

        def local_kernel(_session, code, **_):
            return subprocess.run(
                [sys.executable, "-c", code], capture_output=True, check=True
            ).returncode

        def run():
            runner.launch_remote_daemon(
                "test", None, str(job_script), "", str(log), str(rc), str(pid)
            )

        with (
            patch.object(runner, "get_fresh_session", return_value=self.session),
            patch.object(
                runner, "run_isolated_exec_subprocess", side_effect=local_kernel
            ),
            open(os.devnull, "w") as sink,
            contextlib.redirect_stdout(sink),
        ):
            run()
            deadline = time.monotonic() + 5
            while not rc.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertEqual(rc.read_text().strip(), "0")
            first_pid = pid.read_text()
            run()
        self.assertEqual(pid.read_text(), first_pid)
        self.assertEqual(tally.read_text(), "ran\n")
        self.assertIn("job output", log.read_text())

    def test_large_upload_validates_before_publishing(self):
        original = self.root / "source"
        original.write_bytes(b"test payload" * 800_000)
        target = self.root / "remote" / "target"

        def kernel(_session, code, timeout):
            exec(compile(code, "<remote staging>", "exec"), {})  # noqa: S102 - code generated by the tool under test
            return 0

        def copy_data(local, remote):
            shutil.copyfile(local, remote)

        def corrupt(local, remote):
            copy_data(local, remote)
            if remote.endswith("00000001"):
                Path(remote).write_bytes(b"corrupt")

        with (
            patch.object(uploader, "get_fresh_session", return_value=self.session),
            patch.object(uploader, "run_isolated_exec_subprocess", side_effect=kernel),
            patch.object(uploader, "ContentsClient") as contents,
            open(os.devnull, "w") as sink,
            contextlib.redirect_stdout(sink),
        ):
            contents.return_value.upload.side_effect = copy_data
            uploader.upload("test", original, PurePosixPath(target), 25)
            self.assertEqual(target.read_bytes(), original.read_bytes())
            self.assertFalse(list(target.parent.glob("colab-upload-*")))

            target.write_bytes(b"previous")
            contents.return_value.upload.side_effect = corrupt
            with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                uploader.upload("test", original, PurePosixPath(target), 25)
            self.assertEqual(target.read_bytes(), b"previous")


if __name__ == "__main__":
    unittest.main()
