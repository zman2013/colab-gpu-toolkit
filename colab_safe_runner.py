#!/usr/bin/env python3
"""Manage Colab jobs with bounded kernel calls and recoverable file transfers."""

import argparse
import base64
import codecs
import os
import shutil
import subprocess
import sys
import threading
import time
from urllib.parse import quote, urljoin

# Auto-bootstrap into google-colab-cli's isolated Python >=3.13 uv environment across Linux & macOS
try:
    import colab_cli  # noqa: F401
except ImportError:
    _uv_py = os.path.expanduser("~/.local/share/uv/tools/google-colab-cli/bin/python")
    if os.path.exists(_uv_py) and os.path.realpath(sys.executable) != os.path.realpath(
        _uv_py
    ):
        os.execv(_uv_py, [_uv_py] + sys.argv)
    raise SystemExit(
        "ERROR: google-colab-cli environment not found. Run: bash scripts/install_colab_cli.sh"
    )

import requests
from colab_cli.commands.execution import display_output
from colab_cli.common import state
from colab_cli.contents import ContentsClient
from colab_cli.runtime import ColabRuntime

ALLOWED_GPUS = ("G4", "H100", "A100", "L4")
DEFAULT_GPUS = ",".join(ALLOWED_GPUS)
HEARTBEAT_CODE = (
    "import time; time.sleep(1); print('[kernel-keepalive] ok', flush=True)"
)
EXIT_RECLAIMED = 75  # EX_TEMPFAIL: Colab VM was reclaimed on server


class SessionReclaimedError(RuntimeError):
    """Raised when the assigned Colab VM is no longer present on Google's server."""


def arm_hard_exit_watchdog(max_seconds: float, exit_code: int = 124) -> threading.Timer:
    """Guarantees process termination via os._exit even if jupyter_kernel_client threads hang."""

    def _boom():
        try:
            sys.stdout.flush()
            sys.stderr.write(
                f"\n[colab_safe_runner] HARD WATCHDOG ({max_seconds:.0f}s) FIRED -> os._exit({exit_code})\n"
            )
            sys.stderr.flush()
        finally:
            os._exit(exit_code)

    t = threading.Timer(max_seconds, _boom)
    t.daemon = True
    t.start()
    return t


def hard_exit(rc: int) -> None:
    """Flushes stdio and invokes OS _exit(2) directly, bypassing threading._shutdown()."""
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        os._exit(rc)


def get_fresh_session(name: str):
    """Refreshes proxy URL & token directly from server assignments (bypasses variant enum bug)."""
    s = state.store.get(name)
    by_ep = {a.endpoint: a for a in state.client.list_assignments()}
    if s is None:
        raise SessionReclaimedError(
            f"Session {name!r} missing from local store. Active server endpoints: {list(by_ep)}"
        )
    if s.endpoint not in by_ep:
        raise SessionReclaimedError(
            f"Session {name!r} ({s.endpoint}) was reclaimed on server! Active endpoints: {list(by_ep)}"
        )
    info = by_ep[s.endpoint].runtime_proxy_info
    if info is not None:
        s.token = info.token
        s.url = info.url
        s.token_expires_at = info.expires_at()
        state.store.add(s)
    return s


def ensure_single_kernel(s) -> None:
    """Reuses an existing Jupyter kernel via REST API so concurrent kernels never waste GPU VRAM."""
    base = s.url.rstrip("/")
    params = {"authuser": "0", "colab-runtime-proxy-token": s.token}
    try:
        ks = requests.get(f"{base}/api/kernels", params=params, timeout=(10, 15)).json()
        if isinstance(ks, list) and ks:
            live_ids = {k["id"] for k in ks if isinstance(k, dict) and "id" in k}
            if s.kernel_id in live_ids:
                return
            first_id = next(iter(live_ids), None)
            if first_id:
                s.kernel_id = first_id
                s.session_id = None
                state.store.add(s)
                return
        s.kernel_id = None
        s.session_id = None
        state.store.add(s)
    except (requests.RequestException, ValueError, OSError):
        pass


def interrupt_kernel(s) -> None:
    if not s.kernel_id:
        return
    try:
        requests.post(
            f"{s.url.rstrip('/')}/api/kernels/{s.kernel_id}/interrupt",
            params={"authuser": "0", "colab-runtime-proxy-token": s.token},
            timeout=(8, 12),
        )
        time.sleep(0.8)
    except requests.RequestException as e:
        print(f"[interrupt] {type(e).__name__}", flush=True)


def raw_http_download(
    s, remote_path: str, local_path: str, *, resume: bool = False
) -> int:
    """Downloads remote files via resumable 16 MiB HTTP Range requests on /files/ (ZERO jupyter-server RAM bloat!).
    Only files up to 12 MiB can fall back to ContentsClient.
    """
    rel = quote(remote_path.lstrip("/"), safe="/")
    os.makedirs(os.path.dirname(os.path.abspath(local_path)), exist_ok=True)
    tmp_path = f"{local_path}.part"
    url = f"{s.url.rstrip('/')}/files/{rel}"
    params = {"authuser": "0", "colab-runtime-proxy-token": s.token}
    base_headers = {
        "X-Colab-Client-Agent": "colab-cli",
        "X-Colab-Runtime-Proxy-Token": s.token,
        "Accept-Encoding": "identity",
    }

    # Query remote metadata size via lightweight metadata-only REST call (content=0 -> <1 KB JSON!)
    cc = ContentsClient(s)
    meta = cc._request("GET", remote_path, params={"content": "0"})
    if meta.get("type") != "file" or meta.get("size") is None:
        raise RuntimeError(f"No file size available for {remote_path}")
    expected_sz = int(meta["size"])

    if expected_sz == 0:
        with open(tmp_path, "wb"):
            pass
        os.replace(tmp_path, local_path)
        return 0

    if expected_sz <= 12 * 1024 * 1024:
        try:
            with requests.get(
                url, params=params, headers=base_headers, stream=True, timeout=(10, 30)
            ) as r:
                r.raise_for_status()
                with open(tmp_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=2 * 1024 * 1024):
                        if chunk:
                            f.write(chunk)
            if os.path.getsize(tmp_path) == expected_sz:
                os.replace(tmp_path, local_path)
                return expected_sz
        except (requests.RequestException, OSError):
            pass
        cc.download(remote_path, tmp_path)
        if os.path.getsize(tmp_path) != expected_sz:
            raise RuntimeError(
                f"Downloaded size differs from metadata for {remote_path}"
            )
        os.replace(tmp_path, local_path)
        return expected_sz

    # Large file (> 12 MiB, e.g. 700 MB .pt cache): strictly stream via 16 MiB HTTP Range chunks on /files/
    # NEVER call cc.download() on >12 MiB files (base64-encoding >100 MB inside jupyter-server OOM-kills the VM!).
    chunk_step = 16 * 1024 * 1024
    partial_size = (
        os.path.getsize(tmp_path) if resume and os.path.isfile(tmp_path) else 0
    )
    # Resume only at a full chunk boundary. A terminated transfer may have
    # persisted part of its final write.
    downloaded = (
        partial_size // chunk_step * chunk_step if partial_size < expected_sz else 0
    )
    with (
        requests.Session() as transport,
        open(tmp_path, "r+b" if downloaded else "wb") as f,
    ):
        f.truncate(downloaded)
        f.seek(downloaded)
        while downloaded < expected_sz:
            end_byte = min(expected_sz - 1, downloaded + chunk_step - 1)
            req_len = end_byte - downloaded + 1
            hdrs = {**base_headers, "Range": f"bytes={downloaded}-{end_byte}"}
            ok_chunk = False
            for attempt in range(4):
                try:
                    with transport.get(
                        url, params=params, headers=hdrs, stream=True, timeout=(10, 35)
                    ) as r:
                        if r.status_code == 200:
                            # Server ignored Range and sent full stream
                            f.seek(0)
                            f.truncate()
                            downloaded = 0
                            for blk in r.iter_content(chunk_size=4 * 1024 * 1024):
                                if blk:
                                    f.write(blk)
                                    downloaded += len(blk)
                            if downloaded == expected_sz:
                                ok_chunk = True
                                break
                            raise OSError(f"Short 200 read {downloaded}/{expected_sz}")
                        r.raise_for_status()
                        expected_range = f"bytes {downloaded}-{end_byte}/{expected_sz}"
                        if (
                            r.status_code != 206
                            or r.headers.get("Content-Range") != expected_range
                        ):
                            raise OSError(
                                f"Unexpected HTTP range response: {r.status_code}"
                            )
                        buf = bytearray()
                        for blk in r.iter_content(chunk_size=2 * 1024 * 1024):
                            if blk:
                                buf.extend(blk)
                        if len(buf) != req_len:
                            raise OSError(f"Short 206 range {len(buf)}/{req_len}")
                        f.write(buf)
                        downloaded += len(buf)
                        ok_chunk = True
                        break
                except (requests.RequestException, OSError) as e:
                    # A short full-body response can leave a partial chunk.
                    downloaded = downloaded // chunk_step * chunk_step
                    f.truncate(downloaded)
                    f.seek(downloaded)
                    if attempt == 3:
                        raise RuntimeError(
                            f"Range download failed at {downloaded}/{expected_sz} for {remote_path}: {type(e).__name__}"
                        ) from None
                    time.sleep(2.0)
                    s = get_fresh_session(s.name)
                    url = f"{s.url.rstrip('/')}/files/{rel}"
                    params["colab-runtime-proxy-token"] = s.token
                    base_headers["X-Colab-Runtime-Proxy-Token"] = s.token
                    end_byte = min(expected_sz - 1, downloaded + chunk_step - 1)
                    req_len = end_byte - downloaded + 1
                    hdrs = {**base_headers, "Range": f"bytes={downloaded}-{end_byte}"}
            if not ok_chunk:
                break
    if downloaded != expected_sz:
        raise RuntimeError(
            f"Incomplete download for {remote_path}: {downloaded}/{expected_sz}"
        )
    os.replace(tmp_path, local_path)
    return downloaded


def raw_http_read_range(s, remote_path: str, offset: int) -> tuple[bytes, int, int]:
    """Read up to 1 MiB starting at a byte offset, without a kernel connection."""
    limit = 1024 * 1024
    rel = quote(remote_path.lstrip("/"), safe="/")
    url = f"{s.url.rstrip('/')}/files/{rel}"
    params = {"authuser": "0", "colab-runtime-proxy-token": s.token}
    headers = {
        "X-Colab-Client-Agent": "colab-cli",
        "X-Colab-Runtime-Proxy-Token": s.token,
        "Range": f"bytes={offset}-{offset + limit - 1}",
        "Accept-Encoding": "identity",
    }
    with requests.get(
        url, params=params, headers=headers, stream=True, timeout=(10, 20)
    ) as response:
        if response.status_code in (404, 416):
            return b"", offset, response.status_code
        response.raise_for_status()
        if response.status_code == 206:
            range_header = response.headers.get("Content-Range", "")
            if not range_header.startswith(f"bytes {offset}-"):
                raise OSError(f"Unexpected range start for {remote_path}")
        # If the server ignores Range, discard the prefix while streaming.
        skip = offset if response.status_code == 200 else 0
        result = bytearray()
        for chunk in response.iter_content(chunk_size=64 * 1024):
            if skip >= len(chunk):
                skip -= len(chunk)
                continue
            result.extend(chunk[skip : skip + limit - len(result)])
            skip = 0
            if len(result) >= limit:
                break
        return bytes(result), offset + len(result), response.status_code


def sync_remote_dir_incremental(
    s, remote_dir: str, local_dir: str, state_map: dict
) -> int:
    """Incrementally pulls newly finished artifacts (skipping .tmp/.part) via stateless REST."""
    api_path = quote(remote_dir.strip("/"), safe="/")
    url = f"{s.url.rstrip('/')}/api/contents/{api_path}".rstrip("/")
    params = {"authuser": "0", "colab-runtime-proxy-token": s.token, "content": "1"}
    headers = {
        "X-Colab-Client-Agent": "colab-cli",
        "X-Colab-Runtime-Proxy-Token": s.token,
    }
    r = requests.get(url, params=params, headers=headers, timeout=(10, 20))
    if r.status_code == 404:
        return 0
    r.raise_for_status()
    payload = r.json()
    items = payload.get("content") or []
    if not isinstance(items, list):
        return 0
    os.makedirs(local_dir, exist_ok=True)
    pulled = 0
    for item in items:
        if not isinstance(item, dict) or item.get("type") != "file":
            continue
        name = item.get("name", "")
        if (
            not name
            or name.startswith("_part_")
            or name.endswith((".tmp", ".part", ".lock", ".bin"))
        ):
            continue
        rem_sz = int(item.get("size") or 0)
        sig = (item.get("last_modified"), rem_sz)
        loc_file = os.path.join(local_dir, name)
        if (
            os.path.isfile(loc_file)
            and os.path.getsize(loc_file) == rem_sz
            and state_map.get(name) == sig
        ):
            continue
        rem_file = f"{remote_dir.rstrip('/')}/{name}"
        nbytes = raw_http_download(s, rem_file, loc_file)
        state_map[name] = sig
        pulled += 1
        print(f"[sync-dir] Pulled {rem_file} -> {loc_file} ({nbytes} B)", flush=True)
    return pulled


def upload_local_dir(s, local_dir: str, remote_dir: str) -> int:
    """Restores cached local artifacts back to a freshly recovered Colab instance."""
    if not os.path.isdir(local_dir):
        return 0
    cc = ContentsClient(s)
    rc = run_isolated_exec_subprocess(
        s.name,
        f"from pathlib import Path; Path({remote_dir!r}).mkdir(parents=True, exist_ok=True)",
        timeout_sec=25,
    )
    if rc:
        raise RuntimeError(f"Could not create restore directory (rc={rc})")
    count = 0
    for fname in sorted(os.listdir(local_dir)):
        fpath = os.path.join(local_dir, fname)
        if not os.path.isfile(fpath) or fname.endswith((".part", ".tmp")):
            continue
        if os.path.getsize(fpath) > 12 * 1024 * 1024:
            raise RuntimeError(f"Use colab_upload_large.py to restore {fname}")
        rem = f"{remote_dir.rstrip('/')}/{fname}"
        cc.upload(fpath, rem)
        count += 1
        print(
            f"[restore-dir] Uploaded {fname} -> {rem} ({os.path.getsize(fpath)} B)",
            flush=True,
        )
    return count


def run_isolated_exec_subprocess(
    session_name: str, code: str, timeout_sec: float, interrupt: bool = False
) -> int:
    """Runs `exec-worker` in a child process with parent SIGKILL protection.

    Guarantees that even if `jupyter_kernel_client` deadlocks on a broken WebSocket,
    the child is killed cleanly and the parent `watch` orchestrator NEVER hangs.
    """
    cmd = [
        sys.executable,
        os.path.abspath(__file__),
        "-s",
        session_name,
        "_exec_worker",
        "--timeout",
        str(timeout_sec),
        "-c",
        code,
    ]
    if interrupt:
        cmd.append("--interrupt")
    proc = subprocess.Popen(cmd)
    try:
        return proc.wait(timeout=timeout_sec + 12.0)
    except subprocess.TimeoutExpired:
        print(
            f"[colab_safe_runner] Killing hung _exec_worker PID={proc.pid} via SIGKILL",
            flush=True,
        )
        proc.kill()
        proc.wait(timeout=5.0)
        return 124


def gpu_list(value: str) -> list[str]:
    gpus = [gpu.strip().upper() for gpu in value.split(",")]
    if not all(gpu in ALLOWED_GPUS for gpu in gpus):
        raise argparse.ArgumentTypeError(f"Supported GPUs: {', '.join(ALLOWED_GPUS)}")
    return gpus


def allocate_cascading_gpu(
    session_name: str,
    gpus: list[str],
    *,
    max_rounds: int = 1,
    retry_sec: float = 50,
    high_mem: bool = False,
) -> str:
    """Reuse the named session or try the permitted GPU tiers in order."""
    colab_bin = os.path.expanduser("~/.local/bin/colab")
    if not os.path.exists(colab_bin):
        colab_bin = shutil.which("colab") or colab_bin
    env = os.environ.copy()
    env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    env["COLAB_CLI_REQUEST_TIMEOUT"] = "45"
    try:
        session = get_fresh_session(session_name)
    except SessionReclaimedError:
        if state.store.get(session_name) is not None:
            state.store.remove(session_name)
    else:
        accelerator = str(session.accelerator).upper().split(".")[-1]
        if accelerator not in gpus:
            raise RuntimeError(
                f"Existing session uses {accelerator}; select a different session name"
            )
        print(f"[allocate] Reusing {session_name!r} on {accelerator}", flush=True)
        return accelerator

    for round_number in range(1, max_rounds + 1):
        for gpu in gpus:
            command = [colab_bin, "new", "-s", session_name, "--gpu", gpu]
            if high_mem:
                command.append("--high-mem")
            print(f"[allocate] Round {round_number}/{max_rounds}: {gpu}", flush=True)
            try:
                result = subprocess.run(
                    command, env=env, timeout=65, capture_output=True, check=False
                )
                if result.returncode == 0:
                    get_fresh_session(session_name)
                    print(f"[allocate] {session_name!r} is live on {gpu}", flush=True)
                    return gpu
                print(
                    f"[allocate] {gpu} request exited {result.returncode}", flush=True
                )
            except subprocess.TimeoutExpired:
                print(f"[allocate] {gpu} request timed out", flush=True)
            try:
                get_fresh_session(session_name)
            except SessionReclaimedError:
                continue
            print(f"[allocate] Assignment for {session_name!r} is now live", flush=True)
            return gpu
        if round_number < max_rounds:
            time.sleep(retry_sec)
    raise RuntimeError(
        "GPU allocation failed. Check OAuth, balance and GPU availability."
    )


def stop_one_session(session_name: str) -> int:
    """Stops ONLY this session's server assignment (safe when other agents run parallel sessions)."""
    s = state.store.get(session_name)
    if s is None:
        print(
            f"[stop] Session {session_name!r} not in local store; nothing to stop.",
            flush=True,
        )
        return 0
    eps = {a.endpoint for a in state.client.list_assignments()}
    if s.endpoint in eps:
        print(f"[stop] Unassigning {session_name!r} ({s.endpoint}) ...", flush=True)
        state.client.unassign(s.endpoint)
    try:
        state.store.remove(session_name)
    except (KeyError, OSError):
        pass
    left = [a.endpoint for a in state.client.list_assignments()]
    if s.endpoint in left:
        raise RuntimeError(
            f"Session {session_name!r} still active after unassign: {s.endpoint}"
        )
    print(
        f"[stop] {session_name!r} released. Other server sessions still active: {len(left)}",
        flush=True,
    )
    return 0


def launch_remote_daemon(
    session_name: str,
    local_script: str | None,
    remote_script: str,
    script_args: str,
    log_path: str,
    rc_path: str,
    pid_path: str,
    bootstrap_cmd: str | None = None,
) -> None:
    """Uploads script (optional) and launches an OS-detached job wrapper in <15s."""
    s = get_fresh_session(session_name)
    cc = ContentsClient(s)
    if local_script:
        cc.upload(local_script, remote_script)
        print(
            f"[launch] Uploaded {os.path.basename(local_script)} -> {remote_script} ({os.path.getsize(local_script)} B)",
            flush=True,
        )

    bootstrap = "pass"
    if bootstrap_cmd:
        bootstrap = f"subprocess.run({bootstrap_cmd!r}, shell=True, check=True)"

    wrapper_src = (
        "import os, subprocess, sys, time\n"
        "log_p, rc_p = sys.argv[1], sys.argv[2]\n"
        "cmd = sys.argv[3:]\n"
        "with open(log_p, 'a', buffering=1) as lf:\n"
        "    lf.write(f'\\n=== [colab_safe_runner] Job started at {time.strftime(\"%Y-%m-%d %H:%M:%S\")} ===\\n')\n"
        "    lf.flush()\n"
        "    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)\n"
        "    rc = p.wait()\n"
        "    lf.write(f'\\n=== [colab_safe_runner] Job finished rc={rc} at {time.strftime(\"%Y-%m-%d %H:%M:%S\")} ===\\n')\n"
        "    lf.flush()\n"
        "tmp_rc = rc_p + '.tmp'\n"
        "with open(tmp_rc, 'w') as rf:\n"
        "    rf.write(str(rc) + '\\n')\n"
        "os.replace(tmp_rc, rc_p)\n"
    )
    wrap_b64 = base64.b64encode(wrapper_src.encode("utf-8")).decode("ascii")

    starter_code = f"""
import base64, fcntl, os, shlex, subprocess
from pathlib import Path

pid_path, rc_path, log_path = map(Path, ({pid_path!r}, {rc_path!r}, {log_path!r}))
for path in (pid_path, rc_path, log_path):
    path.parent.mkdir(parents=True, exist_ok=True)

with open(str(pid_path) + ".lock", "a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if pid_path.exists() or rc_path.exists() or log_path.exists():
        print("[launch] Job markers already exist. Reattach watch or choose a new job ID.", flush=True)
    else:
        {bootstrap}
        wrap_py = str(pid_path) + ".wrapper.py"
        Path(wrap_py).write_bytes(base64.b64decode({wrap_b64!r}))
        cmd_list = ["python3", "-u", wrap_py, str(log_path), str(rc_path), "python3", "-u", {remote_script!r}] + shlex.split({script_args!r})
        proc = subprocess.Popen(cmd_list, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        pid_path.write_text(str(proc.pid) + chr(10))
        print(f"[launch] Detached wrapper PID={{proc.pid}} log={{log_path}} rc={{rc_path}}", flush=True)
"""
    t_sec = 120.0 if bootstrap_cmd else 30.0
    rc = run_isolated_exec_subprocess(session_name, starter_code, timeout_sec=t_sec)
    if rc != 0:
        raise RuntimeError(
            f"Launch did not confirm success (rc={rc}). Check PID, log and rc before retrying."
        )


def cmd_exec_worker(args) -> None:
    """Internal isolated child process for bounded Jupyter Kernel execution + os._exit()."""
    arm_hard_exit_watchdog(args.timeout + 8.0, exit_code=124)
    try:
        s = get_fresh_session(args.session)
    except SessionReclaimedError as e:
        sys.stderr.write(f"{e}\n")
        hard_exit(EXIT_RECLAIMED)
    ensure_single_kernel(s)
    if args.interrupt:
        interrupt_kernel(s)
    rt = ColabRuntime(
        s.url,
        s.token,
        kernel_id=s.kernel_id,
        session_id=s.session_id,
        on_kernel_started=lambda kid: (
            setattr(s, "kernel_id", kid) or state.store.add(s)
        ),
        on_session_started=lambda sid: (
            setattr(s, "session_id", sid) or state.store.add(s)
        ),
    )
    rc = 1
    try:
        outputs = rt.execute_code(
            args.code,
            output_hook=lambda o: display_output(o, None),
            timeout=args.timeout,
        )
        rc = int(any(output.get("output_type") == "error" for output in outputs))
    except Exception as e:  # noqa: BLE001
        sys.stderr.write(f"[colab_safe_runner exec] {type(e).__name__}\n")
        rc = 1
    finally:
        try:
            rt.stop()
        except Exception:  # noqa: BLE001, S110
            pass
        hard_exit(rc)


def pulse_kernel(session_name: str) -> int:
    rc = run_isolated_exec_subprocess(session_name, HEARTBEAT_CODE, timeout_sec=25)
    if rc in (0, EXIT_RECLAIMED):
        return rc
    try:
        session = get_fresh_session(session_name)
    except SessionReclaimedError:
        return EXIT_RECLAIMED
    session.session_id = None
    state.store.add(session)
    return run_isolated_exec_subprocess(session_name, HEARTBEAT_CODE, timeout_sec=25)


def cmd_keepalive(args) -> int:
    """Maintain the connection to one existing session between jobs."""
    while True:
        try:
            s = get_fresh_session(args.session)
        except SessionReclaimedError as exc:
            print(exc, file=sys.stderr, flush=True)
            return EXIT_RECLAIMED
        except requests.RequestException as exc:
            print(f"[keepalive] Session lookup: {type(exc).__name__}", flush=True)
        else:
            tunnel_url = urljoin(
                state.client.colab_domain, f"/tun/m/{s.endpoint}/keep-alive/"
            )
            try:
                response = state.client.session.get(
                    tunnel_url,
                    params={"authuser": "0"},
                    headers={
                        "X-Colab-Tunnel": "Google",
                        "X-Colab-Client-Agent": "colab-cli",
                    },
                    timeout=(8, 12),
                )
                response.raise_for_status()
            except requests.RequestException as exc:
                print(f"[keepalive] Tunnel: {type(exc).__name__}", flush=True)
            rc = pulse_kernel(args.session)
            if rc == EXIT_RECLAIMED:
                return rc
            if args.once:
                return rc
            if rc:
                print(f"[keepalive] Kernel heartbeat rc={rc}", flush=True)
        if args.once:
            return 1
        time.sleep(args.interval_sec)


def cmd_watch(args) -> int:
    """Monitors detached job via stateless HTTP Range + pulses Jupyter Kernel keepalive every 10m."""
    if args.max_watch_sec > 0:
        arm_hard_exit_watchdog(args.max_watch_sec + 45.0)
    offset = args.offset
    log_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    last_keepalive = 0.0
    last_sync = 0.0
    sync_state = {}
    t_watch_start = time.time()
    recoveries = 0

    sync_pair = None
    if args.sync_dir:
        rem_d, loc_d = args.sync_dir.split(":", 1)
        sync_pair = (rem_d, loc_d)

    while True:
        try:
            s = get_fresh_session(args.session)

            # 1. Pulse Jupyter IPython Kernel every `keepalive_sec` (default 600s = 10 min)
            #    Resets Colab's Jupyter Kernel Idle Reaper WITHOUT holding long WebSockets!
            now = time.time()
            if now - last_keepalive >= args.keepalive_sec:
                hb_rc = pulse_kernel(args.session)
                if hb_rc == EXIT_RECLAIMED:
                    raise SessionReclaimedError("Reclaimed during kernel keepalive")
                last_keepalive = (
                    time.time()
                    if hb_rc == 0
                    else (time.time() - args.keepalive_sec + 60.0)
                )

            # 2. Stateless HTTP Range log read (ZERO WebSocket!)
            chunk, offset, _ = raw_http_read_range(s, args.log, offset)
            if chunk:
                sys.stdout.write(log_decoder.decode(chunk))
                sys.stdout.flush()

            # 3. Incremental artifact sync every `sync_sec` (default 60s)
            if sync_pair and (time.time() - last_sync >= args.sync_sec):
                sync_remote_dir_incremental(s, sync_pair[0], sync_pair[1], sync_state)
                last_sync = time.time()

            # 4. Check deterministic exit code file `/content/job.rc` via stateless HTTP
            rc_bytes, _, rc_status = raw_http_read_range(s, args.rc_file, 0)
            if rc_status != 404 and rc_bytes.strip():
                # Drain any final log tail written right before job.rc
                while True:
                    tail, offset, _ = raw_http_read_range(s, args.log, offset)
                    if not tail:
                        break
                    sys.stdout.write(log_decoder.decode(tail))
                    sys.stdout.flush()
                sys.stdout.write(log_decoder.decode(b"", final=True))
                if sync_pair:
                    sync_remote_dir_incremental(
                        s, sync_pair[0], sync_pair[1], sync_state
                    )
                job_rc = int(
                    rc_bytes.decode("utf-8", errors="replace").strip().splitlines()[-1]
                )
                print(
                    f"\n[watch] Remote job completed with rc={job_rc} (offset={offset})",
                    flush=True,
                )
                return job_rc

            # 5. Optional bounded turn slice so Agent wakes up periodically if desired
            if args.max_watch_sec > 0 and (
                time.time() - t_watch_start >= args.max_watch_sec
            ):
                print(
                    f"\n[watch] Slice reached {args.max_watch_sec:.0f}s cleanly at offset={offset}; job still running.",
                    flush=True,
                )
                return 124

            time.sleep(args.poll_sec)

        except SessionReclaimedError as e:
            print(f"\n[watch] WARNING: {e}", flush=True)
            if not args.auto_recover or recoveries >= args.max_recoveries:
                return EXIT_RECLAIMED
            recoveries += 1
            print(
                f"[watch] Auto-recovery #{recoveries}/{args.max_recoveries}: reallocating GPU ({args.gpus})...",
                flush=True,
            )
            allocate_cascading_gpu(args.session, args.gpus)
            s = get_fresh_session(args.session)
            if sync_pair:
                upload_local_dir(s, sync_pair[1], sync_pair[0])
            offset = 0
            log_decoder.reset()
            sync_state.clear()
            launch_remote_daemon(
                session_name=args.session,
                local_script=args.local_script,
                remote_script=args.remote_script,
                script_args=args.script_args,
                log_path=args.log,
                rc_path=args.rc_file,
                pid_path=args.pid_file,
                bootstrap_cmd=args.bootstrap_cmd,
            )
            last_keepalive = time.time()
            last_sync = time.time()

        except requests.RequestException as e:
            print(
                f"[watch] Transient HTTP error ({type(e).__name__}); refreshing proxy token in 5s...",
                flush=True,
            )
            time.sleep(5.0)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Operate named Google Colab GPU sessions.")
    ap.add_argument("-s", "--session", required=True, help="Colab CLI session name")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_alloc = sub.add_parser(
        "allocate",
        help=f"Allocate a GPU (default order: {DEFAULT_GPUS})",
    )
    p_alloc.add_argument(
        "--gpus",
        type=gpu_list,
        default=DEFAULT_GPUS,
        help="Comma-separated GPU order (default: %(default)s)",
    )
    p_alloc.add_argument("--max-rounds", type=int, default=1)
    p_alloc.add_argument("--retry-sec", type=float, default=50)
    p_alloc.add_argument(
        "--high-mem", action="store_true", help="Request the CLI high-RAM shape"
    )

    sub.add_parser(
        "sync", help="Refresh runtime proxy token & verify server session is alive"
    )
    sub.add_parser(
        "stop", help="Unassign ONLY this -s session (safe with parallel agents)"
    )
    p_hb = sub.add_parser("keepalive", help="Pulse an existing session between jobs")
    p_hb.add_argument("--interval-sec", type=float, default=120)
    p_hb.add_argument("--once", action="store_true")

    p_up = sub.add_parser("upload", help="Upload local:remote file pairs")
    p_up.add_argument("pairs", nargs="+", help="local_path:remote_path")

    p_dl = sub.add_parser(
        "download", help="Stream remote:local file pairs via raw /files/ HTTP"
    )
    p_dl.add_argument("pairs", nargs="+", help="remote_path:local_path")
    p_dl.add_argument(
        "--resume",
        action="store_true",
        help="Resume .part files for an immutable remote file; verify its digest afterwards",
    )

    p_ex = sub.add_parser(
        "exec", help="Run a short Python snippet in an isolated hard-timed subprocess"
    )
    p_ex.add_argument("-c", "--code", required=True)
    p_ex.add_argument("--timeout", type=float, default=35.0)
    p_ex.add_argument("--interrupt", action="store_true")

    p_wkr = sub.add_parser("_exec_worker")
    p_wkr.add_argument("-c", "--code", required=True)
    p_wkr.add_argument("--timeout", type=float, default=35.0)
    p_wkr.add_argument("--interrupt", action="store_true")

    p_ln = sub.add_parser(
        "launch", help="Upload & start an OS-detached job writing job.log + job.rc"
    )
    p_ln.add_argument("--local-script", default=None)
    p_ln.add_argument("--remote-script", required=True)
    p_ln.add_argument("--script-args", default="")
    p_ln.add_argument("--log", default="/content/job.log")
    p_ln.add_argument("--rc-file", default="/content/job.rc")
    p_ln.add_argument("--pid-file", default="/content/job.pid")
    p_ln.add_argument("--bootstrap-cmd", default=None)

    p_wt = sub.add_parser(
        "watch", help="Stream logs via HTTP Range + send 10m Jupyter Kernel keepalives"
    )
    p_wt.add_argument("--log", default="/content/job.log")
    p_wt.add_argument("--rc-file", default="/content/job.rc")
    p_wt.add_argument("--pid-file", default="/content/job.pid")
    p_wt.add_argument("--offset", type=int, default=0)
    p_wt.add_argument("--poll-sec", type=float, default=5.0)
    p_wt.add_argument(
        "--keepalive-sec",
        type=float,
        default=600.0,
        help="Jupyter kernel heartbeat interval (default 600s)",
    )
    p_wt.add_argument(
        "--sync-dir",
        default=None,
        help="Incremental remote_dir:local_dir artifact pullback",
    )
    p_wt.add_argument("--sync-sec", type=float, default=60.0)
    p_wt.add_argument(
        "--max-watch-sec",
        type=float,
        default=0.0,
        help="0 = watch until job exits; >0 = bounded slice",
    )
    p_wt.add_argument(
        "--auto-recover",
        action="store_true",
        help="Auto-reallocate GPU & restart from synced dir if reclaimed",
    )
    p_wt.add_argument("--max-recoveries", type=int, default=2)
    p_wt.add_argument(
        "--gpus",
        type=gpu_list,
        default=DEFAULT_GPUS,
        help="GPU order for automatic recovery (default: %(default)s)",
    )
    p_wt.add_argument("--local-script", default=None)
    p_wt.add_argument("--remote-script", default=None)
    p_wt.add_argument("--script-args", default="")
    p_wt.add_argument("--bootstrap-cmd", default=None)

    return ap


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.cmd == "allocate" and (args.max_rounds < 1 or args.retry_sec < 0):
        parser.error("allocate requires --max-rounds >= 1 and --retry-sec >= 0")
    if args.cmd == "keepalive" and args.interval_sec <= 0:
        parser.error("keepalive requires --interval-sec > 0")
    if args.cmd == "watch" and (
        args.keepalive_sec <= 0 or args.poll_sec <= 0 or args.offset < 0
    ):
        parser.error(
            "watch requires positive heartbeat and poll intervals and a nonnegative offset"
        )
    if (
        args.cmd == "watch"
        and args.auto_recover
        and not (args.local_script and args.remote_script)
    ):
        parser.error("--auto-recover requires --local-script and --remote-script")

    if args.cmd == "_exec_worker":
        cmd_exec_worker(args)
        return

    if args.cmd == "allocate":
        allocate_cascading_gpu(
            args.session,
            args.gpus,
            max_rounds=args.max_rounds,
            retry_sec=args.retry_sec,
            high_mem=args.high_mem,
        )
    elif args.cmd == "sync":
        try:
            s = get_fresh_session(args.session)
            print(
                f"[sync] Alive: {s.name} ({s.endpoint}) token_expires={s.token_expires_at}",
                flush=True,
            )
        except SessionReclaimedError as e:
            sys.stderr.write(f"{e}\n")
            hard_exit(EXIT_RECLAIMED)
    elif args.cmd == "stop":
        stop_one_session(args.session)
    elif args.cmd == "keepalive":
        hard_exit(cmd_keepalive(args))
    elif args.cmd == "upload":
        s = get_fresh_session(args.session)
        cc = ContentsClient(s)
        for pair in args.pairs:
            loc, rem = pair.split(":", 1)
            cc.upload(loc, rem)
            print(
                f"[upload] {os.path.basename(loc)} -> {rem} ({os.path.getsize(loc)} B)",
                flush=True,
            )
    elif args.cmd == "download":
        s = get_fresh_session(args.session)
        for pair in args.pairs:
            rem, loc = pair.split(":", 1)
            nb = raw_http_download(s, rem, loc, resume=args.resume)
            print(f"[download] {rem} -> {loc} ({nb} B)", flush=True)
    elif args.cmd == "exec":
        rc = run_isolated_exec_subprocess(
            args.session, args.code, args.timeout, interrupt=args.interrupt
        )
        hard_exit(rc)
    elif args.cmd == "launch":
        launch_remote_daemon(
            session_name=args.session,
            local_script=args.local_script,
            remote_script=args.remote_script,
            script_args=args.script_args,
            log_path=args.log,
            rc_path=args.rc_file,
            pid_path=args.pid_file,
            bootstrap_cmd=args.bootstrap_cmd,
        )
    elif args.cmd == "watch":
        rc = cmd_watch(args)
        hard_exit(rc)


if __name__ == "__main__":
    try:
        main()
    except requests.RequestException as exc:
        sys.exit(f"Colab HTTP request failed: {type(exc).__name__}")
    except (RuntimeError, OSError) as exc:
        sys.exit(str(exc))
