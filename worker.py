#!/usr/bin/env python3
"""JSON stdin/stdout worker for dsh-topopt.

Protocol: the Node runner writes one JSON request to stdin
``{op: "run"|"verify", args: {...}, cwd: "..."}`` and reads the last
``@@DSH_TOPOPT@@``-prefixed stdout line.  Diagnostics go to stderr.  User-facing
failures are returned as ``{ok:false, error:{code,message,fix}}`` with exit
code 0; only an unusable interpreter (missing numpy/scipy) exits non-zero so
the runner can try the next candidate Python.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback

SENTINEL = "@@DSH_TOPOPT@@"

try:
    from topopt_run import PLUGIN_VERSION, json_safe, run_topopt
    from topopt_spec import TopOptError
    from topopt_verify import verify_run

    IMPORT_ERROR = None
except Exception as exc:  # numpy/scipy missing, or a broken installation
    IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
    PLUGIN_VERSION = "0.1.0"
    json_safe = None  # type: ignore[assignment]
    TopOptError = Exception  # type: ignore[assignment,misc]
    run_topopt = None  # type: ignore[assignment]
    verify_run = None  # type: ignore[assignment]


def _log(message: str) -> None:
    try:
        sys.stderr.write(f"[topopt] {message}\n")
        sys.stderr.flush()
    except Exception:
        pass


def _error(code: str, message: str, fix: str = "") -> dict:
    err = {"code": code, "message": message}
    if fix:
        err["fix"] = fix
    return {"ok": False, "error": err}


def process(payload: object) -> dict:
    if not isinstance(payload, dict):
        return _error(
            "INVALID_ARGUMENT",
            "worker request must be a JSON object",
            'Send {"op":"run","args":{...},"cwd":"..."}.',
        )
    op = payload.get("op")
    args = payload.get("args")
    if args is None:
        args = {}
    if not isinstance(op, str) or not op:
        return _error("INVALID_ARGUMENT", "op is required", "Known worker ops: run, verify.")
    if not isinstance(args, dict):
        return _error(
            "INVALID_ARGUMENT",
            "args must be an object",
            'Use {"op":"run","args":{"spec":{...}}} or {"op":"verify","args":{"out_dir":"..."}}.',
        )
    cwd = payload.get("cwd") or os.getcwd()

    if op == "run":
        try:
            response = run_topopt(args, cwd, log=_log)
            response["op"] = "run"
            return response
        except TopOptError as exc:
            return {"ok": False, "op": "run", "error": exc.to_dict()}
        except MemoryError:
            return _error(
                "OUT_OF_MEMORY",
                "the worker ran out of memory",
                "Use a smaller mesh (nx*ny <= 16000), fewer iterations, or close other memory-heavy work.",
            )
        except Exception as exc:
            traceback.print_exc()
            return _error(
                "INTERNAL_ERROR",
                f"{type(exc).__name__}: {exc}",
                "This is a worker bug or an unexpected numerical failure. Re-run with a smaller mesh; "
                "report the stderr traceback if it persists.",
            )
    if op == "verify":
        try:
            return verify_run(args, cwd)
        except TopOptError as exc:
            return {"ok": False, "op": "verify", "error": exc.to_dict()}
        except Exception as exc:
            traceback.print_exc()
            return _error(
                "INTERNAL_ERROR",
                f"{type(exc).__name__}: {exc}",
                "Unexpected verify failure; report the stderr traceback if it persists.",
            )
    return _error(
        "UNKNOWN_OP",
        f"unknown worker op {op!r}",
        "Known worker ops: run, verify. The tool layer handles op:'help'.",
    )


def main() -> int:
    started = time.monotonic()
    if IMPORT_ERROR is not None:
        sys.stderr.write(
            "[topopt] cannot import the worker stack (numpy/scipy missing?): "
            f"{IMPORT_ERROR}\n"
        )
        sys.stderr.flush()
        return 3
    try:
        payload = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    except Exception as exc:
        response = _error(
            "INVALID_JSON",
            f"could not read request JSON: {exc}",
            "The runner must send one UTF-8 JSON object on stdin.",
        )
    else:
        response = process(payload)
    try:
        response = json_safe(response)
    except Exception:
        response = _error("INTERNAL_ERROR", "response could not be normalised for JSON")
    response["elapsed_ms"] = round((time.monotonic() - started) * 1000.0, 1)
    response["plugin_version"] = PLUGIN_VERSION
    sys.stdout.write(
        SENTINEL
        + json.dumps(response, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        + "\n"
    )
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
