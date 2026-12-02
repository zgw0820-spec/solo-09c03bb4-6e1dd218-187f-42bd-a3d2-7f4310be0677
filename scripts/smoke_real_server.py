"""Black-box smoke test against a real uvicorn process over HTTP.

Used locally because the sandbox has no Docker daemon; it exercises the
same entrypoint as the container (uvicorn app.main:app) with a real
thread pool, so long-polling and the background worker behave exactly as
under docker compose.
"""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
# Make the project and separately-installed dependency dir importable
# even under -I.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_EXTRA = os.environ.get("SMOKE_PYLIBS")
if _EXTRA and _EXTRA not in sys.path:
    sys.path.insert(0, _EXTRA)

import httpx


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server(data_dir: Path, port: int) -> subprocess.Popen:
    env = os.environ.copy()
    extra = env.get("SMOKE_PYLIBS", "")
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + extra if extra else "")
    env["APP_DATA_DIR"] = str(data_dir)
    env["APP_WEIGHTS_PATH"] = str(data_dir / "weights.npz")
    # Slow the worker so the test can reliably kill it mid-generation.
    env["APP_TICK_INTERVAL"] = os.environ.get("APP_TICK_INTERVAL", "0.25")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app",
         "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(ROOT), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    deadline = time.time() + 30
    while time.time() < deadline:
        try:
            r = httpx.get(f"http://127.0.0.1:{port}/api/requests", timeout=2)
            if r.status_code == 200:
                return proc
        except Exception:
            pass
        time.sleep(0.3)
    out = proc.stdout.read() if proc.stdout else ""
    raise RuntimeError(f"server did not start:\n{out}")


def drain(client, base, rid, after_seq=0):
    seen = []
    while True:
        r = client.get(
            f"{base}/api/requests/{rid}/tokens",
            params={"after_seq": after_seq, "wait": 5}, timeout=15,
        )
        r.raise_for_status()
        data = r.json()
        for tok in data["tokens"]:
            if seen:
                assert tok["seq"] == seen[-1]["seq"] + 1
            else:
                assert tok["seq"] == after_seq + 1
            seen.append(tok)
            after_seq = tok["seq"]
        if data["done"]:
            return seen


def reference_constrained(seed: int, prompt: str, length: int, cs) -> list[int]:
    """Straight-line reference for constrained decoding (same canonical
    filter/renormalize/sample helper as the scheduler)."""
    from app.constraints import FeasibilityTable, choose_constrained_token
    from app.model import RNNState, build_weights, forward
    from app.vocab import encode

    weights = build_weights()
    rng = np.random.default_rng(seed)
    state = RNNState.initial(1)
    for tid in encode(prompt):
        state.prev = np.array([tid], dtype=np.int64)
        forward(weights, state)
    solver = FeasibilityTable(cs, length)
    matcher = cs.initial_state
    out: list[int] = []
    for pos in range(length):
        probs = forward(weights, state)
        tid, matcher, _ = choose_constrained_token(
            probs[0], solver, matcher, length - pos - 1, rng
        )
        out.append(tid)
        state.prev = np.array([tid], dtype=np.int64)
    return out


def contains_phrase(ids: list[int], needle) -> bool:
    p = list(needle)
    return any(ids[i:i + len(p)] == p
               for i in range(len(ids) - len(p) + 1))


def check_constraints(ids: list[int], cs, label: str, failures: list[str]) -> None:
    if cs.required is not None:
        ok = contains_phrase(ids, cs.required)
        print(f"[{label}] required phrase present: {'PASS' if ok else 'FAIL'} "
              f"{cs.required_text!r}")
        if not ok:
            failures.append(f"{label}: required phrase missing")
    for fb in cs.forbidden:
        ok = not contains_phrase(ids, fb)
        print(f"[{label}] forbidden phrase absent {tuple(fb)}: "
              f"{'PASS' if ok else 'FAIL'}")
        if not ok:
            failures.append(f"{label}: forbidden phrase {fb} appeared")


def main() -> None:
    work = Path(tempfile.mkdtemp(prefix="note-smoke-"))
    data_dir = work / "data"
    data_dir.mkdir()
    port = _free_port()
    base = f"http://127.0.0.1:{port}"

    # Build weights up front (the image normally bakes these in).
    build_env = {**os.environ,
                 "PYTHONPATH": str(ROOT) +
                 (os.pathsep + os.environ.get("SMOKE_PYLIBS", "")
                  if os.environ.get("SMOKE_PYLIBS") else "")}
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_weights.py"),
         str(data_dir / "weights.npz")],
        check=True, env=build_env,
    )

    proc = start_server(data_dir, port)
    failures: list[str] = []
    try:
        with httpx.Client() as client:
            # 1. Two requests: first alone, then insert a second (mixed batch).
            r1 = client.post(
                f"{base}/api/generate",
                json={"prompt": "the model continues", "seed": 101,
                      "length": 28}, timeout=10,
            ).raise_for_status().json()
            time.sleep(0.4)  # let request 1 run alone for a few ticks
            r2 = client.post(
                f"{base}/api/generate",
                json={"prompt": "note restart", "seed": 202, "length": 28},
                timeout=10,
            ).raise_for_status().json()

            seqs = {}
            for rid in (r1["request_id"], r2["request_id"]):
                seqs[rid] = drain(client, base, rid)

            # Compare against independent straight-line reference.
            sys.path.insert(0, str(ROOT))
            from tests.test_api_restart import reference_sequence
            from app.vocab import decode

            for (prompt, seed, length), rid in (
                (("the model continues", 101, 28), r1["request_id"]),
                (("note restart", 202, 28), r2["request_id"]),
            ):
                got = [t["token_id"] for t in seqs[rid]]
                ref = reference_sequence(seed, prompt, length)
                ok = got == ref
                print(f"[mixed-batch] {rid}: {'PASS' if ok else 'FAIL'} "
                      f"({len(got)} tokens)")
                if not ok:
                    failures.append(f"mixed batch mismatch for {rid}")
                assert [t["seq"] for t in seqs[rid]] == list(
                    range(1, length + 1))

            # 2. Resume from a cursor: no dup, no gap.
            rid = r1["request_id"]
            page = client.get(
                f"{base}/api/requests/{rid}/tokens",
                params={"after_seq": 0, "wait": 5}, timeout=15,
            ).json()
            cursor = page["next_after_seq"]
            rest = drain(client, base, rid, after_seq=cursor)
            all_seq = [t["seq"] for t in page["tokens"]] + \
                      [t["seq"] for t in rest]
            ok = all_seq == list(range(1, 29))
            print(f"[resume-cursor] {'PASS' if ok else 'FAIL'} "
                  f"(cursor={cursor}, total={len(all_seq)})")
            if not ok:
                failures.append("resume cursor gap/dup")

        # 3. Restart mid-generation and verify continuation from SQLite.
        with httpx.Client() as client:
            r3 = client.post(
                f"{base}/api/generate",
                json={"prompt": "restart resume test", "seed": 31337,
                      "length": 60}, timeout=10,
            ).raise_for_status().json()
            rid = r3["request_id"]
            # Kill as soon as one flushed chunk (4 tokens) is durable,
            # well before the 60-token request can finish.
            saved = 0
            deadline = time.time() + 15
            while time.time() < deadline:
                saved = client.get(
                    f"{base}/api/requests/{rid}", timeout=5
                ).json()["saved_tokens"]
                if saved >= 4:
                    break
                time.sleep(0.02)
            assert saved < 60, "request finished before restart could happen"
            before = client.get(
                f"{base}/api/requests/{rid}/tokens",
                params={"after_seq": 0}, timeout=5,
            ).json()["tokens"]
            cursor = before[-1]["seq"]
            print(f"[restart] killing server at {cursor} saved tokens "
                  f"(of 60)")

        os.kill(proc.pid, signal.SIGTERM)
        proc.wait(timeout=20)
        proc = start_server(data_dir, port)

        with httpx.Client() as client:
            untouched = client.get(
                f"{base}/api/requests/{rid}/tokens",
                params={"after_seq": 0}, timeout=5,
            ).json()["tokens"]
            ok = untouched == before
            print(f"[restart] saved tokens unchanged: "
                  f"{'PASS' if ok else 'FAIL'}")
            if not ok:
                failures.append("saved tokens changed after restart")

            rest = drain(client, base, rid, after_seq=cursor)
            all_ids = [t["token_id"] for t in before] + \
                      [t["token_id"] for t in rest]
            all_seq = [t["seq"] for t in before] + \
                      [t["seq"] for t in rest]
            from tests.test_api_restart import reference_sequence
            ref = reference_sequence(31337, "restart resume test", 60)
            ok_seq = all_seq == list(range(1, 61))
            ok_ids = all_ids == ref
            print(f"[restart] seq continuity: {'PASS' if ok_seq else 'FAIL'}; "
                  f"token identity vs uninterrupted run: "
                  f"{'PASS' if ok_ids else 'FAIL'}")
            if not ok_seq:
                failures.append("post-restart seq gap/dup")
            if not ok_ids:
                failures.append("post-restart token mismatch")

        # 4. Multiple restarts during one request; final sequence must still
        #    equal the uninterrupted reference token by token.
        with httpx.Client() as client:
            r4 = client.post(
                f"{base}/api/generate",
                json={"prompt": "persistent note", "seed": 555, "length": 40},
                timeout=10,
            ).raise_for_status().json()
            rid = r4["request_id"]
            collected: list[dict] = []
            cursor = 0
            restarts = 0
            deadline = time.time() + 120
            while time.time() < deadline:
                data = client.get(
                    f"{base}/api/requests/{rid}/tokens",
                    params={"after_seq": cursor, "wait": 3}, timeout=10,
                ).json()
                collected.extend(data["tokens"])
                if data["tokens"]:
                    cursor = data["tokens"][-1]["seq"]
                if data["done"]:
                    break
                if restarts < 3 and cursor >= (restarts + 1) * 8:
                    print(f"[multi-restart] restart #{restarts + 1} "
                          f"at seq {cursor}")
                    os.kill(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=20)
                    proc = start_server(data_dir, port)
                    restarts += 1
            from tests.test_api_restart import reference_sequence
            ref = reference_sequence(555, "persistent note", 40)
            got = [t["token_id"] for t in collected]
            seqs = [t["seq"] for t in collected]
            ok_seq = seqs == list(range(1, 41))
            ok_ids = got == ref
            print(f"[multi-restart] restarts={restarts}; "
                  f"seq continuity: {'PASS' if ok_seq else 'FAIL'}; "
                  f"identity: {'PASS' if ok_ids else 'FAIL'}")
            if restarts != 3:
                failures.append(f"expected 3 restarts, did {restarts}")
            if not ok_seq:
                failures.append("multi-restart seq gap/dup")
            if not ok_ids:
                failures.append("multi-restart token mismatch")

        # 5. Phrase constraints against the real server:
        #    5a. two requests with DIFFERENT constraints mixed in one batch,
        #        each must equal its own straight-line constrained reference
        #        and satisfy its phrases (incl. phrase-boundary overlap);
        #    5b. an infeasible order is rejected over HTTP with a reason;
        #    5c. a constrained request is HARD-killed (SIGKILL, not graceful
        #        SIGTERM) mid-generation and resumes from SQLite; the full
        #        sequence must equal the uninterrupted constrained reference.
        from app.constraints import build_constraints

        cs_a = build_constraints("shift handover complete",
                                 ["legacy deprecated", "obsolete"])
        cs_b = build_constraints("all systems clear",
                                 ["clear status", "standby"])
        with httpx.Client() as client:
            ra = client.post(
                f"{base}/api/generate",
                json={"prompt": "duty handover note", "seed": 4101,
                      "length": 36, "required_phrase": cs_a.required_text,
                      "forbidden_phrases": list(cs_a.forbidden_texts)},
                timeout=10,
            ).raise_for_status().json()
            time.sleep(0.4)  # let A run alone before B joins the batch
            rb = client.post(
                f"{base}/api/generate",
                json={"prompt": "shift overlap test", "seed": 4202,
                      "length": 36, "required_phrase": cs_b.required_text,
                      "forbidden_phrases": list(cs_b.forbidden_texts)},
                timeout=10,
            ).raise_for_status().json()

            seq_a = drain(client, base, ra["request_id"])
            seq_b = drain(client, base, rb["request_id"])

        ids_a = [t["token_id"] for t in seq_a]
        ref_a = reference_constrained(4101, "duty handover note", 36, cs_a)
        ok_a = ids_a == ref_a
        print(f"[constrained-mixed] A {ra['request_id']}: "
              f"{'PASS' if ok_a else 'FAIL'} solo/mixed identity "
              f"({len(ids_a)} tokens)")
        if not ok_a:
            failures.append("constrained mixed batch A mismatch")
        check_constraints(ids_a, cs_a, "constrained-mixed-A", failures)

        ids_b = [t["token_id"] for t in seq_b]
        ref_b = reference_constrained(4202, "shift overlap test", 36, cs_b)
        ok_b = ids_b == ref_b
        print(f"[constrained-mixed] B {rb['request_id']}: "
              f"{'PASS' if ok_b else 'FAIL'} solo/mixed identity "
              f"({len(ids_b)} tokens)")
        if not ok_b:
            failures.append("constrained mixed batch B mismatch")
        check_constraints(ids_b, cs_b, "constrained-mixed-B", failures)

        # 5b. Rejection with a Chinese reason and no order accepted.
        with httpx.Client() as client:
            bad = client.post(
                f"{base}/api/generate",
                json={"prompt": "duty note", "seed": 1, "length": 2,
                      "required_phrase": "shift handover complete"},
                timeout=10,
            )
            detail = bad.json().get("detail", "") if bad.status_code == 400 else ""
            ok_reject = bad.status_code == 400 and "长度" in detail
            print(f"[constrained-reject] status={bad.status_code} "
                  f"reason={detail[:80]!r} -> {'PASS' if ok_reject else 'FAIL'}")
            if not ok_reject:
                failures.append("infeasible constrained order not rejected")

        # 5c. Hard kill mid-generation of a constrained request.
        cs_c = build_constraints("shift handover complete",
                                 ["legacy deprecated", "clear status"])
        prompt_c, seed_c, length_c = "duty handover hard restart", 5151, 60
        with httpx.Client() as client:
            r5 = client.post(
                f"{base}/api/generate",
                json={"prompt": prompt_c, "seed": seed_c, "length": length_c,
                      "required_phrase": cs_c.required_text,
                      "forbidden_phrases": list(cs_c.forbidden_texts)},
                timeout=10,
            ).raise_for_status().json()
            rid5 = r5["request_id"]
            saved = 0
            deadline = time.time() + 15
            while time.time() < deadline:
                saved = client.get(
                    f"{base}/api/requests/{rid5}", timeout=5
                ).json()["saved_tokens"]
                if saved >= 4:
                    break
                time.sleep(0.02)
            assert saved < length_c, "constrained request finished too early"
            before_c = client.get(
                f"{base}/api/requests/{rid5}/tokens",
                params={"after_seq": 0}, timeout=5,
            ).json()["tokens"]
            cursor_c = before_c[-1]["seq"]
            print(f"[constrained-hard-restart] SIGKILL at {cursor_c} saved "
                  f"tokens (of {length_c}) for {rid5}")

        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=20)
        proc = start_server(data_dir, port)

        with httpx.Client() as client:
            untouched_c = client.get(
                f"{base}/api/requests/{rid5}/tokens",
                params={"after_seq": 0}, timeout=5,
            ).json()["tokens"]
            ok_untouched = untouched_c == before_c
            print(f"[constrained-hard-restart] saved prefix unchanged: "
                  f"{'PASS' if ok_untouched else 'FAIL'}")
            if not ok_untouched:
                failures.append("constrained restart changed saved tokens")

            rest_c = drain(client, base, rid5, after_seq=cursor_c)
            all_c = before_c + rest_c
            all_ids_c = [t["token_id"] for t in all_c]
            all_seq_c = [t["seq"] for t in all_c]
            ref_c = reference_constrained(seed_c, prompt_c, length_c, cs_c)
            ok_seq_c = all_seq_c == list(range(1, length_c + 1))
            ok_ids_c = all_ids_c == ref_c
            print(f"[constrained-hard-restart] seq continuity: "
                  f"{'PASS' if ok_seq_c else 'FAIL'}; token identity vs "
                  f"uninterrupted constrained run: "
                  f"{'PASS' if ok_ids_c else 'FAIL'}")
            if not ok_seq_c:
                failures.append("constrained hard-restart seq gap/dup")
            if not ok_ids_c:
                failures.append("constrained hard-restart token mismatch")
            check_constraints(all_ids_c, cs_c,
                              "constrained-hard-restart", failures)
    finally:
        if proc.poll() is None:
            os.kill(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    print("\n=== SMOKE RESULT ===")
    if failures:
        print("FAIL:", "; ".join(failures))
        sys.exit(1)
    print("ALL PASS")


if __name__ == "__main__":
    main()
