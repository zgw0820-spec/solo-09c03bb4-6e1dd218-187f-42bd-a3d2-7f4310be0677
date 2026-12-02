"""Tests for phrase-constrained generation.

Covers the new contract on top of the baseline determinism guarantees:

* phrase parsing / vocabulary / 1-4 words / max three forbidden phrases;
* up-front rejection (HTTP 400 + Chinese reason) when no exact-length
  continuation can satisfy the constraints -- and no order row is created;
* the per-step filter -> renormalize -> sample loop really yields sequences
  containing the required phrase and excluding every forbidden phrase,
  including self-overlapping / shared-word phrase overlaps;
* same input+seed gives the same token sequence in a solo run, inside a
  heterogeneous mixed batch (different constraints per request) and after
  a simulated process restart that replays the saved prefix.
"""

import os
import sys
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.constraints import (  # noqa: E402
    ConstraintError,
    FeasibilityTable,
    build_constraints,
    choose_constrained_token,
    parse_phrase,
    preflight,
)
from app.db import FLUSH_EVERY  # noqa: E402
from app.model import RNNState, build_weights, forward, save_weights  # noqa: E402
from app.vocab import TOKEN_TO_ID, encode  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

@pytest.fixture()
def data_dir(tmp_path, monkeypatch):
    d = tmp_path / "data"
    d.mkdir()
    save_weights(str(d / "weights.npz"), build_weights())
    monkeypatch.setenv("APP_DATA_DIR", str(d))
    monkeypatch.setenv("APP_WEIGHTS_PATH", str(d / "weights.npz"))
    return d


def make_client(data_dir):
    from app.main import create_app

    app = create_app(
        data_dir=str(data_dir),
        weights_path=str(data_dir / "weights.npz"),
    )
    return TestClient(app)


def drain(client, request_id, after_seq=0):
    """Long-poll until done; return all token dicts seen from after_seq."""
    seen = []
    while True:
        resp = client.get(
            f"/api/requests/{request_id}/tokens",
            params={"after_seq": after_seq, "wait": 3},
        )
        assert resp.status_code == 200
        data = resp.json()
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
    """Straight-line reference of the constrained decoding contract.

    Uses the same pure filter/renormalize/sample helper as the scheduler
    (just as the baseline reference reuses ``forward``), but drives the
    loop independently with its own RNG and matcher.
    """
    weights = build_weights()
    rng = np.random.default_rng(seed)
    state = RNNState.initial(1)
    for tid in encode(prompt):  # prompt priming consumes no RNG
        state.prev = np.array([tid], dtype=np.int64)
        forward(weights, state)
    solver = FeasibilityTable(cs, length)
    matcher = cs.initial_state
    out: list[int] = []
    for pos in range(length):
        probs = forward(weights, state)
        tid, matcher, _kept = choose_constrained_token(
            probs[0], solver, matcher, length - pos - 1, rng
        )
        out.append(tid)
        state.prev = np.array([tid], dtype=np.int64)
    return out


def reference_unconstrained(seed: int, prompt: str, length: int) -> list[int]:
    weights = build_weights()
    rng = np.random.default_rng(seed)
    state = RNNState.initial(1)
    for tid in encode(prompt):
        state.prev = np.array([tid], dtype=np.int64)
        forward(weights, state)
    out = []
    for _ in range(length):
        probs = forward(weights, state)
        token = int(rng.choice(probs.shape[-1], p=probs[0]))
        out.append(token)
        state.prev = np.array([token], dtype=np.int64)
    return out


def contains_phrase(ids: list[int], phrase: list[int] | tuple[int, ...]) -> bool:
    p = list(phrase)
    if not p or len(ids) < len(p):
        return False
    return any(ids[i:i + len(p)] == p for i in range(len(ids) - len(p) + 1))


def assert_satisfies(ids: list[int], cs) -> None:
    if cs.required is not None:
        assert contains_phrase(ids, cs.required), (
            f"required phrase {cs.required} missing from {ids}"
        )
    for fb in cs.forbidden:
        assert not contains_phrase(ids, fb), (
            f"forbidden phrase {fb} appears in {ids}"
        )


def phrase_ids(text: str) -> list[int]:
    return parse_phrase(text, label="test phrase")


# ---------------------------------------------------------------------------
# Parsing / validation / preflight (pure unit tests)
# ---------------------------------------------------------------------------

def test_parse_phrase_accepts_1_to_4_vocab_words():
    assert parse_phrase("shift handover complete", label="必含") == [
        TOKEN_TO_ID["shift"], TOKEN_TO_ID["handover"], TOKEN_TO_ID["complete"]
    ]
    assert parse_phrase("Duty", label="必含") == [TOKEN_TO_ID["duty"]]
    assert parse_phrase("the a an this", label="x") == [
        TOKEN_TO_ID[w] for w in ("the", "a", "an", "this")
    ]


def test_parse_phrase_rejects_unknown_and_bad_counts():
    with pytest.raises(ConstraintError, match="不在现有词表"):
        parse_phrase("shift handover zzz", label="必含短语")
    with pytest.raises(ConstraintError, match="1～4"):
        parse_phrase("the a an this that", label="必含短语")  # 5 words
    with pytest.raises(ConstraintError, match="不能为空"):
        parse_phrase("   ", label="必含短语")
    with pytest.raises(ConstraintError, match="不在现有词表"):
        parse_phrase("note123", label="禁用短语")  # digits are not words


def test_build_constraints_caps_forbidden_and_dedupes():
    cs = build_constraints(
        "run", ["stop", "save", "stop", "", "load"]
    )
    assert cs.required == (TOKEN_TO_ID["run"],)
    assert len(cs.forbidden) == 3  # duplicate "stop" collapsed, blank dropped
    with pytest.raises(ConstraintError, match="最多 3 条"):
        build_constraints(None, ["the", "a", "an", "this"])


def test_preflight_detects_length_and_conflict():
    # Required 3-word phrase cannot fit in length 2.
    cs = build_constraints("shift handover complete", None)
    reason = preflight(cs, 2)
    assert reason is not None and "长度" in reason

    # Required phrase itself contains a forbidden phrase -> impossible.
    cs = build_constraints("not good", ["not"])
    reason = preflight(cs, 20)
    assert reason is not None and "禁用短语" in reason

    # The same conflict via a longer overlap.
    cs = build_constraints("legacy deprecated", ["deprecated"])
    assert preflight(cs, 10) is not None

    # A one-word forbidden phrase that is a word inside the required phrase.
    cs = build_constraints("all systems clear", ["systems"])
    reason = preflight(cs, 24)
    assert reason is not None and "禁用短语" in reason

    # Feasible configurations pass.
    cs = build_constraints("shift handover complete",
                           ["legacy deprecated", "obsolete"])
    assert preflight(cs, 40) is None
    assert preflight(build_constraints(None, ["old"]), 5) is None
    assert preflight(build_constraints(None, None), 10) is None


# ---------------------------------------------------------------------------
# Pure decoding invariants over many seeds and overlap shapes
# ---------------------------------------------------------------------------

OVERLAP_CASES = [
    ("shift handover complete", ["legacy deprecated", "obsolete"], 40),
    ("a a", ["good model", "not"], 30),            # self-overlapping req
    ("new model", ["old model"], 36),               # shared trailing word
    # Forbidden "clear status" can cross the required phrase's tail
    # ("...systems clear" followed by "status"): the automaton must track
    # the overlap across the phrase boundary while still placing the req.
    ("all systems clear", ["clear status", "standby"], 24),
    ("duty", ["duty roster"], 20),                  # req is prefix of a forbidden
]


@pytest.mark.parametrize("req_text,fb_texts,length", OVERLAP_CASES)
@pytest.mark.parametrize("seed", [1, 42, 2026])
def test_constrained_reference_always_satisfies_and_is_deterministic(
        req_text, fb_texts, length, seed):
    cs = build_constraints(req_text, fb_texts)
    # Every chosen token along the straight-line loop must respect the
    # contract; run twice to prove the pure loop is a deterministic function
    # of (seed, prompt, constraints, length).
    ids1 = reference_constrained(seed, "duty handover note", length, cs)
    ids2 = reference_constrained(seed, "duty handover note", length, cs)
    assert ids1 == ids2
    assert len(ids1) == length
    assert_satisfies(ids1, cs)


def test_filter_never_empty_along_generation():
    cs = build_constraints("shift handover complete", ["legacy deprecated"])
    solver = FeasibilityTable(cs, 25)
    assert solver.initial_feasible()
    # Walk the DP's own allowed sets for every step of a deterministic run
    # and assert the invariant used by the scheduler.
    weights = build_weights()
    rng = np.random.default_rng(7)
    state = RNNState.initial(1)
    for tid in encode("handover shift note"):
        state.prev = np.array([tid], dtype=np.int64)
        forward(weights, state)
    matcher = cs.initial_state
    for pos in range(25):
        probs = forward(weights, state)
        kept = solver.allowed_ids(matcher, 25 - pos - 1)
        assert kept, f"empty filter at pos {pos}"
        tid, matcher, _ = choose_constrained_token(
            probs[0], solver, matcher, 25 - pos - 1, rng
        )
        assert tid in kept
        state.prev = np.array([tid], dtype=np.int64)


# ---------------------------------------------------------------------------
# HTTP API: rejection with reason and no order created
# ---------------------------------------------------------------------------

def test_api_rejects_invalid_and_infeasible_orders(data_dir):
    with make_client(data_dir) as client:
        before = len(client.get("/api/requests").json())

        def post(payload):
            return client.post("/api/generate", json=payload)

        r = post({"prompt": "duty note", "seed": 1, "length": 2,
                  "required_phrase": "shift handover complete"})
        assert r.status_code == 400
        assert "长度" in r.json()["detail"]

        r = post({"prompt": "duty note", "seed": 1, "length": 20,
                  "required_phrase": "not good",
                  "forbidden_phrases": ["not"]})
        assert r.status_code == 400
        assert "禁用短语" in r.json()["detail"]

        r = post({"prompt": "duty note", "seed": 1, "length": 20,
                  "required_phrase": "shift zzz"})
        assert r.status_code == 400
        assert "词表" in r.json()["detail"]

        r = post({"prompt": "duty note", "seed": 1, "length": 20,
                  "required_phrase": "the a an this that"})
        assert r.status_code == 400
        assert "1～4" in r.json()["detail"]

        r = post({"prompt": "duty note", "seed": 1, "length": 20,
                  "forbidden_phrases": ["the", "a", "an", "this"]})
        assert r.status_code == 400
        assert "最多 3" in r.json()["detail"]

        # A phrase that is only punctuation/digits is rejected too.
        r = post({"prompt": "duty note", "seed": 1, "length": 20,
                  "forbidden_phrases": ["!!!"]})
        assert r.status_code == 400

        after = len(client.get("/api/requests").json())
        assert after == before, "rejected orders must not create rows"


def test_constraints_apply_to_generated_segment_only(data_dir):
    # The prompt itself contains the required phrase, but constraints never
    # inspect prompt tokens: a 1-token generated segment cannot hold a
    # 3-word required phrase, so the order must still be rejected.
    with make_client(data_dir) as client:
        r = client.post("/api/generate", json={
            "prompt": "shift handover complete", "seed": 1, "length": 1,
            "required_phrase": "shift handover complete",
        })
        assert r.status_code == 400
        assert "长度" in r.json()["detail"]

    # Conversely, a prompt sharing words with a forbidden phrase is fine as
    # long as the generated segment itself avoids it.
    cs = build_constraints("run", ["shift handover"])
    ids = reference_constrained(11, "shift handover complete note", 12, cs)
    assert_satisfies(ids, cs)


def test_api_accepts_alias_field_names_and_vocab_endpoint(data_dir):
    with make_client(data_dir) as client:
        r = client.get("/api/vocab")
        assert r.status_code == 200
        vocab = r.json()
        assert vocab["max_phrase_words"] == 4
        assert vocab["max_forbidden_phrases"] == 3
        assert "shift" in vocab["words"] and "deprecated" in vocab["words"]

        # Aliases used by alternative trial clients.
        r = client.post("/api/generate", json={
            "prompt": "duty handover", "seed": 5, "length": 16,
            "must_include": "run", "banned_phrases": ["stop"],
        })
        assert r.status_code == 200, r.text
        rid = r.json()["request_id"]
        seen = drain(client, rid)
        cs = build_constraints("run", ["stop"])
        assert_satisfies([t["token_id"] for t in seen], cs)
        info = client.get(f"/api/requests/{rid}").json()
        assert info["constraints"]["required_phrase"] == "run"
        assert info["constraints"]["forbidden_phrases"] == ["stop"]


# ---------------------------------------------------------------------------
# End-to-end identity: solo vs heterogeneous mixed batch
# ---------------------------------------------------------------------------

def test_solo_constrained_matches_reference(data_dir):
    cs = build_constraints("shift handover complete",
                          ["legacy deprecated", "obsolete"])
    prompt, seed, length = "the duty handover note reads", 777, 36
    with make_client(data_dir) as client:
        r = client.post("/api/generate", json={
            "prompt": prompt, "seed": seed, "length": length,
            "required_phrase": cs.required_text,
            "forbidden_phrases": list(cs.forbidden_texts),
        })
        assert r.status_code == 200, r.text
        rid = r.json()["request_id"]
        seen = drain(client, rid)
        ids = [t["token_id"] for t in seen]
        assert len(ids) == length
        assert ids == reference_constrained(seed, prompt, length, cs)
        assert_satisfies(ids, cs)
        assert [t["seq"] for t in seen] == list(range(1, length + 1))


def test_mixed_batch_different_constraints_matches_solo(data_dir):
    cases = [
        {
            "prompt": "duty handover note", "seed": 101, "length": 30,
            "cs": build_constraints("shift handover complete",
                                    ["legacy deprecated"]),
        },
        {
            "prompt": "server batch restart", "seed": 202, "length": 30,
            "cs": build_constraints("all systems clear",
                                    ["obsolete", "retired"]),
        },
        {
            "prompt": "the model continues", "seed": 303, "length": 30,
            "cs": None,  # unconstrained request sharing the batch
        },
    ]
    with make_client(data_dir) as client:
        r1 = client.post("/api/generate", json=_payload(cases[0]))
        assert r1.status_code == 200, r1.text
        rid1 = r1.json()["request_id"]
        time.sleep(0.3)  # let request 1 run alone for a few ticks

        r2 = client.post("/api/generate", json=_payload(cases[1]))
        assert r2.status_code == 200, r2.text
        rid2 = r2.json()["request_id"]
        r3 = client.post("/api/generate", json=_payload(cases[2]))
        assert r3.status_code == 200, r3.text
        rid3 = r3.json()["request_id"]

        results = {rid: [t["token_id"] for t in drain(client, rid)]
                   for rid in (rid1, rid2, rid3)}

    ids1 = results[rid1]
    assert ids1 == reference_constrained(
        101, cases[0]["prompt"], 30, cases[0]["cs"])
    assert_satisfies(ids1, cases[0]["cs"])

    ids2 = results[rid2]
    assert ids2 == reference_constrained(
        202, cases[1]["prompt"], 30, cases[1]["cs"])
    assert_satisfies(ids2, cases[1]["cs"])

    ids3 = results[rid3]
    assert ids3 == reference_unconstrained(303, cases[2]["prompt"], 30)


def _payload(case: dict) -> dict:
    body = {"prompt": case["prompt"], "seed": case["seed"],
            "length": case["length"]}
    cs = case["cs"]
    if cs is not None:
        body["required_phrase"] = cs.required_text
        body["forbidden_phrases"] = list(cs.forbidden_texts)
    return body


# ---------------------------------------------------------------------------
# Restart mid-generation with constraints
# ---------------------------------------------------------------------------

def test_restart_constrained_resumes_identically(data_dir):
    cs = build_constraints("shift handover complete",
                           ["legacy deprecated", "obsolete"])
    prompt, seed, length = "duty handover restart", 31337, 44

    with make_client(data_dir) as client:
        rid = client.post("/api/generate", json={
            "prompt": prompt, "seed": seed, "length": length,
            "required_phrase": cs.required_text,
            "forbidden_phrases": list(cs.forbidden_texts),
        }).json()["request_id"]

        deadline = time.time() + 15
        saved = 0
        while time.time() < deadline:
            saved = client.get(f"/api/requests/{rid}").json()["saved_tokens"]
            if saved >= FLUSH_EVERY:
                break
            time.sleep(0.05)
        assert saved >= FLUSH_EVERY
        before = client.get(
            f"/api/requests/{rid}/tokens", params={"after_seq": 0}
        ).json()["tokens"]
        cursor = before[-1]["seq"]
        assert cursor < length

    # === Fresh app = new process against the same volume database. ===
    with make_client(data_dir) as client:
        untouched = client.get(
            f"/api/requests/{rid}/tokens", params={"after_seq": 0}
        ).json()["tokens"]
        assert untouched == before  # durable prefix never recomputed

        rest = drain(client, rid, after_seq=cursor)
        combined = before + rest
        assert [t["seq"] for t in combined] == list(range(1, length + 1))
        ids = [t["token_id"] for t in combined]
        assert ids == reference_constrained(seed, prompt, length, cs)
        assert_satisfies(ids, cs)


def test_two_restarts_constrained_final_identity(data_dir):
    cs = build_constraints("all systems clear", ["deprecated"])
    prompt, seed, length = "persistent duty handover", 555, 40
    client = make_client(data_dir)
    client.__enter__()
    restarts = 0
    try:
        rid = client.post("/api/generate", json={
            "prompt": prompt, "seed": seed, "length": length,
            "required_phrase": cs.required_text,
            "forbidden_phrases": list(cs.forbidden_texts),
        }).json()["request_id"]

        collected = []
        cursor = 0
        deadline = time.time() + 60
        while time.time() < deadline:
            data = client.get(
                f"/api/requests/{rid}/tokens",
                params={"after_seq": cursor, "wait": 2},
            ).json()
            collected.extend(data["tokens"])
            if data["tokens"]:
                cursor = data["tokens"][-1]["seq"]
            if data["done"]:
                break
            if restarts < 2 and cursor >= (restarts + 1) * FLUSH_EVERY * 2:
                client.__exit__(None, None, None)
                client = make_client(data_dir)
                client.__enter__()
                restarts += 1

        assert restarts == 2
        seqs = [t["seq"] for t in collected]
        assert seqs == list(range(1, length + 1))
        ids = [t["token_id"] for t in collected]
        assert ids == reference_constrained(seed, prompt, length, cs)
        assert_satisfies(ids, cs)
    finally:
        try:
            client.__exit__(None, None, None)
        except Exception:
            pass
