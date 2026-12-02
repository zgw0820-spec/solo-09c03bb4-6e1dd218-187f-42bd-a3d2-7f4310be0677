"""Phrase constraints for constrained continuation generation.

The trial page lets an operator attach **one** required phrase (1-4 words
from the fixed vocabulary) and up to **three** forbidden phrases (each
1-4 vocabulary words). Constraints apply to the *generated segment only*;
the prompt is merely primed through the RNN and never checked.

Decoding contract (see scheduler)
---------------------------------
At every generation step the scheduler:

1. runs the shared batched RNN forward and gets model probabilities;
2. asks :class:`FeasibilityTable` for the token ids that still leave a
   completion of the exact remaining length satisfying every constraint
   (a small Aho-Corasick automaton tracks forbidden matches, a KMP state
   tracks the single required phrase, and a bottom-up boolean DP decides
   exact-length feasibility);
3. renormalizes the model probabilities over exactly those kept ids;
4. makes one ``Generator.choice`` call on the request's own RNG.

Because every sampled token is kept only when the DP guarantees a valid
completion, every finished sequence necessarily contains the required
phrase and contains no forbidden phrase -- regardless of the random draws.
The filtering is a pure function of ``(constraints, prefix state, remaining
length)`` and of the model probabilities, which themselves are
batch-shape independent (see :mod:`app.model`), so solo / mixed-batch /
restarted runs with the same input and seed produce the same token ids.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .vocab import ID_TO_TOKEN, TOKEN_TO_ID, VOCAB_SIZE, _TOKEN_RE

MAX_PHRASE_WORDS = 4
MAX_FORBIDDEN_PHRASES = 3

# Matcher state is the tuple ``(forbidden_ac_state, required_kmp_q,
# required_seen)``. It is tiny (a handful of automaton nodes and <=4 KMP
# positions) and is fully reconstructable by replaying saved tokens.
MatchState = tuple[int, int, bool]


class ConstraintError(ValueError):
    """Phrase text violates the syntax / vocabulary rules (HTTP 400)."""


class InfeasibleError(ValueError):
    """The constraints cannot be met at the requested length (HTTP 400)."""


# ---------------------------------------------------------------------------
# Parsing / validation
# ---------------------------------------------------------------------------

def parse_phrase(text: str, *, label: str) -> list[int]:
    """Parse one phrase into vocabulary ids.

    Rules (enforced here and surfaced as a Chinese reason): the phrase is
    made of 1-4 whitespace/punctuation-separated words, every word must be
    an entry of the fixed vocabulary (the reserved ``<pad>``/``<unk>`` ids
    are not valid phrase words).
    """
    if text is None:
        raise ConstraintError(f"{label}不能为空")
    if not isinstance(text, str):
        raise ConstraintError(f"{label}必须是文本")
    raw = text.strip()
    if not raw:
        raise ConstraintError(f"{label}不能为空；每条短语由 1～4 个词组成")

    ids: list[int] = []
    for match in _TOKEN_RE.finditer(raw):
        piece = match.group(0).lower()
        tid = TOKEN_TO_ID.get(piece)
        if tid is None or tid <= 1:  # 0=<pad>, 1=<unk> are reserved
            raise ConstraintError(
                f"{label}中的词「{match.group(0)}」不在现有词表中；"
                f"每条短语只能由词表里的 {MAX_PHRASE_WORDS} 个以内的词组成"
            )
        ids.append(int(tid))

    if not (1 <= len(ids) <= MAX_PHRASE_WORDS):
        raise ConstraintError(
            f"{label}「{raw}」包含 {len(ids)} 个词；每条短语只能由 "
            f"1～{MAX_PHRASE_WORDS} 个词组成"
        )
    return ids


@dataclass(frozen=True)
class ConstraintSet:
    """Parsed constraints for one generation request."""

    required: tuple[int, ...] | None
    forbidden: tuple[tuple[int, ...], ...]
    required_text: str | None = None
    forbidden_texts: tuple[str, ...] = ()
    _pi: tuple[int, ...] = field(default=(), init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_pi", self._build_kmp_pi())

    @property
    def is_empty(self) -> bool:
        return self.required is None and not self.forbidden

    @property
    def initial_state(self) -> MatchState:
        return (0, 0, self.required is None)

    def to_payload(self) -> dict:
        """JSON-serializable form stored in the requests table."""
        return {
            "required_ids": list(self.required) if self.required is not None else None,
            "forbidden_ids": [list(p) for p in self.forbidden],
            "required_text": self.required_text,
            "forbidden_texts": list(self.forbidden_texts),
        }

    @classmethod
    def from_payload(cls, payload: dict | None) -> "ConstraintSet | None":
        if not payload:
            return None
        req = payload.get("required_ids")
        forb = payload.get("forbidden_ids") or []
        cs = cls(
            required=tuple(int(i) for i in req) if req else None,
            forbidden=tuple(tuple(int(i) for i in p) for p in forb),
            required_text=payload.get("required_text"),
            forbidden_texts=tuple(payload.get("forbidden_texts") or ()),
        )
        return cs if not cs.is_empty else None

    # -- matching -----------------------------------------------------------
    def _build_kmp_pi(self) -> tuple[int, ...]:
        if self.required is None:
            return ()
        pat = list(self.required)
        pi = [0] * len(pat)
        for i in range(1, len(pat)):
            j = pi[i - 1]
            while j > 0 and pat[i] != pat[j]:
                j = pi[j - 1]
            if pat[i] == pat[j]:
                j += 1
            pi[i] = j
        return tuple(pi)

    def advance(self, state: MatchState, tid: int) -> MatchState | None:
        """Return the matcher state after appending ``tid``.

        Returns ``None`` if the token completes a forbidden phrase (such a
        token is never admissible).
        """
        f_state, rq, seen = state
        ac = _forbidden_ac(self.forbidden)
        nf = ac.go[f_state][int(tid)]
        if ac.bad[nf]:
            return None

        if self.required is None:
            return (nf, 0, True)

        pat = self.required
        pi = self._pi
        q = rq
        while q > 0 and pat[q] != tid:
            q = pi[q - 1]
        if pat[q] == tid:
            q += 1
        if q == len(pat):
            # Required phrase just completed: mark it and fold the KMP
            # state through the border so overlapping occurrences keep
            # matching (e.g. "a a" inside "a a a").
            seen = True
            q = pi[-1]
        return (nf, q, seen)


def build_constraints(
    required_text: str | None,
    forbidden_texts: list[str] | tuple[str, ...] | None,
) -> ConstraintSet:
    """Validate raw page input and build a :class:`ConstraintSet`."""
    required: tuple[int, ...] | None = None
    req_display: str | None = None
    if required_text is not None and str(required_text).strip():
        ids = parse_phrase(str(required_text), label="必含短语")
        required = tuple(ids)
        req_display = str(required_text).strip()

    raw_forbidden = list(forbidden_texts or [])
    # Drop blanks, keep order, de-duplicate identical phrases.
    seen_texts: set[str] = set()
    cleaned: list[str] = []
    for text in raw_forbidden:
        if text is None or not str(text).strip():
            continue
        key = " ".join(str(text).split())
        if key in seen_texts:
            continue
        seen_texts.add(key)
        cleaned.append(str(text).strip())
    if len(cleaned) > MAX_FORBIDDEN_PHRASES:
        raise ConstraintError(
            f"禁用短语最多 {MAX_FORBIDDEN_PHRASES} 条，当前填写了 {len(cleaned)} 条"
        )

    forbidden_ids: list[tuple[int, ...]] = []
    forbidden_display: list[str] = []
    for idx, text in enumerate(cleaned, start=1):
        ids = parse_phrase(text, label=f"第 {idx} 条禁用短语")
        forbidden_ids.append(tuple(ids))
        forbidden_display.append(text.strip())

    return ConstraintSet(
        required=required,
        forbidden=tuple(forbidden_ids),
        required_text=req_display,
        forbidden_texts=tuple(forbidden_display),
    )


# ---------------------------------------------------------------------------
# Aho-Corasick automaton for the (at most three) forbidden phrases
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _ForbiddenAC:
    go: tuple[tuple[int, ...], ...]
    bad: tuple[bool, ...]


_AC_CACHE: dict[tuple[tuple[int, ...], ...], _ForbiddenAC] = {}


def _forbidden_ac(patterns: tuple[tuple[int, ...], ...]) -> _ForbiddenAC:
    cached = _AC_CACHE.get(patterns)
    if cached is not None:
        return cached

    transitions: list[dict[int, int]] = [{}]
    fail = [0]
    bad = [False]

    for pat in patterns:
        node = 0
        for tid in pat:
            nxt = transitions[node].get(tid)
            if nxt is None:
                nxt = len(transitions)
                transitions[node][tid] = nxt
                transitions.append({})
                fail.append(0)
                bad.append(False)
            node = nxt
        bad[node] = True

    size = len(transitions)
    go = [[0] * VOCAB_SIZE for _ in range(size)]
    queue: deque[int] = deque()
    for tid, child in transitions[0].items():
        fail[child] = 0
        go[0][tid] = child
        queue.append(child)

    while queue:
        u = queue.popleft()
        if bad[fail[u]]:
            bad[u] = True
        for tid in range(VOCAB_SIZE):
            v = transitions[u].get(tid)
            if v is not None:
                fail[v] = go[fail[u]][tid]
                go[u][tid] = v
                queue.append(v)
            else:
                go[u][tid] = go[fail[u]][tid]

    ac = _ForbiddenAC(
        go=tuple(tuple(row) for row in go),
        bad=tuple(bad),
    )
    _AC_CACHE[patterns] = ac
    return ac


# ---------------------------------------------------------------------------
# Exact-length feasibility table + per-step filtering
# ---------------------------------------------------------------------------

class FeasibilityTable:
    """Boolean DP ``can[r][state]``: a valid completion of exactly ``r``
    more tokens exists from ``state``.

    The state space is the cartesian product of AC nodes, KMP positions and
    the required-seen flag -- at most a few hundred states even for the
    maximum phrase sizes -- so the whole table for ``length`` is cheap.
    """

    def __init__(self, cs: ConstraintSet, length: int):
        self.cs = cs
        self.length = int(length)
        ac = _forbidden_ac(cs.forbidden)
        self.ac_size = len(ac.go)
        self.k = len(cs.required) if cs.required is not None else 0
        self.q_states = max(self.k, 1)  # KMP q lives in 0..k-1 after fold
        # Encoded state index: ((f * q_states + q) * 2 + seen)
        self.n_states = self.ac_size * self.q_states * 2
        self.initial = self.encode(cs.initial_state)

        # Precompute the transition target (encoded index, or -1 when the
        # token completes a forbidden phrase) for every state/token.
        self.trans: list[tuple[int, ...]] = []
        for idx in range(self.n_states):
            state = self.decode(idx)
            row = []
            for tid in range(VOCAB_SIZE):
                ns = cs.advance(state, tid)
                row.append(-1 if ns is None else self.encode(ns))
            self.trans.append(tuple(row))

        # can[0][idx] == required already satisfied.
        can0 = [False] * self.n_states
        for idx in range(self.n_states):
            can0[idx] = bool(self.decode(idx)[2])
        self.can: list[list[bool]] = [can0]
        prev = can0
        for _r in range(1, self.length + 1):
            cur = [False] * self.n_states
            for idx in range(self.n_states):
                row = self.trans[idx]
                for target in row:
                    if target >= 0 and prev[target]:
                        cur[idx] = True
                        break
            self.can.append(cur)
            prev = cur

    def encode(self, state: MatchState) -> int:
        f, q, seen = state
        return ((int(f) * self.q_states + int(q)) * 2 + (1 if seen else 0))

    def decode(self, idx: int) -> MatchState:
        seen = bool(idx & 1)
        q = (idx >> 1) % self.q_states
        f = (idx >> 1) // self.q_states
        return (f, q, seen)

    def initial_feasible(self) -> bool:
        return bool(self.can[self.length][self.initial])

    def can_finish(self, state: MatchState, steps_left: int) -> bool:
        r = max(0, min(int(steps_left), self.length))
        return bool(self.can[r][self.encode(state)])

    def allowed_ids(self, state: MatchState, remaining_after: int) -> list[int]:
        """Token ids that keep an exact-length valid completion.

        ``remaining_after`` is the number of tokens generated *after* the
        candidate token (i.e. length - position_of_candidate - 1).
        """
        idx = self.encode(state)
        table = self.can[max(0, min(int(remaining_after), self.length))]
        row = self.trans[idx]
        return [tid for tid, target in enumerate(row)
                if target >= 0 and table[target]]


def preflight(cs: ConstraintSet, length: int) -> str | None:
    """Return a Chinese rejection reason, or ``None`` when orderable."""
    if cs.is_empty:
        return None
    table = FeasibilityTable(cs, length)
    if table.initial_feasible():
        return None

    # Pinpoint the most likely cause for an actionable message.
    if cs.required is not None and length < len(cs.required):
        return (
            f"无法接单：指定长度为 {length} 个 token，而必含短语"
            f"「{cs.required_text}」有 {len(cs.required)} 个词，"
            f"长度不足以容纳该短语。请加大生成长度或缩短必含短语。"
        )

    req_ids = cs.required or ()
    for fb in cs.forbidden:
        for start in range(0, max(0, len(req_ids) - len(fb) + 1)):
            if tuple(req_ids[start:start + len(fb)]) == fb:
                fb_text = _phrase_text(cs.forbidden_texts, fb)
                return (
                    f"无法接单：必含短语「{cs.required_text}」本身包含禁用短语"
                    f"「{fb_text}」，二者不可能同时满足。请调整短语后重新提交。"
                )

    if cs.required is not None and length == len(cs.required):
        # The whole output must equal the required phrase; walk it through
        # the forbidden automaton to name the conflicting banned phrase.
        state = cs.initial_state
        for tid in cs.required:
            nxt = cs.advance(state, tid)
            if nxt is None:
                return (
                    f"无法接单：长度 {length} 恰好等于必含短语的词数，续文只能是"
                    f"「{cs.required_text}」，但该短语触发了禁用短语约束。"
                    f"请放宽禁用短语或加长生成。"
                )
            state = nxt

    parts = []
    if cs.required_text:
        parts.append(f"必含短语「{cs.required_text}」")
    if cs.forbidden_texts:
        parts.append("禁用短语「" + "」「".join(cs.forbidden_texts) + "」")
    return (
        f"无法接单：在恰好 {length} 个 token 的续文中，{'与'.join(parts)}"
        f"的约束组合不存在合法序列（约束无解）。请放宽长度或调整短语。"
    )


def _phrase_text(texts: tuple[str, ...], ids: tuple[int, ...]) -> str:
    wanted = " ".join(ID_TO_TOKEN[i] for i in ids)
    for text in texts:
        if " ".join(str(text).split()).lower() == wanted:
            return text
    return wanted


# ---------------------------------------------------------------------------
# Sampling helper shared by the scheduler and the straight-line reference
# ---------------------------------------------------------------------------

def choose_constrained_token(
    probs_row: np.ndarray,
    solver: FeasibilityTable,
    state: MatchState,
    remaining_after: int,
    rng: np.random.Generator,
) -> tuple[int, MatchState, list[int]]:
    """Filter -> renormalize -> one RNG choice -> advance matcher.

    Returns the sampled token id, the new matcher state and the kept ids
    (the kept list is useful to tests/debugging).
    """
    kept = solver.allowed_ids(state, remaining_after)
    if not kept:
        raise RuntimeError(
            "constraint filter found no admissible token despite a feasible "
            "prefix; this is an invariant violation"
        )
    p = probs_row[np.asarray(kept, dtype=np.int64)].astype(np.float64)
    total = float(p.sum())
    if not np.isfinite(total) or total <= 0.0:
        # Extremely defensive: softmax probs are always positive in practice.
        p = np.full(len(kept), 1.0 / len(kept), dtype=np.float64)
    else:
        p = p / total
    tid = int(rng.choice(len(kept), p=p))
    chosen = kept[tid]
    new_state = solver.cs.advance(state, chosen)
    if new_state is None:  # pragma: no cover - guarded by the DP
        raise RuntimeError("sampled token unexpectedly completed a forbidden phrase")
    return chosen, new_state, kept
