"""FastAPI application: generation trial page plus JSON API."""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .constraints import (
    MAX_FORBIDDEN_PHRASES,
    MAX_PHRASE_WORDS,
    ConstraintError,
    build_constraints,
    preflight,
)
from .db import (
    STATUS_DONE,
    STATUS_FAILED,
    Store,
)
from .model import WEIGHTS_FILE, build_weights, save_weights
from .scheduler import Scheduler

log = logging.getLogger("uvicorn.error")


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    prompt: str = Field(min_length=1, max_length=2000)
    seed: int = Field(ge=0, le=2**63 - 1)
    length: int = Field(ge=1, le=512)
    # One optional required phrase and up to three forbidden phrases,
    # each a string of 1-4 fixed-vocabulary words. The validator below
    # also accepts the common alias spellings used by trial clients.
    required_phrase: str | None = Field(default=None, max_length=200)
    forbidden_phrases: list[str] | None = Field(default=None)

    @field_validator("forbidden_phrases", mode="before")
    @classmethod
    def _coerce_forbidden(cls, value):
        if value is None:
            return None
        if isinstance(value, str):
            return [value]
        if isinstance(value, (list, tuple)):
            return [str(v) for v in value]
        return value

    @model_validator(mode="before")
    @classmethod
    def _normalize_aliases(cls, data):
        if not isinstance(data, dict):
            return data

        def first_present(*keys):
            for key in keys:
                if key in data and data[key] is not None:
                    return data[key]
            return None

        # A nested {"constraints": {...}} object is accepted as well.
        nested = data.get("constraints")
        if isinstance(nested, dict):
            for key, value in nested.items():
                data.setdefault(key, value)

        if data.get("required_phrase") is None:
            value = first_present(
                "required_phrases", "must_include", "must_contain",
                "required", "include_phrase", "include", "required_text",
            )
            if isinstance(value, (list, tuple)):
                value = next((v for v in value if str(v).strip()), None)
            if value is not None:
                data["required_phrase"] = str(value)

        if data.get("forbidden_phrases") is None:
            value = first_present(
                "forbidden", "forbidden_phrase", "forbidden_texts",
                "banned_phrases", "banned", "ban_phrases",
                "exclude_phrases",
            )
            if value is not None:
                data["forbidden_phrases"] = (
                    value if isinstance(value, (list, tuple)) else [value]
                )
        return data


class GenerateResponse(BaseModel):
    request_id: str
    status: str


def _constraints_from_request(req: GenerateRequest):
    """Parse + validate the phrase fields; raise HTTP 400 on bad input."""
    try:
        return build_constraints(req.required_phrase, req.forbidden_phrases)
    except ConstraintError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _constraints_public(record) -> dict | None:
    payload = getattr(record, "constraints", None)
    if not payload:
        return None
    return {
        "required_phrase": payload.get("required_text"),
        "forbidden_phrases": payload.get("forbidden_texts") or [],
        "required_ids": payload.get("required_ids"),
        "forbidden_ids": payload.get("forbidden_ids") or [],
    }


def create_app(
    data_dir: str | os.PathLike | None = None,
    weights_path: str | os.PathLike | None = None,
) -> FastAPI:
    """Application factory.

    All paths are bound at construction time, so a fresh app (as built by a
    new process / restart) never inherits another instance's database.
    """
    data_path = Path(data_dir) if data_dir else Path(
        os.environ.get("APP_DATA_DIR", "/data")
    )
    weights = Path(weights_path) if weights_path else Path(
        os.environ.get(
            "APP_WEIGHTS_PATH",
            str(Path(__file__).resolve().parent / WEIGHTS_FILE),
        )
    )
    db_path = data_path / "generation.db"

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(level=logging.INFO)
        data_path.mkdir(parents=True, exist_ok=True)
        if not weights.exists():
            weights.parent.mkdir(parents=True, exist_ok=True)
            log.info("building deterministic weights at %s", weights)
            save_weights(str(weights), build_weights())
        store = Store(str(db_path))
        tick = float(os.environ.get("APP_TICK_INTERVAL", "0.05"))
        scheduler = Scheduler(store, str(weights), tick_interval=tick)
        scheduler.start()
        app.state.store = store
        app.state.scheduler = scheduler
        try:
            yield
        finally:
            scheduler.stop()
            store.close()

    application = FastAPI(title="Note Continuation Service",
                          lifespan=lifespan)

    @application.post("/api/generate", response_model=GenerateResponse)
    def create_generation(req: GenerateRequest):
        store: Store = application.state.store
        # Parse phrase syntax/vocabulary first (400 with a Chinese reason).
        constraints = _constraints_from_request(req)
        # Reject the order up front when no exact-length continuation can
        # satisfy every constraint. The scheduler's per-step filter enforces
        # the same feasibility invariant while generating.
        reason = preflight(constraints, req.length)
        if reason is not None:
            raise HTTPException(status_code=400, detail=reason)
        payload = constraints.to_payload() if not constraints.is_empty else None
        record = store.create_request(
            req.prompt, req.seed, req.length, constraints=payload
        )
        application.state.scheduler.notify_new_request()
        return GenerateResponse(request_id=record.request_id,
                                status=record.status)

    @application.get("/api/vocab")
    def get_vocab():
        """The fixed word list phrase inputs may be built from."""
        from .vocab import ID_TO_TOKEN, PAD, UNK, VOCAB_SIZE

        return {
            "vocab_size": VOCAB_SIZE,
            "words": [w for w in ID_TO_TOKEN if w not in (PAD, UNK)],
            "max_phrase_words": MAX_PHRASE_WORDS,
            "max_forbidden_phrases": MAX_FORBIDDEN_PHRASES,
        }

    @application.get("/api/requests/{request_id}")
    def get_request(request_id: str):
        store: Store = application.state.store
        rec = store.get_request(request_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="request not found")
        return {
            "request_id": rec.request_id,
            "prompt": rec.prompt,
            "seed": rec.seed,
            "length": rec.length,
            "status": rec.status,
            "saved_tokens": store.max_seq(request_id),
            "constraints": _constraints_public(rec),
        }

    @application.get("/api/requests")
    def list_requests():
        store: Store = application.state.store
        return [
            {
                "request_id": r.request_id,
                "prompt": r.prompt,
                "seed": r.seed,
                "length": r.length,
                "status": r.status,
                "saved_tokens": store.max_seq(r.request_id),
                "constraints": _constraints_public(r),
            }
            for r in store.list_requests()
        ]

    @application.get("/api/requests/{request_id}/tokens")
    def get_tokens(
        request_id: str,
        after_seq: int = Query(0, ge=0),
        wait: float = Query(0.0, ge=0.0, le=30.0),
    ):
        """Read saved tokens with seq > after_seq.

        With ``wait`` > 0 the call long-polls until new tokens arrive, so
        the web page can resume by simply re-issuing this call with the
        last seq it has seen: tokens are never duplicated or skipped.
        """
        store: Store = application.state.store
        rec = store.get_request(request_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="request not found")

        # Long-poll while the request is still alive (queued or running);
        # only done/failed requests may legitimately return no new tokens.
        if (wait and store.max_seq(request_id) <= after_seq
                and rec.status not in (STATUS_DONE, STATUS_FAILED)):
            store.wait_for_new_tokens(request_id, after_seq, min(wait, 10.0))

        # Read status and tokens in one consistent snapshot; a finished
        # request must expose every generated token, so if the worker's
        # final flush has not become visible yet we re-check briefly.
        deadline = time.monotonic() + (min(wait, 10.0) if wait else 0.0)
        while True:
            snapshot = store.read_snapshot(request_id, after_seq)
            if snapshot is None:  # deleted between the two checks
                raise HTTPException(status_code=404,
                                    detail="request not found")
            if (snapshot["status"] != STATUS_DONE
                    or store.max_seq(request_id) >= rec.length
                    or time.monotonic() >= deadline):
                break
            store.wait_for_new_tokens(
                request_id, after_seq,
                max(deadline - time.monotonic(), 0.01),
            )

        return {
            "request_id": request_id,
            "status": snapshot["status"],
            "next_after_seq": (snapshot["tokens"][-1]["seq"]
                               if snapshot["tokens"] else after_seq),
            "tokens": snapshot["tokens"],
            "done": snapshot["status"] == STATUS_DONE,
            "failed": snapshot["status"] == STATUS_FAILED,
        }

    @application.get("/", response_class=HTMLResponse)
    def index():
        return INDEX_HTML

    return application


# Module-level instance used by ``uvicorn app.main:app`` in the container.
app = create_app()


INDEX_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>笔记续写 · 试跑页</title>
<style>
  body { font-family: system-ui, "Segoe UI", sans-serif; margin: 2rem;
         max-width: 900px; color: #1a1a1a; }
  h1 { font-size: 1.4rem; }
  fieldset { border: 1px solid #ccc; border-radius: 8px; padding: 1rem;
             margin-bottom: 1rem; }
  label { display: inline-block; margin-right: 1rem; }
  input, textarea { font: inherit; padding: .35rem .5rem; }
  textarea { width: 100%; box-sizing: border-box; }
  button { padding: .45rem 1rem; font: inherit; cursor: pointer; }
  .out { white-space: pre-wrap; background: #f6f6f6; border-radius: 8px;
         padding: 1rem; min-height: 4rem; line-height: 1.6; }
  .meta { color: #555; font-size: .9rem; margin-top: .5rem; }
  .err { color: #b00020; }
  .seq { color: #888; font-size: .75rem; }
  .pill { display: inline-block; padding: .1rem .5rem; border-radius: 999px;
          background: #e8eefc; margin-left: .5rem; font-size: .8rem; }
  .phrase-row { margin: .4rem 0; }
  .phrase-row label { display: block; font-weight: 600; margin-bottom: .15rem; }
  .phrase-row input[type=text] { width: 100%; box-sizing: border-box; }
  .hint { color: #666; font-size: .82rem; font-weight: 400; }
  details.vocab { margin: .6rem 0; }
  details.vocab summary { cursor: pointer; color: #335; }
  #vocabWords { font-size: .82rem; line-height: 1.7; color: #444;
                background: #fafafa; border: 1px dashed #ccc; border-radius: 6px;
                padding: .5rem .7rem; margin-top: .4rem; }
  .chip { display: inline-block; margin: .2rem .3rem .2rem 0; font-size: .8rem;
          border: 1px solid #b9c6e8; background: #f2f5fd; border-radius: 999px;
          padding: .15rem .6rem; cursor: pointer; }
  .chip:hover { background: #e2eafe; }
  #verdict { margin-top: .6rem; padding: .6rem .9rem; border-radius: 8px;
             font-size: .92rem; white-space: pre-wrap; }
  #verdict.ok { background: #e8f6ec; border: 1px solid #9fd8b0; color: #14532d; }
  #verdict.bad { background: #fdecea; border: 1px solid #f3b4b0; color: #8a1c12; }
  .tag-req { color: #0b5cad; font-weight: 600; }
  .tag-ban { color: #b00020; font-weight: 600; }
</style>
</head>
<body>
<h1>值班交接 · 笔记续写试跑页 <span id="statusPill" class="pill">空闲</span></h1>

<fieldset>
  <legend>新建生成请求（短语约束只作用于生成段）</legend>
  <p><label>提示词</label></p>
  <textarea id="prompt" rows="3">the duty handover note reads</textarea>
  <p>
    <label>种子 <input id="seed" type="number" value="42" min="0"
           style="width:120px"></label>
    <label>生成长度（token 数）
           <input id="length" type="number" value="32" min="1" max="512"
           style="width:100px"></label>
    <button id="goBtn">提交并流式读取</button>
  </p>

  <div class="phrase-row">
    <label>必含短语（选填，至多 1 条；1～4 个现有词表内的词，续文中须连续出现）</label>
    <input id="reqPhrase" type="text" maxlength="200"
           placeholder="例如：shift handover complete">
  </div>
  <div class="phrase-row">
    <label>禁用短语（选填，至多 3 条；每条 1～4 个词，续文中不得出现）</label>
    <input id="fb0" type="text" maxlength="200" placeholder="禁用短语 1，例如：legacy deprecated">
    <input id="fb1" type="text" maxlength="200" style="margin-top:.35rem"
           placeholder="禁用短语 2，例如：obsolete">
    <input id="fb2" type="text" maxlength="200" style="margin-top:.35rem"
           placeholder="禁用短语 3（可留空），例如：retired outdated">
  </div>

  <details class="vocab" open>
    <summary>查看现有词表与示例短语（点击示例可填入）</summary>
    <div id="vocabWords">词表加载中…</div>
    <p class="hint">示例（点击短语本身填入必含框；点击「禁」填入下一个禁用框）：</p>
    <div id="chips"></div>
  </details>
</fieldset>

<fieldset>
  <legend>断点续读（输入请求号和最后收到的序号）</legend>
  <p>
    <label>请求号 <input id="rid" style="width:140px"
           placeholder="R000001"></label>
    <label>最后收到的序号 <input id="lastSeq" type="number" value="0"
           min="0" style="width:120px"></label>
    <button id="resumeBtn">续读已保存 token</button>
  </p>
</fieldset>

<div id="output" class="out"></div>
<div id="verdict"></div>
<div id="meta" class="meta"></div>

<script>
let pollTimer = null;
let VOCAB_WORDS = new Set();
let PHRASE_LIMIT = 4;
let FORBID_LIMIT = 3;

function setStatus(text) { document.getElementById("statusPill").textContent = text; }
function setError(text) {
  document.getElementById("meta").innerHTML =
    '<span class="err">' + escapeHtml(text) + '</span>';
}
function clearError() { document.getElementById("meta").textContent = ""; }
function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => (
    {"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
}
function setVerdict(kind, text) {
  const el = document.getElementById("verdict");
  el.className = kind || "";
  el.textContent = text || "";
}

// Mirror of app/constraints.parse_phrase: tokenize exactly like the server
// and require every piece to be a known vocabulary word of 1..N words.
function phraseTokens(text) {
  return (text.match(/[a-zA-Z]+|[0-9]+|[^\\sa-zA-Z0-9]/g) || [])
    .map(s => s.toLowerCase());
}
function validatePhrase(text, label) {
  const raw = (text || "").trim();
  if (!raw) return { ok: true, words: [] };
  const toks = phraseTokens(raw);
  for (const t of toks) {
    if (!VOCAB_WORDS.has(t)) {
      return { ok: false, msg: `${label}中的词「${t}」不在现有词表中；` +
        `每条短语只能由词表里的 1～${PHRASE_LIMIT} 个词组成` };
    }
  }
  if (toks.length < 1 || toks.length > PHRASE_LIMIT) {
    return { ok: false, msg: `${label}「${raw}」有 ${toks.length} 个词；` +
      `每条短语只能由 1～${PHRASE_LIMIT} 个词组成` };
  }
  return { ok: true, words: toks };
}

function phraseOccurs(tokens, phraseWords) {
  if (!phraseWords.length || tokens.length < phraseWords.length) return false;
  for (let i = 0; i + phraseWords.length <= tokens.length; i++) {
    let hit = true;
    for (let j = 0; j < phraseWords.length; j++) {
      if (tokens[i + j] !== phraseWords[j]) { hit = false; break; }
    }
    if (hit) return true;
  }
  return false;
}

async function loadVocabAndExamples() {
  try {
    const r = await fetch("/api/vocab");
    if (!r.ok) return;
    const v = await r.json();
    VOCAB_WORDS = new Set(v.words || []);
    PHRASE_LIMIT = v.max_phrase_words || 4;
    FORBID_LIMIT = v.max_forbidden_phrases || 3;
    document.getElementById("vocabWords").textContent = (v.words || []).join(" ");
    const examples = [
      { req: "shift handover complete", ban: "legacy deprecated" },
      { req: "all systems clear", ban: "obsolete" },
      { req: "duty ready confirmed", ban: "retired outdated" },
    ];
    const box = document.getElementById("chips");
    for (const ex of examples) {
      const row = document.createElement("span");
      const reqChip = document.createElement("span");
      reqChip.className = "chip";
      reqChip.textContent = "必含：" + ex.req;
      reqChip.title = "点击填入必含短语框";
      reqChip.onclick = () => { document.getElementById("reqPhrase").value = ex.req; };
      const banChip = document.createElement("span");
      banChip.className = "chip";
      banChip.textContent = "禁用：" + ex.ban;
      banChip.title = "点击填入第一个禁用短语框";
      banChip.onclick = () => { document.getElementById("fb0").value = ex.ban; };
      row.appendChild(reqChip);
      row.appendChild(banChip);
      box.appendChild(row);
    }
  } catch (e) {
    document.getElementById("vocabWords").textContent = "词表加载失败（服务未就绪？）";
  }
}

async function showConstraintVerdict(rid) {
  try {
    const [infoR, tokR] = await Promise.all([
      fetch(`/api/requests/${rid}`),
      fetch(`/api/requests/${rid}/tokens?after_seq=0&wait=0`),
    ]);
    if (!infoR.ok || !tokR.ok) return;
    const info = await infoR.json();
    const tokData = await tokR.json();
    const tokens = (tokData.tokens || []).map(t => t.token.toLowerCase());
    const c = info.constraints;
    if (!c) { setVerdict("", ""); return; }
    const problems = [];
    const reqWords = c.required_phrase ? phraseTokens(c.required_phrase) : [];
    if (reqWords.length && !phraseOccurs(tokens, reqWords)) {
      problems.push(`未找到必含短语「${c.required_phrase}」`);
    }
    for (const bp of (c.forbidden_phrases || [])) {
      const bw = phraseTokens(bp);
      if (phraseOccurs(tokens, bw)) problems.push(`出现了禁用短语「${bp}」`);
    }
    if (problems.length) {
      setVerdict("bad", "约束校验未通过：\\n" + problems.join("\\n"));
    } else {
      let msg = "约束校验通过：";
      if (c.required_phrase) msg += `必含「${c.required_phrase}」已出现在续文中；`;
      msg += (c.forbidden_phrases || []).length
        ? ` ${c.forbidden_phrases.length} 条禁用短语均未出现。`
        : " 无禁用短语。";
      setVerdict("ok", msg);
    }
  } catch (e) { /* verdict is best-effort */ }
}

async function streamRequest(rid, lastSeq) {
  // Resumable long-poll loop: each call asks only for seq > lastSeq,
  // so restarts cannot duplicate or skip tokens.
  const out = document.getElementById("output");
  const meta = document.getElementById("meta");
  for (;;) {
    let data;
    try {
      const resp = await fetch(`/api/requests/${rid}/tokens` +
        `?after_seq=${lastSeq}&wait=8`);
      if (!resp.ok) { setError("HTTP " + resp.status); return; }
      data = await resp.json();
    } catch (e) {
      // Server restarted: back off and retry with the same cursor.
      meta.textContent = `连接中断，2 秒后凭请求号 ${rid} 与序号 ${lastSeq} 自动重连…`;
      await new Promise(r => setTimeout(r, 2000));
      continue;
    }
    for (const t of data.tokens) {
      const span = document.createElement("span");
      span.textContent = t.token + " ";
      span.title = "seq=" + t.seq;
      out.appendChild(span);
      lastSeq = t.seq;
    }
    document.getElementById("rid").value = rid;
    document.getElementById("lastSeq").value = lastSeq;
    setStatus(data.status + " · 已收到 " + lastSeq + " 个 token");
    if (data.done) {
      meta.textContent = `请求 ${rid} 完成，共 ${lastSeq} 个 token`;
      showConstraintVerdict(rid);
      return;
    }
    if (data.failed) { setError("请求失败: " + rid); return; }
  }
}

function readPhraseForm() {
  const reqText = document.getElementById("reqPhrase").value;
  const fbTexts = [0, 1, 2].map(i => document.getElementById("fb" + i).value);
  const reqCheck = validatePhrase(reqText, "必含短语");
  if (!reqCheck.ok) return { error: reqCheck.msg };
  const forbidden = [];
  for (let i = 0; i < fbTexts.length; i++) {
    const check = validatePhrase(fbTexts[i], `第 ${i + 1} 条禁用短语`);
    if (!check.ok) return { error: check.msg };
    const t = fbTexts[i].trim();
    if (t) forbidden.push(t);
  }
  if (forbidden.length > FORBID_LIMIT) {
    return { error: `禁用短语最多 ${FORBID_LIMIT} 条` };
  }
  return { required: reqText.trim() || null, forbidden };
}

document.getElementById("goBtn").onclick = async () => {
  const prompt = document.getElementById("prompt").value;
  const seed = Number(document.getElementById("seed").value);
  const length = Number(document.getElementById("length").value);
  if (!prompt.trim()) { setError("提示词不能为空"); return; }
  if (!Number.isInteger(seed) || seed < 0) { setError("种子必须是非负整数"); return; }
  if (!Number.isInteger(length) || length < 1 || length > 512) {
    setError("生成长度必须是 1～512 的整数"); return;
  }
  const phrases = readPhraseForm();
  if (phrases.error) { setError(phrases.error); setStatus("输入有误"); return; }

  const body = { prompt, seed, length };
  if (phrases.required) body.required_phrase = phrases.required;
  if (phrases.forbidden.length) body.forbidden_phrases = phrases.forbidden;

  document.getElementById("output").textContent = "";
  setVerdict("", "");
  clearError();
  setStatus("提交中…");
  let resp;
  try {
    resp = await fetch("/api/generate", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(body),
    });
  } catch (e) {
    setError("无法连接服务：" + e);
    setStatus("提交失败");
    return;
  }
  if (!resp.ok) {
    let msg = "提交失败 HTTP " + resp.status;
    try {
      const e = await resp.json();
      if (typeof e.detail === "string") msg = e.detail;
      else if (Array.isArray(e.detail))
        msg = e.detail.map(d => d.msg || JSON.stringify(d)).join("；");
      else if (e.detail) msg = JSON.stringify(e.detail);
    } catch (_) { /* keep default message */ }
    setError(msg);
    setStatus("被拒绝接单");
    return;
  }
  const data = await resp.json();
  setStatus("已提交 " + data.request_id);
  streamRequest(data.request_id, 0);
};

document.getElementById("resumeBtn").onclick = () => {
  const rid = document.getElementById("rid").value.trim();
  const lastSeq = Number(document.getElementById("lastSeq").value || 0);
  if (!rid) { setError("请输入请求号"); return; }
  document.getElementById("output").textContent = "";
  setVerdict("", "");
  clearError();
  setStatus("续读 " + rid);
  streamRequest(rid, lastSeq);
};

loadVocabAndExamples();
</script>
</body>
</html>
"""
