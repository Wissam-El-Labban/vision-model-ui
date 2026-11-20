"""FastAPI backend for the Vision Model Chat UI.

Serves the built React frontend and proxies all Ollama interaction so the
browser never talks to Ollama directly.
"""
import base64
import json
import logging
import os
import random
import threading
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import images  # noqa: F401  (imported first: pins HF offline env)
from . import agent
from . import db
from . import jobs
from . import flux_catalog as cat
from . import flux_client as fx
from . import ollama_client as oc
from . import rag
from . import settings
from . import system

app = FastAPI(title="Vision Model Chat")

# Allow the Vite dev server (5173) to call the API during development.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve persisted image bytes / thumbnails as static files. Registered before
# the catch-all frontend mount so `/api/*` always wins.
app.mount("/api/images", StaticFiles(directory=str(db.IMAGES_DIR)), name="images")
app.mount("/api/thumbs", StaticFiles(directory=str(db.THUMBS_DIR)), name="thumbs")
# Document files are deliberately *not* mounted: nothing needs to serve them back,
# and the data directory beside them holds credentials.

# Clear out whatever a crash left behind: document folders with no row, half-built
# indexes. Safe at startup only — nothing can be mid-index yet.
rag.gc(db.document_ids())


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #
class Message(BaseModel):
    role: str
    content: str
    images: list[str] | None = None


class ChatRequest(BaseModel):
    model: str
    messages: list[Message]
    ollama_url: str = oc.DEFAULT_URL
    think: bool = False  # the composer's 💭 toggle
    # Documents to answer from (see `_with_documents`), and the text to search them
    # with — what the user typed, without the image manifest the last message has.
    doc_ids: list[str] = []
    doc_query: str = ""
    # The chat to record the turn in, and the turn as it should be recorded: what
    # the user typed and attached (the last message carries the image manifest
    # instead), plus the numbered images the answer's "image N" refers to. The job
    # writes both turns itself, so a reload mid-answer loses neither. None = don't
    # record. The chat row must already exist (PUT /api/chats/<id>).
    chat_id: str | None = None
    user_content: str = ""
    user_image_hashes: list[str] = []
    context_hashes: list[str] = []
    title_model: str | None = None  # names the chat after its first exchange


class PullRequest(BaseModel):
    name: str
    ollama_url: str = oc.DEFAULT_URL


class ImageItem(BaseModel):
    full: str
    thumb: str | None = None


class ImagesRequest(BaseModel):
    items: list[ImageItem]


class ChatUpsert(BaseModel):
    model: str | None = None
    system_prompt: str = ""
    pinned_hashes: list[str] = []
    system_image_hash: str | None = None
    doc_ids: list[str] | None = None  # None = leave the chat's selection alone
    doc_prompts: bool | None = None  # likewise for the "use in prompts" switch


class MessageAppend(BaseModel):
    role: str
    content: str = ""
    model: str | None = None
    image_hashes: list[str] = []
    context_hashes: list[str] = []
    sources: list[dict] = []  # the document excerpts an answer drew on


class TitleRequest(BaseModel):
    model: str
    ollama_url: str = oc.DEFAULT_URL


# More than a handful of references costs vision tokens without telling the model
# much more about what the user wants.
MAX_ENHANCE_IMAGES = 4


class EnhanceRequest(BaseModel):
    prompt: str
    mode: str = "txt2img"  # txt2img | img2img | edit | compose | control | animate
    model: str  # the Ollama vision model to rewrite with
    image_hashes: list[str] = []
    ollama_url: str = oc.DEFAULT_URL
    # What a pose built in the Pose Studio contains. The control maps themselves
    # are never sent here (the control brief forbids describing them), so this is
    # the only way the rewrite can know it is briefing a two-person scene.
    subjects: int = 1
    contact: bool = False
    think: bool = False  # the composer's 💭 toggle, shared with chat
    doc_ids: list[str] = []  # documents whose details may inform the rewrite
    doc_prompts: bool = False  # the chat's opt-in; off means doc_ids are ignored


class GenerateRequest(BaseModel):
    # No negative prompt is exposed. On FLUX that's because there's nothing to expose:
    # FLUX.1 samples at cfg=1.0 (the negative branch has no effect) and FLUX.2 has no
    # negative branch at all. `animate` runs on Wan, which does use a real negative at
    # cfg~3.5 — but it's a fixed quality string the model was tuned against, not a knob
    # (see flux_client.WAN_NEGATIVE), so it stays out of the API.
    mode: str = "txt2img"  # txt2img | img2img | edit | compose | control | animate
    prompt: str = ""
    # What actually generated the image — may be a settings-level auto-enhancer's
    # rewrite of what the user typed. `display_prompt`, if set, is recorded to chat
    # history instead, so a reloaded turn shows what the user saw live rather than
    # a rewrite they never typed and (in "on" mode) never saw at all. None means
    # they're the same (the pre-enhancer behavior).
    display_prompt: str | None = None
    init_image_hash: str | None = None  # img2img / edit / animate: the source image
    ref_image_hashes: list[str] = []  # compose: reference images to fuse
    flux_model: str | None = None  # which UNet (None = that mode's default)
    steps: int | None = None
    guidance: float | None = None
    strength: float | None = None  # img2img: how far to drift from the source
    enhance: bool = True  # wrap create prompts in a photoreal template
    width: int = 1024  # FLUX is trained at ~1 megapixel
    height: int = 1024
    seconds: float | None = None  # animate: clip length (capped at 5s)
    # control: which maps to derive from `init_image_hash` ("depth" | "canny" | "pose",
    # stackable), plus maps the client already has and wants used as-is — a re-roll, or
    # a skeleton posed in some other tool. All defaulted, so a client that predates
    # control sends exactly what it used to and gets exactly what it used to.
    control_kinds: list[str] = []
    control_map_hashes: list[str] = []
    # How far down the schedule a control run starts. 1.0 = the maps guide and nothing
    # constrains; below that the sampler starts from the source image and its geometry
    # survives. Distinct from `strength` above, which is img2img's denoise: the two
    # modes are tuned separately and overloading one field would tie them together.
    structure_lock: float = 1.0
    control_strength: float | None = None  # scales the model's control-adapter LoRA
    canny_low: float | None = None
    canny_high: float | None = None
    seed: int | None = None
    ollama_url: str = oc.DEFAULT_URL
    # The Ollama model the user will want next (enhancer or chat). Loaded in the
    # background once the image is done, if it fits beside FLUX. None = don't.
    warm_model: str | None = None
    # The prompt enhancer menu's "Unload vision model before generating" toggle.
    # On: always unload Ollama before FLUX and don't reload it afterwards, so the
    # two never share the GPU or system RAM. Off: keep it loaded when it fits.
    unload_ollama: bool = True
    # The chat to record this generation in. The worker that runs the job outlives
    # the request, so it — not the browser — is what writes the turns. None means
    # don't record. The chat row must already exist (PUT /api/chats/<id>).
    chat_id: str | None = None
    title_model: str | None = None  # names the chat after its first exchange


class AgentRequest(BaseModel):
    """One agent turn: a conversation in, a decision plus zero or more images out.

    Half chat request, half generate request, because that is what the turn is.
    `messages` is exactly what `/api/chat` takes — the trimmed history with every
    image consolidated onto the last message and a manifest numbering them — so the
    model sees the conversation the same way it does in Analyze mode.

    `context_hashes` is that manifest again, in the same order, as stored-image
    hashes: image number N in a tool argument is `context_hashes[N - 1]`. It is the
    bridge between what the model looked at (downscaled base64, inline) and what
    FLUX will condition on (the full-size original on disk).
    """
    messages: list[Message]
    # What the user actually typed. Recorded to chat history in place of the last
    # message's content, which carries the manifest annotation the model needs and
    # the user never wrote — the same split `display_prompt` makes above.
    prompt: str = ""
    context_hashes: list[str] = []
    # Images attached to *this* message, for the recorded user turn. A subset of
    # context_hashes (which also holds pinned images and everything from earlier
    # turns), and the only ones that belong on this turn when the chat reloads.
    attachment_hashes: list[str] = []
    model: str  # the Ollama model doing the deciding; must be agent-eligible
    enabled_tools: list[str] = agent.DEFAULT_TOOLS
    flux_model: str | None = None  # image tools' pick (None = each role's default)
    video_model: str | None = None  # animate's pick, kept apart so one can't evict the other
    steps: int | None = None
    guidance: float | None = None
    width: int = 1024
    height: int = 1024
    seed: int | None = None
    ollama_url: str = oc.DEFAULT_URL
    chat_id: str | None = None
    think: bool = False  # the sidebar's 💭 toggle, shared with chat and enhance
    unload_ollama: bool = True  # same toggle as GenerateRequest.unload_ollama
    doc_ids: list[str] = []  # documents to plan and answer from
    # Whether those documents may shape the prompts the agent writes for its tools.
    # Off, they still answer questions — the agent is just told to keep them out
    # of tool arguments.
    doc_prompts: bool = False
    title_model: str | None = None  # names the chat after its first exchange


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
@app.get("/api/models")
def get_models(ollama_url: str = oc.DEFAULT_URL):
    """Installed models, grouped by what they can be used for.

    `details` carries the size and capabilities each grouping was derived from, so
    the UI can say *why* a model isn't eligible for agent mode rather than just
    omitting it from a list.
    """
    details = oc.model_details(ollama_url)
    return {
        "vision": sorted(d["name"] for d in details if "vision" in d["capabilities"]),
        "all": [d["name"] for d in details],
        "agent": sorted(d["name"] for d in details if oc.agent_eligible(d)),
        "details": details,
    }


def _with_documents(messages: list[dict], doc_ids: list[str], query: str,
                    ollama_url: str, purpose: str = "answer") -> list[dict]:
    """Search the chat's documents and prepend what's found to the last user turn.

    Mutates `messages` in place and returns the sources for the UI ([] when there's
    nothing to add). Prepended to the user turn rather than sent as a system message:
    the turn already carries this request's images, every model template handles a
    long user turn the same way, and agent mode's brief has to stay the one system
    message. Raises if the search itself fails (no embedding model, say) — callers
    report that rather than answering as if no documents had been picked.
    """
    docs = db.get_documents(doc_ids)
    if not docs:
        return []
    last = next((m for m in reversed(messages) if m.get("role") == "user"), None)
    if last is None:
        return []
    hits = rag.search(ollama_url, docs, query or last.get("content") or "")
    if not hits:
        return []
    last["content"] = f"{rag.format_context(hits, purpose)}\n\n{last.get('content') or ''}"
    return rag.sources(hits)


def _start_job(chat_id: str | None, kind: str, work, rerun) -> "jobs.Job":
    try:
        return jobs.start(chat_id, kind, work, rerun)
    except jobs.Busy:
        raise HTTPException(
            status_code=409,
            detail="This chat is still working on a turn. Stop it or wait for it "
                   "to finish.",
        )


def _job_stream(job: "jobs.Job", after: int = 0) -> StreamingResponse:
    return StreamingResponse(jobs.subscribe(job, after),
                             media_type="application/x-ndjson")


def _relay(job: "jobs.Job", stream):
    """Pass a model stream through, cutting it off when the job is cancelled.

    Closing it drops the connection to Ollama, which stops the generation instead
    of leaving it to finish an answer nobody asked to keep.
    """
    try:
        for event in stream:
            job.check()
            yield event
    finally:
        stream.close()


def _prompt_title(prompt: str, limit: int = 40) -> str:
    """A model-free chat title: the prompt's first line, cut at a word boundary."""
    line = next((ln.strip() for ln in (prompt or "").splitlines() if ln.strip()), "")
    if len(line) <= limit:
        return line
    cut = line[:limit].rsplit(" ", 1)[0] or line[:limit]
    return cut.rstrip(",.;:") + "…"


def _loaded_or_none(ollama_url: str, model: str | None) -> str | None:
    """`model` if Ollama already has it resident, else None. Never loads anything."""
    if not model:
        return None
    try:
        names = {oc.canonical(m.get("name", "")) for m in oc.running(ollama_url)}
    except Exception:
        return None
    return model if oc.canonical(model) in names else None


def _name_chat(job: "jobs.Job", model: str | None, ollama_url: str) -> None:
    """Title the chat after its first exchange, if nothing has titled it yet.

    Done here rather than by the page, so a turn that finished while the page was
    closed still names its chat. Best-effort, like the titler itself.
    """
    if not job.chat_id or job.deleted:
        return
    try:
        if db.get_title(job.chat_id):
            return
        exchange = db.get_first_exchange(job.chat_id)
        if exchange:
            # No model means "don't load one just for a title": name the chat
            # from its first prompt instead.
            title = (oc.generate_title(ollama_url, model, *exchange) if model
                     else _prompt_title(exchange[0]))
            if title and not job.deleted:
                db.set_title(job.chat_id, title)
    except Exception:
        logging.exception("titling chat %s failed", job.chat_id)


def _chat_job(req: ChatRequest) -> "jobs.Job":
    def work(job):
        messages = [m.model_dump(exclude_none=True) for m in req.messages]
        record = _recorder(req.chat_id, job)
        # First, before anything slow: this turn must survive the page that asked.
        record("user", req.user_content, req.model, list(req.user_image_hashes))
        text, found, failure = "", [], None
        try:
            if req.doc_ids:
                try:
                    found = _with_documents(messages, req.doc_ids, req.doc_query,
                                            req.ollama_url)
                    job.emit({"type": "sources", "sources": found})
                except Exception as exc:
                    # Said, then answered anyway: the question still deserves an
                    # answer, but not one that looks like it read the documents.
                    job.emit({"type": "docs_error", "message":
                              f"Documents weren't searched: {exc}"})
            think = req.think and oc.supports_thinking(req.ollama_url, req.model)
            for event in _relay(job, oc.stream_chat(req.ollama_url, req.model,
                                                    messages, think)):
                if event["type"] == "token":
                    text += event["text"]
                job.emit(event)
        except Exception as exc:
            failure = exc
        # Whatever arrived is recorded, however the turn ended: a stopped answer
        # keeps what it got to, and a failed one says why, as it did on screen.
        content = text.strip()
        if failure is not None and not job.cancel.is_set():
            content = f"{content}\n\n⚠️ {failure}".strip()
        elif failure is not None and not content:
            content = "⏹ Stopped."
        record("assistant", content, req.model, [], list(req.context_hashes), found)
        if failure is not None:
            raise failure
        _name_chat(job, req.title_model or req.model, req.ollama_url)

    return _start_job(req.chat_id, "chat", work, lambda: _chat_job(req))


@app.post("/api/chat")
def chat(req: ChatRequest):
    return _job_stream(_chat_job(req))


@app.post("/api/models/pull")
def pull_model(req: PullRequest):
    """Pull an Ollama model as a task. Ollama abandons a pull whose client goes
    away, so the backend is the client: a reload no longer cancels the download."""
    def work(emit):
        for line in oc.pull(req.ollama_url, req.name):
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("error"):
                raise RuntimeError(event["error"])
            emit(event)

    return _task("ollama-pull", f"ollama-pull:{req.name}", {"name": req.name}, work)


@app.delete("/api/models/{name:path}")
def delete_model(name: str, ollama_url: str = oc.DEFAULT_URL):
    try:
        oc.delete(ollama_url, name)
        return {"ok": True}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))


@app.post("/api/models/unload")
def unload_models(ollama_url: str = oc.DEFAULT_URL):
    try:
        return {"unloaded": oc.unload_all(ollama_url)}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))


@app.post("/api/models/{name:path}/unload")
def unload_model(name: str, ollama_url: str = oc.DEFAULT_URL):
    """Unload one model now — the resource meter's manual offload."""
    try:
        oc.unload(ollama_url, name)
        return {"ok": True}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))


@app.get("/api/ps")
def ps(ollama_url: str = oc.DEFAULT_URL):
    try:
        return {"models": oc.running(ollama_url)}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))


# --------------------------------------------------------------------------- #
# Machine memory
# --------------------------------------------------------------------------- #
_GIB = 1e9 / 2**30  # ollama_client reports GB; system.py speaks GiB


@app.get("/api/system/memory")
def system_memory(ollama_url: str = oc.DEFAULT_URL):
    """Live VRAM and RAM use, with what each engine holds and which models it has loaded.

    `ollama_models` is the Ollama side: what /api/ps lists, plus a `loading` row
    for each model this backend has a request in flight for that ps doesn't list
    yet (see `oc.activity`). `kind` is embedding / vision / chat; `state` is
    loading / active / loaded / unloading, and `since` is when a load began (epoch
    seconds, loading rows only); a `gpu_pct` under 100 means part of the model
    runs on the CPU. `gen_models` is the image/video side (see
    `fx.resident_models`). Either is None when its engine can't be reached.
    """
    try:
        running = oc.running(ollama_url)
        ollama = sum(m.get("size_vram") or 0 for m in running) / 1e9 * _GIB
        names = [oc.canonical(m.get("name", "")) for m in running]
        act = oc.activity(names)

        def state(name):
            return ("unloading" if name in act["unloading"] else
                    "active" if name in act["inflight"] else "loaded")

        ollama_models = [{
            "name": name,
            "kind": oc.model_kind(ollama_url, name),
            "state": state(name),
            "since": None,
            "size_gb": (m.get("size") or 0) / 2**30,
            "vram_gb": (m.get("size_vram") or 0) / 2**30,
            "gpu_pct": round(100 * (m.get("size_vram") or 0) / m["size"]) if m.get("size") else None,
            "context": m.get("context_length"),
            "expires_at": m.get("expires_at"),
        } for name, m in zip(names, running)]
        ollama_models += [{
            "name": name, "kind": oc.model_kind(ollama_url, name), "state": "loading",
            "since": act["since"].get(name), "size_gb": None, "vram_gb": None, "gpu_pct": None, "context": None,
            "expires_at": None,
        } for name in sorted(act["inflight"] - set(names)) if name != ":latest"]
    except Exception:
        ollama = ollama_models = None
    return {"gpu": system.gpu(), "ram": system.ram(), "flux_gb": fx.held_gb(),
            "ollama_gb": ollama, "ollama_models": ollama_models,
            "gen_models": fx.resident_models()}


@app.get("/api/system/fit")
def system_fit(model: str = "", flux: list[str] = Query(default=[]),
               ollama_url: str = oc.DEFAULT_URL):
    """Whether this chat model and these FLUX models are too much for this machine.

    Agent mode can name several FLUX models; they load one at a time, so the
    biggest is the one that counts.
    """
    sizes = [s for s in (fx.weights_gb(f) for f in flux) if s]
    size = oc._model_size_gb(ollama_url, model) if model else None
    return system.fit(max(sizes) if sizes else None, size and size * _GIB)


# --------------------------------------------------------------------------- #
# Image generation (FLUX, via the ComfyUI sidecar)
# --------------------------------------------------------------------------- #
@app.post("/api/generate/unload")
def generate_unload():
    fx.free()
    return {"ok": True}


# --------------------------------------------------------------------------- #
# Image models: install a catalog bundle, add a UNet from any HF repo, remove either
# --------------------------------------------------------------------------- #
def _task(kind: str, key: str, meta: dict, work) -> StreamingResponse:
    """Run `work(emit)` as a background task and stream whatever it emits as NDJSON.

    Downloads are tens of GB, so the browser gets progress as it happens rather than
    one response an hour later. The task belongs to the backend, not the request: a
    reload drops the stream, and the page that comes back finds the task in
    `/api/tasks` and follows it again from the start. Asking for a task already
    running under the same `key` joins that one instead of starting a second.
    """
    job = jobs.running_with_key(key)
    if job is None:
        def run(job):
            work(job.emit)
            job.emit({"type": "done"})

        job = jobs.start(None, kind, run, key=key, meta=meta)
    return _job_stream(job)


@app.get("/api/flux/models")
def flux_models():
    """Installed transformers, each tagged with the roles (create / edit) it can serve."""
    return {"available": fx.available(), "models": fx.list_unets()}


@app.post("/api/flux/enhance")
def flux_enhance(req: EnhanceRequest):
    """Rewrite a prompt with a local vision model that can see the attached images.

    Separate from /api/generate on purpose. Generate unloads Ollama to free VRAM, so
    enhancing inside it would reload the vision model for every run; and the whole
    point is that the user sees the rewrite and can edit it before sampling. Ordering
    then works out: enhance loads the VLM, the user reviews, generate frees it.

    Never fails: a rewrite the user can't get is a rewrite they type themselves, so
    an unreachable Ollama falls back to the static template rather than 500ing.
    """
    if req.model:
        imgs = []
        for h in req.image_hashes[:MAX_ENHANCE_IMAGES]:
            p = db.image_path(h)
            if not p:
                continue
            try:
                imgs.append(images.image_to_b64(p))
            except Exception:
                # Not decodable as an image — a stored video, most likely. This
                # endpoint's contract is that it never fails, so drop it and let the
                # model rewrite from whatever else it was given.
                pass
        think = req.think and oc.supports_thinking(req.ollama_url, req.model)
        reference = ""
        if req.doc_ids and req.doc_prompts:
            # Fails soft like the rest of this endpoint: a rewrite without the
            # documents beats no rewrite.
            try:
                docs = db.get_documents(req.doc_ids)
                hits = rag.search(req.ollama_url, docs, req.prompt) if docs else []
                reference = rag.format_context(hits, "reference")
            except Exception:
                logging.exception("document search for the enhancer failed")
        text, thinking = oc.enhance_prompt(
            req.ollama_url, req.model, req.prompt, req.mode, imgs,
            subjects=req.subjects, contact=req.contact, think=think,
            reference=reference,
        )
        if text:
            return {"prompt": text, "source": "vlm", "thinking": thinking}
    # No vision model installed, or Ollama couldn't answer.
    return {"prompt": fx.static_enhance(req.prompt, req.mode), "source": "template",
            "thinking": ""}


@app.get("/api/flux/catalog")
def flux_catalog():
    """The installable models and what it would take to install them."""
    return {
        "runtime_ready": fx.runtime_ready(),
        "available": fx.available(),
        "disk_free_gb": cat.free_gb(),
        "bundles": fx.catalog(),
        # Display sections, in order; each bundle names its `group`.
        "groups": cat.GROUPS,
        # This machine's totals (GiB), so each model can say whether it fits here.
        "machine": {"vram_gb": (system.gpu() or {}).get("total_gb"),
                    "ram_gb": (system.ram() or {}).get("total_gb")},
        "hf_token": settings.hf_token_source(),
        # A download survives the request that started it, so a reloaded page can find
        # it again here instead of assuming nothing is happening.
        "installing": fx.install_state(),
    }


class FluxInstallRequest(BaseModel):
    id: str


@app.post("/api/flux/install")
def flux_install(req: FluxInstallRequest):
    """Download a catalog model — weights, text encoder and VAE together."""
    if not fx.runtime_ready():
        raise HTTPException(status_code=503, detail="The image engine isn't installed.")

    def work(emit):
        fx.install_bundle(
            req.id,
            on_status=lambda m: emit({"type": "status", "message": m}),
            on_progress=lambda p: emit({"type": "progress", **p}),
        )

    return _task("flux", f"flux-install:{req.id}", {"id": req.id}, work)


@app.delete("/api/flux/bundles/{bundle_id}")
def flux_bundle_delete(bundle_id: str):
    try:
        fx.delete_bundle(bundle_id)
        return {"ok": True}
    except ValueError as exc:  # unknown id
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="That model isn't installed.")


class FluxPullRequest(BaseModel):
    repo: str
    source: str = "huggingface"  # huggingface | civitai
    # The model type the user picked, when the file's header can't settle it (see
    # flux_client._FAMILY_CHOICES). Empty means auto-detect.
    family: str | None = None


@app.post("/api/flux/pull")
def flux_pull(req: FluxPullRequest):
    """Download a FLUX or Qwen model from HuggingFace or CivitAI (streams status)."""
    if not fx.runtime_ready():
        raise HTTPException(status_code=503, detail="The image engine isn't installed.")
    if req.source not in ("huggingface", "civitai"):
        raise HTTPException(status_code=400, detail=f"Unknown source '{req.source}'.")

    def work(emit):
        fx.pull_model(
            req.repo, req.source, req.family,
            on_status=lambda m: emit({"type": "status", "message": m}),
            on_progress=lambda p: emit({"type": "progress", **p}),
        )

    return _task("flux", f"flux-pull:{req.repo}",
                 {"repo": req.repo, "source": req.source}, work)


@app.post("/api/flux/models/{name}/parts")
def flux_model_parts(name: str):
    """Fetch the shared parts (FLUX.1's encoders and VAE) a downloaded model lacks."""
    def work(emit):
        fx.fetch_model_parts(
            name,
            on_status=lambda m: emit({"type": "status", "message": m}),
            on_progress=lambda p: emit({"type": "progress", **p}),
        )

    return _task("flux", f"flux-pull:parts:{name}", {"repo": name}, work)


@app.delete("/api/flux/models/{name}")
def flux_delete(name: str):
    try:
        fx.delete_model(name)
        return {"ok": True}
    except ValueError as exc:  # part of a bundle, or not a model file
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Model not found.")


# --------------------------------------------------------------------------- #
# Text encoders — a FLUX.2 model's conditioning half. Swappable: the bundled one is
# only a default, and a lighter quant of the same encoder is the usual reason to change.
# --------------------------------------------------------------------------- #
@app.get("/api/flux/text-encoders")
def flux_text_encoders():
    return {"encoders": fx.list_text_encoders(), "selected": fx.selected_text_encoders(),
            # Downloaded models' encoder slots, beside the catalog bundles'.
            "custom": fx.custom_text_encoder_targets()}


class TextEncoderPullRequest(BaseModel):
    repo: str


@app.post("/api/flux/text-encoders/pull")
def flux_text_encoder_pull(req: TextEncoderPullRequest):
    """Add a text encoder from HuggingFace. Needs owner/repo:file — see pull_text_encoder."""
    if not fx.runtime_ready():
        raise HTTPException(status_code=503, detail="The image engine isn't installed.")

    def work(emit):
        fx.pull_text_encoder(
            req.repo,
            on_status=lambda m: emit({"type": "status", "message": m}),
            on_progress=lambda p: emit({"type": "progress", **p}),
        )

    return _task("flux", f"te-pull:{req.repo}", {"repo": req.repo}, work)


class TextEncoderSelectRequest(BaseModel):
    bundle_id: str
    name: str  # "" restores the model's default


@app.put("/api/flux/text-encoders/select")
def flux_text_encoder_select(req: TextEncoderSelectRequest):
    try:
        fx.set_text_encoder(req.bundle_id, req.name)
        return {"ok": True, "selected": fx.selected_text_encoders()}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="That text encoder isn't installed.")


@app.delete("/api/flux/text-encoders/{name}")
def flux_text_encoder_delete(name: str):
    try:
        fx.delete_text_encoder(name)
        return {"ok": True}
    except ValueError as exc:  # a model is currently using it
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Text encoder not found.")


# --------------------------------------------------------------------------- #
# LoRA adapters — an optional low-rank patch over a model's transformer. Every model
# starts with none, and "none" stays available; the pick is per model, because a LoRA
# is trained against one base and binds to nothing useful on another.
# --------------------------------------------------------------------------- #
@app.get("/api/flux/loras")
def flux_loras():
    return {"loras": fx.list_loras(), "selected": fx.selected_loras()}


class LoraPullRequest(BaseModel):
    repo: str
    # Defaulted rather than required so an older client (or a saved request) keeps
    # meaning what it used to mean.
    source: str = "huggingface"  # huggingface | civitai


@app.post("/api/flux/loras/pull")
def flux_lora_pull(req: LoraPullRequest):
    """Add a LoRA. HuggingFace takes owner/repo:file (or owner/repo holding exactly
    one); CivitAI takes a page URL, a download URL, an AIR, or a bare id."""
    if not fx.runtime_ready():
        raise HTTPException(status_code=503, detail="The image engine isn't installed.")
    if req.source not in ("huggingface", "civitai"):
        raise HTTPException(status_code=400, detail=f"Unknown source '{req.source}'.")

    def work(emit):
        pull = fx.pull_lora_civitai if req.source == "civitai" else fx.pull_lora
        pull(
            req.repo,
            on_status=lambda m: emit({"type": "status", "message": m}),
            on_progress=lambda p: emit({"type": "progress", **p}),
        )

    return _task("flux", f"lora-pull:{req.repo}",
                 {"repo": req.repo, "source": req.source}, work)


class LoraPick(BaseModel):
    name: str
    strength: float = 1.0
    # Whether this adapter is the model's *control* adapter — the one the Control tab's
    # strength dial scales. Defaulted, so a client that predates control still round-
    # trips a model's picks without clearing the flag.
    control: bool = False


class LoraSelectRequest(BaseModel):
    model: str  # the transformer's filename — FLUX.1's dev and Kontext pick separately
    picks: list[LoraPick] = []  # [] detaches everything — the "None" option


@app.put("/api/flux/loras/select")
def flux_lora_select(req: LoraSelectRequest):
    try:
        fx.set_loras(req.model, [p.dict() for p in req.picks])
        return {"ok": True, "selected": fx.selected_loras()}
    except ValueError as exc:  # not installed, or a model that takes no adapter
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="That LoRA isn't installed.")


@app.delete("/api/flux/loras/{name}")
def flux_lora_delete(name: str):
    try:
        fx.delete_lora(name)
        return {"ok": True, "selected": fx.selected_loras()}
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="LoRA not found.")


# --------------------------------------------------------------------------- #
# Control preprocessors — the models that turn a source image into a control map.
# Not transformers and never pickable as one: they live in their own ComfyUI folders
# and are named by the control kind a generate asks for.
# --------------------------------------------------------------------------- #
@app.get("/api/flux/preprocessors")
def flux_preprocessors():
    return {"preprocessors": fx.list_preprocessors()}


class PreprocessorRequest(BaseModel):
    id: str


@app.post("/api/flux/preprocessors/install")
def flux_preprocessor_install(req: PreprocessorRequest):
    if not fx.runtime_ready():
        raise HTTPException(status_code=503, detail="The image engine isn't installed.")

    def work(emit):
        fx.install_preprocessor(
            req.id,
            on_status=lambda m: emit({"type": "status", "message": m}),
            on_progress=lambda p: emit({"type": "progress", **p}),
        )

    return _task("flux", f"prep-install:{req.id}", {"id": req.id}, work)


@app.delete("/api/flux/preprocessors/{pid}")
def flux_preprocessor_delete(pid: str):
    try:
        fx.delete_preprocessor(pid)
        return {"ok": True, "preprocessors": fx.list_preprocessors()}
    except ValueError as exc:  # unknown id
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="That preprocessor isn't installed.")


# --------------------------------------------------------------------------- #
# HuggingFace token — needed only for gated repos. Stored server-side, 0600, and
# never sent back to the browser: the UI only ever learns whether one is set.
# --------------------------------------------------------------------------- #
class HfTokenRequest(BaseModel):
    token: str


@app.get("/api/settings/hf-token")
def hf_token_get():
    return {"source": settings.hf_token_source()}


@app.put("/api/settings/hf-token")
def hf_token_put(req: HfTokenRequest):
    try:
        user = fx.verify_token(req.token)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    settings.set_hf_token(req.token)
    return {"source": "saved", "user": user}


@app.delete("/api/settings/hf-token")
def hf_token_delete():
    settings.clear_hf_token()
    return {"source": settings.hf_token_source()}


# --------------------------------------------------------------------------- #
# CivitAI API key — needed for most LoRA downloads there. Same storage and same
# silence as the HuggingFace token: 0600 on disk, only its presence reported back.
# Unlike HuggingFace's there's no validation call before saving — CivitAI has no
# cheap whoami endpoint, and a bad key surfaces on the next download with a message
# that says so.
# --------------------------------------------------------------------------- #
class CivitaiTokenRequest(BaseModel):
    token: str


@app.get("/api/settings/civitai-token")
def civitai_token_get():
    return {"source": settings.civitai_token_source()}


@app.put("/api/settings/civitai-token")
def civitai_token_put(req: CivitaiTokenRequest):
    settings.set_civitai_token(req.token)
    return {"source": settings.civitai_token_source()}


@app.delete("/api/settings/civitai-token")
def civitai_token_delete():
    settings.set_civitai_token("")
    return {"source": settings.civitai_token_source()}


FLUX_MISSING = "FLUX isn't installed on this machine. Run ./run.sh to fetch the weights."


def _resolve(h: str):
    """A stored image hash as a PIL image, ready to condition a generation on."""
    from PIL import Image, ImageOps

    path = db.image_path(h)
    if path is None:
        raise HTTPException(status_code=404, detail=f"image {h} not found")
    # Orientation is applied here, not at write time — the store keeps a phone
    # photo's original bytes and its EXIF Orientation tag with them, rather than
    # paying a lossy re-encode to bake the rotation in. Uploads used to be
    # laundered through a browser canvas, which applied it silently; without
    # this, that removal would land every phone photo in FLUX sideways.
    try:
        return ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    except Exception:
        # The store holds video too now, and for /api/generate this runs in the
        # request body — outside `gen()`'s try — so an unreadable file there is a
        # bare 500 rather than an error in the stream. A generated video is a
        # plausible thing to drag back in, so say what's wrong instead of failing
        # opaquely.
        raise HTTPException(
            status_code=400,
            detail=f"{path.suffix.lstrip('.') or 'that file'} isn't an image "
                   "that can be used as a source.",
        )


def _emitter(put, tool_index: int | None = None):
    """Push events through `put`, tagged with which agent step produced them.

    Agent mode can run several generations in one response, so a progress event
    means nothing without saying which step it belongs to. `/api/generate` has one
    job per request and passes no index, which leaves its events byte-identical to
    what they always were.
    """
    def emit(event: dict) -> None:
        if tool_index is not None:
            event = {**event, "tool_index": tool_index}
        put(event)

    return emit


def _run_job(*, mode, prompt, init_image, ref_images, control_maps, unet, label,
             seed, emit, record, steps=None, guidance=None, strength=None,
             enhance=True, width=1024, height=1024, seconds=None,
             control_kinds=(), structure_lock=1.0, control_strength=None,
             canny_low=None, canny_high=None, parent_hash=None,
             people=False) -> None:
    """Run one generation to completion: sample it, store it, record it, emit it.

    Shared by `/api/generate` (one job per request) and `/api/agent` (one per tool
    call the model made). Everything it needs is already resolved — the transformer
    is picked, the images are PIL objects — so it is the same work either way, and
    the two endpoints cannot drift on how a result is saved or recorded.

    Runs synchronously on the caller's worker thread and raises on failure; the
    caller decides whether that sinks the request or just fails one step.
    """
    status_cb = lambda m: emit({"type": "status", "message": m})
    # One snapshot of the whole job per event — overall fraction, the stage
    # producing it, and the sampler counters — so the client renders the bar
    # from the last event it saw rather than stitching partial updates.
    prog_cb = lambda p: emit({"type": "progress", **p})
    common = dict(steps=steps, guidance=guidance, seed=seed, model=unet,
                  on_progress=prog_cb, on_status=status_cb)

    if mode == "animate":
        if init_image is None:
            raise ValueError("Animate needs a source image.")
        # Returns bytes + a first frame, not a PIL image, so it doesn't
        # join the shared tail below.
        data, frame = fx.animate(init_image, prompt, seconds=seconds, **common)
        h = db.save_image(
            "data:video/webm;base64," + base64.b64encode(data).decode(),
            images.pil_to_data_url(frame, max_size=64, fmt="JPEG") if frame else None,
        )
        record("assistant", "", label, [h])
        emit({
            "type": "image", "kind": "video",
            "hash": h, "url": db.image_url(h), "seed": seed,
            "width": frame.size[0] if frame else 0,
            "height": frame.size[1] if frame else 0,
            "model": unet, "model_label": label,
        })
        return

    if mode == "edit":
        if init_image is None:
            raise ValueError("Edit needs a source image.")
        # Extra images are references the instruction can draw subjects
        # from; init_image stays the thing being edited.
        image = fx.edit(init_image, prompt, refs=ref_images, **common)
    elif mode == "compose":
        if not ref_images:
            raise ValueError("Combine needs at least one reference image.")
        image = fx.compose(ref_images, prompt, **common)
    elif mode == "control":
        # `init_image` is the structure source, not something being edited;
        # `ref_images` are subjects the prompt can draw from, as in compose.
        # Either the source or a ready-made map has to be present — `control`
        # checks the combination and says which one is missing.
        image, built = fx.control(
            init_image, kinds=control_kinds, prompt=prompt,
            refs=ref_images, maps=control_maps, lock=structure_lock,
            control_strength=control_strength,
            canny_low=canny_low, canny_high=canny_high,
            width=width, height=height, **common)
        # Emit the derived maps before the image. They're the diagnostic
        # when a pose comes out wrong — a bad map and an ignored map look
        # identical from the result alone — and each is a normal stored
        # image, so the user can pin one and re-feed it on the next roll.
        #
        # Deliberately *not* recorded onto the chat turn. A stored message
        # is a flat list of image hashes with no notion of which one is the
        # result, so a recorded map came back after a reload rendered at
        # full size beside the image it merely conditioned — two pictures
        # of equal weight, one of which is a greyscale depth render. The
        # turn is the finished image; the maps are working material and
        # live only in the session that produced them.
        for kind, map_pil in built:
            mh = db.save_image(
                images.pil_to_data_url(map_pil),
                images.pil_to_data_url(map_pil, max_size=64, fmt="JPEG"))
            emit({"type": "control", "kind": kind, "hash": mh,
                  "url": db.image_url(mh)})
    elif mode == "img2img":
        if init_image is None:
            raise ValueError("Image-to-image needs a source image.")
        image = fx.img2img(init_image, prompt, strength=strength,
                           enhance=enhance, **common)
    else:  # txt2img
        image = fx.create(prompt, width=width, height=height,
                          enhance=enhance, **common)

    # PNG: a generated image is often the input to the next edit, and a
    # JPEG round-trip per generation compounds. Thumbs stay JPEG — 64px
    # of sidebar icon has nothing to preserve.
    full = images.pil_to_data_url(image)
    thumb = images.pil_to_data_url(image, max_size=64, fmt="JPEG")
    h = db.save_image(full, thumb)
    # Lineage, so a later edit of this result can find the original it came from
    # (see `agent.guard_edit`). Best-effort, like `_recorder`: missing lineage only
    # costs the anchor, and is no reason to lose the image.
    if mode in ("edit", "img2img") and parent_hash and parent_hash != h:
        try:
            db.record_lineage(h, parent_hash, people)
        except Exception:
            logging.exception("recording lineage of %s failed", h)
    record("assistant", "", label, [h])
    emit(
        {
            "type": "image",
            # Stated rather than left to default, so the client never has to
            # read an absent field as "image" — `animate` sends "video" here
            # and both go down the same terminal path.
            "kind": "image",
            "hash": h,
            "url": db.image_url(h),
            "seed": seed,
            "width": image.size[0],
            "height": image.size[1],
            # What actually ran, so the UI never has to guess.
            "model": unet,
            "model_label": label,
        }
    )


def _recorder(chat_id: str | None, job: "jobs.Job | None" = None):
    """A `record(turn, content, model, hashes)` that writes to `chat_id`.

    Best-effort: a database that won't take the row is no reason to sink a job the
    user has already waited minutes for. The generation itself is still delivered
    over the stream regardless.

    With a `job`, each row's id is noted on it — so a running job's rows can be
    left to its replay, and a retried job's rows replaced — and nothing is written
    once the chat has been deleted under it.
    """
    def record(turn: str, content: str, model_label: str, hashes: list[str],
               context_hashes: list[str] | None = None,
               sources: list[dict] | None = None) -> None:
        if not chat_id or (job and job.deleted):
            return
        try:
            msg_id = db.append_message(chat_id, turn, content, model_label, hashes,
                                       context_hashes, sources)
            if job:
                job.message_ids.append(msg_id)
        except Exception:
            logging.exception("recording %s turn in chat %s failed", turn, chat_id)

    return record


# Headroom kept free beside both tenants: CUDA contexts, VAE decode spikes.
_VRAM_MARGIN_GB = 2.0

# uvicorn's logger is the one that reaches the terminal at INFO.
_log = logging.getLogger("uvicorn.error")


def _flux_vram_gb(unets) -> float | None:
    """VRAM FLUX needs for these UNets, or None if any is unknown (user-added).

    What ComfyUI actually holds when they are already resident, else the largest
    catalog estimate.
    """
    measured = fx.vram_in_use_gb(unets) if unets else None
    if measured:
        return measured
    needs = [(cat.bundle_of_unet(u) or {}).get("vram_gb") for u in unets]
    return None if not needs or None in needs else float(max(needs))


def _free_gpu_for_flux(ollama_url, unets, emit, always=False) -> None:
    """Unload Ollama before FLUX runs — but only when the two can't share the GPU.

    Unloading isn't free: reloading the vision model reads its whole blob back from
    disk, ~45 s for a 9B model here, and every prompt enhancement paid it. So keep
    it resident whenever its VRAM plus the FLUX bundle's fits. Anything unknown
    (remote Ollama, no nvidia-smi, a user-added UNet) unloads as before.

    `always` skips the check and unloads, for users who'd rather pay the reload
    than share the GPU and system RAM with FLUX.
    """
    try:
        if always:
            emit({"type": "status", "message": "Freeing VRAM (unloading vision model)…"})
            oc.unload_all(ollama_url)
            return
        need = _flux_vram_gb(unets)
        total = oc.gpu_total_gb()
        held = oc.loaded_vram_gb(ollama_url)
        if need is not None and total is not None:
            fits = held + need + _VRAM_MARGIN_GB <= total
            _log.info("VRAM fit: ollama %.1f GB + flux %.1f GB + margin %.1f GB "
                      "vs %.1f GB -> %s", held, need, _VRAM_MARGIN_GB, total,
                      "keep" if fits else "unload")
            if fits:
                if held:
                    emit({"type": "status", "message": "Keeping vision model loaded…"})
                return
            if held:
                emit({"type": "status", "message":
                      f"Vision model + FLUX need {held + need:.0f} GB of {total:.0f} GB "
                      f"VRAM — unloading vision model…"})
        else:
            _log.info("VRAM fit unknown (flux %s, gpu %s) -> unload", need, total)
            if held:
                emit({"type": "status",
                      "message": "Freeing VRAM (unloading vision model)…"})
        if held:
            oc.unload_all(ollama_url)
    except Exception:
        pass  # best-effort; Ollama may be remote or already free


def _warm_after(ollama_url, model, unets) -> None:
    """Reload the chat/enhancer model in the background once FLUX is done.

    The disk read then happens while the user looks at the result instead of on
    their next prompt. FLUX stays resident in ComfyUI, so its VRAM is reserved.
    """
    if not model:
        return
    reserved = _flux_vram_gb(unets)
    if reserved is None:
        return  # can't tell whether it fits; a CPU-split model is worse than cold
    threading.Thread(target=oc.warm, args=(ollama_url, model, reserved),
                     daemon=True).start()


@app.post("/api/generate")
def generate(req: GenerateRequest):
    """Run a local image generation, streaming progress then the final image.

    Every mode runs on FLUX in the ComfyUI sidecar: create (txt2img/img2img) on
    FLUX dev, edit/compose on FLUX Kontext. The other GPU tenant (the Ollama vision
    model) is freed first when the GPU can't hold both (see `_free_gpu_for_flux`),
    and reloaded in the background afterwards. The synchronous call runs
    as a job (see `jobs`) that the response, and any page that comes back to it, follows.
    """
    if not fx.available():
        raise HTTPException(status_code=503, detail=FLUX_MISSING)
    return _job_stream(_generate_job(req))


def _generate_job(req: GenerateRequest) -> "jobs.Job":
    # Resolve stored image hashes to PIL objects (init image for img2img/edit,
    # reference images for compose).
    init_image = _resolve(req.init_image_hash) if req.init_image_hash else None
    ref_images = [_resolve(h) for h in req.ref_image_hashes]
    control_maps = [_resolve(h) for h in req.control_map_hashes]

    def work(job):
        emit = _emitter(job.emit)
        record = _recorder(req.chat_id, job)
        unet = None
        try:
            # Resolve the transformer once, here, and pass the resolved name down
            # (resolving is idempotent). A request naming a model that can't serve
            # this mode still falls back rather than failing — a stale model list
            # is a legitimate reason to arrive here — but it says so instead of
            # quietly running something else.
            role = fx.role_for_mode(req.mode)
            unet = fx.resolve_unet(req.flux_model, role)
            if req.flux_model and unet != os.path.basename(str(req.flux_model)):
                emit({"type": "status", "message":
                      f"{os.path.basename(str(req.flux_model))} can't {req.mode} "
                      f"here — using {fx.label(unet)} instead"})
            label = fx.label(unet)

            # Record the prompt before anything slow rather than after the image.
            # A reload drops the stream but not the job, and a page that comes back
            # mid-run replays the job's events onto the turn it finds here — so a
            # turn written only on completion would be missing in exactly the case
            # that hurts, a cold FLUX.2 load that runs for minutes.
            # `label` is what will actually run, so the pair can't disagree.
            # Every image the job conditions on, not just the first. An edit takes
            # the scene in `init_image_hash` *and* subject references after it;
            # recording only the init left a reloaded turn showing fewer images
            # than the generate actually used. compose sends no init, so the same
            # expression covers every mode.
            record("user", req.display_prompt or req.prompt, label,
                   [h for h in (req.init_image_hash,) if h]
                   + list(req.ref_image_hashes) + list(req.control_map_hashes))

            _free_gpu_for_flux(req.ollama_url, [unet], emit,
                               always=req.unload_ollama)
            job.check()

            seed = req.seed if req.seed is not None else random.randint(0, 2**31 - 1)
            _run_job(
                mode=req.mode, prompt=req.prompt,
                init_image=init_image, ref_images=ref_images,
                control_maps=control_maps, unet=unet, label=label, seed=seed,
                emit=emit, record=record,
                steps=req.steps, guidance=req.guidance, strength=req.strength,
                enhance=req.enhance, width=req.width, height=req.height,
                seconds=req.seconds, control_kinds=req.control_kinds,
                structure_lock=req.structure_lock,
                control_strength=req.control_strength,
                canny_low=req.canny_low, canny_high=req.canny_high,
                parent_hash=req.init_image_hash,
            )
        except Exception as exc:
            # The turn already has its prompt; give it the outcome too, so a chat
            # opened later says what happened rather than ending on a question.
            if job.message_ids:
                stopped = job.cancel.is_set()
                record("assistant", "⏹ Stopped." if stopped else f"⚠️ {exc}",
                       fx.label(unet), [])
            raise
        finally:
            fx.release(threading.get_ident())
            if unet and not req.unload_ollama:
                _warm_after(req.ollama_url, req.warm_model, [unet])
        # Generate mode runs no Ollama model of its own, so titling must not load
        # one: use the title model only if it's still resident (e.g. the enhancer
        # when "unload before generating" is off), else title from the prompt.
        _name_chat(job, _loaded_or_none(req.ollama_url, req.title_model),
                   req.ollama_url)

    return _start_job(req.chat_id, "generate", work, lambda: _generate_job(req))


# --------------------------------------------------------------------------- #
# Agent mode: the model picks the workflow and writes the prompt
# --------------------------------------------------------------------------- #
def _agent_pick(req: "AgentRequest", role: str) -> str | None:
    """The user's model pick for a role: the video pick for animate, the image
    pick for everything else. One field for both meant picking Wan sent every
    image tool back to its default, and the reverse."""
    return req.video_model if role == fx.ROLE_ANIMATE else req.flux_model


AGENT_NO_MODEL = (
    "Agent mode needs an Ollama model with tool support and vision. None is "
    "installed — pull one from the "
    "sidebar's Model Manager."
)


@app.get("/api/agent/tools")
def agent_tools():
    """The tools the agent can be given, for the composer's Tools menu.

    Served rather than duplicated in the frontend so the menu can't offer something
    the backend won't run, and so an unavailable tool carries the same explanation
    in both places.
    """
    return {"tools": agent.catalog(), "defaults": agent.DEFAULT_TOOLS}


@app.post("/api/agent")
def agent_turn(req: AgentRequest):
    """Let a local model decide what to generate, then generate it.

    One planning turn, then every tool it called, in order. Deliberately not a
    reason-act loop: consulting the model between steps would mean unloading FLUX
    and reloading Ollama each time, and on a cold FLUX.2 that is minutes per step
    for a second opinion the model can't form anyway (it never sees the result —
    the image goes to the browser, not back into its context). So it plans once,
    Ollama is unloaded once, and the GPU is handed over exactly once.
    """
    if not fx.available():
        raise HTTPException(status_code=503, detail=FLUX_MISSING)

    eligible = oc.list_agent_models(req.ollama_url)
    if not eligible:
        raise HTTPException(status_code=503, detail=AGENT_NO_MODEL)
    if req.model not in eligible:
        detail = next(
            (d for d in oc.model_details(req.ollama_url) if d["name"] == req.model),
            None,
        )
        raise HTTPException(
            status_code=400,
            detail=oc.agent_shortfall(detail) if detail
            else f"{req.model} isn't installed.",
        )

    # Check the manifest resolves before promising anything, but don't decode it:
    # a ten-image conversation usually feeds one image to one tool, and the rest
    # would be loaded and thrown away. The images that get used are opened lazily
    # in the worker, once the model has said which ones it wants.
    for h in req.context_hashes:
        if db.image_path(h) is None:
            raise HTTPException(status_code=404, detail=f"image {h} not found")

    return _job_stream(_agent_job(req))


def _agent_job(req: AgentRequest) -> "jobs.Job":
    n_images = len(req.context_hashes)
    enabled = set(req.enabled_tools)
    # The user's own system prompt, if they set one, arrives as a leading system
    # message. It is folded into whichever brief this turn ends up using rather
    # than sent as a second system message: the brief has to come first and stay
    # first, and how a template merges a second one is model-specific.
    history = [m.model_dump(exclude_none=True) for m in req.messages]
    extra_system = []
    while history and history[0].get("role") == "system":
        extra_system.append(history.pop(0).get("content") or "")

    def brief(system: str) -> list[dict]:
        if any(s.strip() for s in extra_system):
            system += "\n\nThe user also set these standing instructions:\n" + "\n".join(
                s.strip() for s in extra_system if s.strip()
            )
        return [{"role": "system", "content": system}, *history]

    def work(job):
        emit = _emitter(job.emit)
        record = _recorder(req.chat_id, job)
        text, answered = "", False
        try:
            # Before anything slow, for the same reason /api/generate records
            # early: this thread outlives the request, so a reload must not be
            # able to lose the turn that started the work.
            record("user", req.prompt, req.model, list(req.attachment_hashes),
                   list(req.context_hashes))

            # Documents first, so the planner reads them whichever way the turn
            # goes: answered in words, or a prompt written from a character
            # sheet. `history` is what `brief` sends, so this lands in both.
            found = []
            if req.doc_ids:
                emit({"type": "status", "message": "Searching your documents…"})
                try:
                    found = _with_documents(
                        history, req.doc_ids, req.prompt, req.ollama_url,
                        "answer" if req.doc_prompts else "answer_only")
                    emit({"type": "sources", "sources": found})
                except Exception as exc:
                    emit({"type": "docs_error", "message":
                          f"Documents weren't searched: {exc}"})

            emit({"type": "status", "message": f"Thinking with {req.model}…"})
            think = req.think and oc.supports_thinking(req.ollama_url, req.model)
            calls = []

            # Is this a request to make an image at all? Settled first, on the
            # text alone, so a question is answered by a model that was never
            # shown a tool — see `agent.wants_image`. Skipped when no tool is
            # switched on, since the answer couldn't change anything.
            tools = agent.tool_schemas(enabled, n_images)
            if tools and not agent.wants_image(req.ollama_url, req.model, req.prompt):
                tools = []

            if tools:
                messages = brief(agent.system_prompt(enabled, n_images))
                for event in _relay(job, oc.stream_chat_tools(
                    req.ollama_url, req.model, messages, tools, think
                )):
                    if event["type"] == "token":
                        text += event["text"]
                        emit(event)
                    elif event["type"] == "tool_calls":
                        calls = event["calls"]
                    else:
                        emit(event)  # usage, for the context meter

            # Either this was a question, or the turn above produced nothing at
            # all — a dead end that leaves the user an empty bubble and no
            # reason for it. Both want the same thing: answer, with no tool
            # vocabulary in the way. Ollama is still loaded here, so the retry
            # costs a round trip and no model swap.
            if not calls and not text.strip():
                for event in _relay(job, oc.stream_chat(
                    req.ollama_url, req.model, brief(agent.answer_system()), think
                )):
                    if event["type"] == "token":
                        text += event["text"]
                    emit(event)

            # Validate everything before running anything. A plan that is half
            # impossible should say so up front rather than after four minutes
            # of sampling the half that worked.
            specs = []
            for index, call in enumerate(calls):
                try:
                    specs.append((index, call, agent.validate(
                        call["name"], call.get("arguments") or {}, n_images)))
                except ValueError as exc:
                    emit({"type": "tool_error", "index": index,
                          "name": call.get("name", ""), "message": str(exc)})

            # No tool calls is a normal outcome, not a failure: the model was
            # asked a question, or wants to know which image is meant. Its
            # answer is the whole turn.
            if text.strip():
                record("assistant", text.strip(), req.model, [], sources=found)
            answered = True
            if not specs:
                emit({"type": "done"})
                _name_chat(job, req.title_model or req.model, req.ollama_url)
                return

            unets = []
            for _, _, spec in specs:
                try:
                    role = fx.role_for_mode(spec["mode"])
                    unets.append(fx.resolve_unet(_agent_pick(req, role), role))
                except Exception:
                    unets.append("")  # unknown: forces the safe unload
            job.check()
            _free_gpu_for_flux(req.ollama_url, unets, emit,
                               always=req.unload_ollama)

            for index, call, spec in specs:
                # Stopped between steps: the ones still to come never start.
                job.check()
                step = _emitter(job.emit, tool_index=index)
                step({"type": "tool_call", "index": index, "name": call["name"],
                      "args": call.get("arguments") or {}})
                try:
                    role = fx.role_for_mode(spec["mode"])
                    unet = fx.resolve_unet(_agent_pick(req, role), role)
                    label = fx.label(unet)
                    seed = (req.seed if req.seed is not None
                            else random.randint(0, 2**31 - 1))
                    init_hash = (req.context_hashes[spec["init"]]
                                 if spec["init"] is not None else None)
                    ref_hashes = [req.context_hashes[i] for i in spec["refs"]]
                    prompt = spec["prompt"]
                    people = spec.get("people", False)
                    if spec["mode"] == "edit":
                        line = db.lineage(init_hash)
                        people = people or bool(line and line["people"])
                        root_ok = bool(line and db.image_path(line["root_hash"]))
                        prompt, root = agent.guard_edit(
                            prompt, people, line, root_ok)
                        # Last, so the guard's "final reference image" is it.
                        if root and root != init_hash and root not in ref_hashes:
                            step({"type": "status", "message":
                                  "Anchoring the face to the original photo…"})
                            ref_hashes.append(root)
                    _run_job(
                        mode=spec["mode"], prompt=prompt,
                        init_image=(_resolve(init_hash)
                                    if init_hash is not None else None),
                        ref_images=[_resolve(h) for h in ref_hashes],
                        control_maps=[], unet=unet, label=label, seed=seed,
                        emit=step, record=record,
                        steps=req.steps, guidance=req.guidance,
                        # The agent's aspect choice if it made one, else the
                        # size the user set in the generate settings.
                        width=spec.get("width") or req.width,
                        height=spec.get("height") or req.height,
                        seconds=spec.get("seconds"),
                        # It writes its own prompt to the same brief the
                        # enhancer uses, so wrapping it in the photoreal
                        # template on top would fight what it wrote.
                        enhance=False,
                        parent_hash=init_hash, people=people,
                    )
                except Exception as exc:
                    if job.cancel.is_set():
                        raise
                    # One failed step doesn't sink the others. The user still
                    # gets the images that worked, and a reason for the one
                    # that didn't.
                    logging.exception("agent tool %s failed", call["name"])
                    step({"type": "tool_error", "index": index,
                          "name": call["name"], "message": str(exc)})
            emit({"type": "done"})
            if not req.unload_ollama:
                _warm_after(req.ollama_url, req.model, unets)
            _name_chat(job, req.title_model or req.model, req.ollama_url)
        except Exception as exc:
            # Ended before the answer was recorded: keep what it had said, and why
            # it stopped, as `/api/chat` does.
            if not answered and job.message_ids:
                content = text.strip()
                if not job.cancel.is_set():
                    content = f"{content}\n\n⚠️ {exc}".strip()
                elif not content:
                    content = "⏹ Stopped."
                record("assistant", content, req.model, [])
            raise
        finally:
            fx.release(threading.get_ident())

    return _start_job(req.chat_id, "agent", work, lambda: _agent_job(req))


# --------------------------------------------------------------------------- #
# Documents (RAG): a library of text files and PDFs that chats can answer from
# --------------------------------------------------------------------------- #
class ReindexRequest(BaseModel):
    ollama_url: str = oc.DEFAULT_URL
    ocr_model: str = ""  # vision model for pages with no text layer; "" = skip them


class EmbedModelRequest(BaseModel):
    name: str


def _embed_model() -> str:
    return settings.embed_model(rag.DEFAULT_EMBED_MODEL)


def _doc_out(d: dict) -> dict:
    return {**d, "disk_bytes": rag.disk_bytes(d["id"])}


# One document is indexed at a time: each embeds on the same Ollama, and running them
# side by side only makes every one of them slower to become usable. The queue is
# here rather than in the page, so files waiting their turn survive a reload.
_index_lock = threading.Lock()


def _index_stream(doc_id: str, kind: str, ollama_url: str, ocr_model: str,
                  name: str = ""):
    """Build (or rebuild) one document's index, streaming progress as NDJSON."""
    def work(emit):
        db.update_document(doc_id, status="indexing", error=None)
        if not _index_lock.acquire(blocking=False):
            emit({"type": "status", "message": "Waiting for the document before it…"})
            _index_lock.acquire()
        try:
            facts = rag.build_index(doc_id, kind, ollama_url, _embed_model(),
                                    ocr_model or None, emit)
        except Exception as exc:
            db.update_document(doc_id, status="error", error=str(exc))
            raise
        finally:
            _index_lock.release()
        db.update_document(doc_id, status="ready", error=None, **facts)
        emit({"type": "doc", "doc": _doc_out(db.get_document(doc_id))})

    return _task("doc", f"doc-index:{doc_id}", {"doc_id": doc_id, "name": name}, work)


def _known_doc(doc_id: str) -> dict:
    d = db.get_document(doc_id)
    if d is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return d


@app.get("/api/docs")
def list_docs(ollama_url: str = oc.DEFAULT_URL):
    docs = [_doc_out(d) for d in db.list_documents()]
    model = _embed_model()
    return {
        "documents": docs,
        "embed_model": model,
        "embed_installed": rag.model_installed(ollama_url, model),
        "disk_bytes": sum(d["disk_bytes"] for d in docs),
    }


@app.post("/api/docs")
def upload_doc(
    file: UploadFile = File(...),
    ollama_url: str = Form(oc.DEFAULT_URL),
    ocr_model: str = Form(""),
):
    """Add a text file or PDF to the library and index it, streaming progress.

    Deduplicated by content: the same file uploaded twice is one document. A
    duplicate of one that never finished indexing is indexed again rather than
    handed back broken.
    """
    name = Path(file.filename or "document.txt").name
    kind = rag.kind_of(name, file.content_type)
    if kind is None:
        raise HTTPException(
            status_code=415,
            detail=f"{name}: only PDFs and text files can be added as documents.")
    data = file.file.read(rag.MAX_UPLOAD_BYTES + 1)
    if len(data) > rag.MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"{name} is over {rag.MAX_UPLOAD_BYTES // 2**20} MB.")
    if not data:
        raise HTTPException(status_code=400, detail=f"{name} is empty.")

    sha = rag.sha256(data)
    existing = db.document_by_hash(sha)
    if existing and existing["status"] == "ready":
        return StreamingResponse(
            iter([json.dumps({"type": "doc", "doc": _doc_out(existing),
                              "duplicate": True}) + "\n",
                  json.dumps({"type": "done"}) + "\n"]),
            media_type="application/x-ndjson")
    if existing:
        doc_id = existing["id"]
        db.update_document(doc_id, name=name)
    else:
        doc_id = db.create_document(name, sha, kind, len(data))
    rag.store_source(doc_id, name, data)
    return _index_stream(doc_id, kind, ollama_url, ocr_model, name)


@app.post("/api/docs/{doc_id}/reindex")
def reindex_doc(doc_id: str, req: ReindexRequest):
    """Rebuild a document's index — after changing the embedding model, or to retry
    one that failed (with a vision model picked this time, for a scanned PDF)."""
    d = _known_doc(doc_id)
    return _index_stream(doc_id, d["kind"], req.ollama_url, req.ocr_model, d["name"])


@app.delete("/api/docs/{doc_id}")
def delete_doc(doc_id: str):
    """Remove a document completely: its row, every chat's selection of it (by
    cascade), and its folder on disk — the original file and its index."""
    _known_doc(doc_id)
    db.delete_document(doc_id)
    rag.delete(doc_id)
    return {"ok": True}


@app.put("/api/settings/embed-model")
def embed_model_put(req: EmbedModelRequest, ollama_url: str = oc.DEFAULT_URL):
    settings.set_embed_model(req.name)
    model = _embed_model()
    return {"embed_model": model, "embed_installed": rag.model_installed(ollama_url, model)}


# --------------------------------------------------------------------------- #
# Ollama version / upgrade
# --------------------------------------------------------------------------- #
@app.get("/api/ollama/version")
def ollama_version(ollama_url: str = oc.DEFAULT_URL):
    return oc.version_info(ollama_url)


class UpgradeRequest(BaseModel):
    # Only when `/api/ollama/version` says one is needed. Handed to sudo for this
    # one upgrade (see `oc.upgrade`) and kept nowhere.
    password: str | None = None


@app.post("/api/ollama/upgrade")
def ollama_upgrade(req: UpgradeRequest | None = None, ollama_url: str = oc.DEFAULT_URL):
    if not oc.is_local(ollama_url):
        raise HTTPException(
            status_code=400,
            detail="Upgrade is only available for a local Ollama. Upgrade on the host instead.",
        )
    password = req.password if req else None
    return _task("ollama-upgrade", "ollama-upgrade", {},
                 lambda emit: oc.upgrade(ollama_url, emit, password))


# --------------------------------------------------------------------------- #
# Chat history persistence
# --------------------------------------------------------------------------- #
@app.post("/api/images")
def upload_images(req: ImagesRequest):
    """Store images (full + optional thumbnail), deduped. Returns their hashes."""
    return {"hashes": [db.save_image(it.full, it.thumb) for it in req.items]}


@app.post("/api/images/convert")
def convert_image(file: UploadFile = File(...)):
    """Re-encode an image the browser can't display (e.g. HEIC/HEIF from an iPhone)
    to PNG, returned as a data URL the page can show and send like any other.

    EXIF orientation is applied here, since the page treats the result as already
    upright, and the result is capped at the store's MAX_STORE_DIM — the store would
    downscale it to that anyway, so a full 12 MP PNG would only waste the round trip.
    """
    import io

    from PIL import Image, ImageOps, UnidentifiedImageError

    try:
        from pillow_heif import register_heif_opener
        register_heif_opener()
    except ImportError:
        pass  # Pillow alone still covers the other formats it knows

    data = file.file.read(80 * 1024 * 1024 + 1)
    if len(data) > 80 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image is too large (over 80 MB).")
    name = file.filename or "image"
    try:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img)
        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGBA" if "A" in img.getbands() else "RGB")
        img.thumbnail((images.MAX_STORE_DIM, images.MAX_STORE_DIM), Image.LANCZOS)
        out = io.BytesIO()
        img.save(out, format="PNG")
    except (UnidentifiedImageError, OSError, ValueError) as e:
        raise HTTPException(status_code=415, detail=f"{name}: couldn't read this image ({e}).")
    return {"data_url": "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()}


@app.get("/api/chats")
def get_chats():
    return {"chats": db.list_chats()}


@app.get("/api/chats/{chat_id}")
def get_chat(chat_id: str):
    chat = db.get_chat(chat_id)
    if chat is None:
        raise HTTPException(status_code=404, detail="Chat not found")
    # The chat's latest turn, so the page can follow one still running and offer
    # Retry on one that failed. While it runs, the rows it has written past its
    # prompt are left out: the page rebuilds them by replaying the job's events,
    # and would otherwise show an agent's early images twice.
    job = jobs.latest_for_chat(chat_id)
    chat["job"] = job.summary() if job else None
    if job and job.running:
        later = set(job.message_ids[1:])
        chat["messages"] = [m for m in chat["messages"] if m["id"] not in later]
    return chat


@app.put("/api/chats/{chat_id}")
def put_chat(chat_id: str, req: ChatUpsert):
    db.upsert_chat(
        chat_id,
        req.model,
        req.system_prompt,
        req.pinned_hashes,
        req.system_image_hash,
        req.doc_ids,
        req.doc_prompts,
    )
    return {"ok": True}


@app.post("/api/chats/{chat_id}/messages")
def add_message(chat_id: str, req: MessageAppend):
    msg_id = db.append_message(
        chat_id, req.role, req.content, req.model, req.image_hashes, req.context_hashes,
        req.sources,
    )
    return {"id": msg_id}


@app.post("/api/chats/{chat_id}/title")
def make_title(chat_id: str, req: TitleRequest):
    exchange = db.get_first_exchange(chat_id)
    if not exchange:
        raise HTTPException(status_code=404, detail="Chat has no messages")
    first_user, first_assistant = exchange
    title = oc.generate_title(req.ollama_url, req.model, first_user, first_assistant)
    if title:
        db.set_title(chat_id, title)
    return {"title": title}


@app.delete("/api/chats/{chat_id}/messages/{message_id}")
def remove_message(chat_id: str, message_id: str):
    db.delete_messages(chat_id, [message_id])
    return {"ok": True}


@app.delete("/api/chats/{chat_id}")
def remove_chat(chat_id: str):
    # A turn still running in it is stopped first, and told the chat is gone so it
    # writes nothing more. Most stop within a moment; one stuck in a model load
    # can't be interrupted, and `deleted` keeps whatever it does later harmless.
    job = jobs.latest_for_chat(chat_id)
    if job and job.running:
        job.deleted = True
        _cancel(job)
        job.wait(5)
    db.delete_chat(chat_id)
    return {"ok": True}


# --------------------------------------------------------------------------- #
# Jobs: the turns running (or recently run) in the background
# --------------------------------------------------------------------------- #
def _known_job(job_id: str) -> "jobs.Job":
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="That turn is no longer known.")
    return job


def _cancel(job: "jobs.Job") -> None:
    job.cancel.set()
    if job.kind != "chat" and job.thread_id is not None:
        fx.stop(job.thread_id)


@app.get("/api/tasks")
def list_tasks():
    """Running background tasks (downloads, indexing, the upgrade), so a page that
    comes back can find what it started and follow it again."""
    return {"tasks": [j.summary() for j in jobs.tasks()]}


@app.get("/api/jobs")
def list_jobs():
    """Running turns, so the sidebar can show which chats are busy."""
    return {"jobs": [j.summary() for j in jobs.running()]}


@app.get("/api/jobs/{job_id}/events")
def job_events(job_id: str, after: int = 0):
    """A turn's events from `after` on: everything so far, then live until it ends."""
    return _job_stream(_known_job(job_id), after)


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    job = _known_job(job_id)
    if job.running:
        _cancel(job)
    return {"ok": True}


@app.post("/api/jobs/{job_id}/retry")
def retry_job(job_id: str):
    """Run a finished turn again in place of itself: its rows go, a new job starts."""
    job = _known_job(job_id)
    if job.running:
        raise HTTPException(status_code=409, detail="That turn is still running.")
    if job.deleted or (job.chat_id and not db.chat_exists(job.chat_id)):
        raise HTTPException(status_code=404, detail="That chat was deleted.")
    if job.chat_id:
        busy = jobs.latest_for_chat(job.chat_id)
        if busy and busy.running:
            raise HTTPException(status_code=409,
                                detail="This chat is still working on a turn.")
        db.delete_messages(job.chat_id, job.message_ids)
    return _job_stream(job.rerun())


@app.on_event("shutdown")
def _unload_on_shutdown():
    try:
        oc.unload_all(oc.DEFAULT_URL)
    except Exception:
        pass
    try:
        fx.free()
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# Serve the built frontend (production). In dev, Vite serves on :5173.
# --------------------------------------------------------------------------- #
_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if _DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(_DIST), html=True), name="frontend")
