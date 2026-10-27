"""FastAPI application: dataset, training, recognition, sentence assembly, consent and pilot tooling."""
from __future__ import annotations

import json
import threading
import time
import warnings
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from . import config, demo, llm, reverse
from . import model as model_mod
from . import scenarios as scen
from .features import without_pose
from .people import AGE_BANDS, CONSENT_TEXT, CONSENT_VERSION, HANDS, SIGNER_RE, People
from .security import (
    COOKIE,
    OPEN_PATHS,
    BodyLimit,
    FailureLimiter,
    check_code,
    setup_logging,
)
from .store import Store, datasets
from .translator import assemble

SPELL_KINDS = ("letter", "digit")   # fingerspelled: static handshapes, recognised in "spell" mode

warnings.filterwarnings("ignore")
log = setup_logging()

Coord = Annotated[float, Field(allow_inf_nan=False, ge=-100, le=100)]
SignId = Annotated[str, Field(min_length=1, max_length=60, pattern=r"^[a-z0-9_]+$")]


class Frame(BaseModel):
    """One landmark frame as sent by the browser: 21 hand points x3 per hand, 7 pose points x3."""
    model_config = ConfigDict(extra="ignore")
    l: Annotated[list[Coord], Field(min_length=63, max_length=63)] | None = None
    r: Annotated[list[Coord], Field(min_length=63, max_length=63)] | None = None
    p: Annotated[list[Coord], Field(min_length=21, max_length=21)] | None = None


Frames = Annotated[list[Frame], Field(min_length=1, max_length=config.MAX_FRAMES)]


def wire(frames: list[Frame]) -> list[dict]:
    return [f.model_dump(exclude_none=True) for f in frames]


class SampleIn(BaseModel):
    label: SignId
    signer: str | None = Field(None, max_length=40)
    source: Literal["recording:own", "correction"] = "recording:own"
    frames: Frames


class PredictIn(BaseModel):
    frames: Frames
    top_k: int = Field(3, ge=1, le=10)
    # "words": whole-word and phrase signs only (continuous signing), "spell": letters and digits only
    # (fingerspelling), "all": every taught sign
    mode: Literal["all", "words", "spell"] = "all"


class TrainIn(BaseModel):
    augment: int = Field(config.DEFAULT_AUGMENT, ge=0, le=40)
    mirror: bool = False


class SignIn(BaseModel):
    label: str = Field(min_length=1, max_length=80)
    kind: str = Field("phrase", max_length=10)
    text: str | None = Field(None, max_length=200)
    question: bool = False
    pos: str | None = Field(None, max_length=10)


class SignPatch(BaseModel):
    label: str | None = Field(None, max_length=80)
    kind: str | None = Field(None, max_length=10)
    text: str | None = Field(None, max_length=200)
    question: bool | None = None
    pos: str | None = Field(None, max_length=10)


class TokenIn(BaseModel):
    id: str = Field(max_length=60)
    flags: dict[str, bool] = {}


class TranslateIn(BaseModel):
    ids: list[Annotated[str, Field(max_length=60)]] = Field(default_factory=list, max_length=200)
    tokens: list[TokenIn] = Field(default_factory=list, max_length=200)
    use_llm: bool = False


class TextIn(BaseModel):
    text: str = Field(min_length=1, max_length=500)


class HistoryIn(BaseModel):
    text: str = Field(min_length=1, max_length=1000)
    gloss: list[Annotated[str, Field(max_length=80)]] = Field(default_factory=list, max_length=60)
    method: str = Field("rules", max_length=10)


class FolderImportIn(BaseModel):
    path: str = Field(min_length=1, max_length=500)
    max_per_sign: int = Field(12, ge=1, le=200)
    dry_run: bool = False
    dataset: str | None = Field(None, max_length=40, pattern=r"^[a-z0-9:_-]+$")


class LoginIn(BaseModel):
    code: str = Field(min_length=1, max_length=200)


class SignerIn(BaseModel):
    consent: bool
    consent_version: str = Field(max_length=10)
    age_band: str = "prefer not to say"
    dominant_hand: str = "prefer not to say"
    region: str = Field("", max_length=40)
    guardian_consent: bool = False


class SessionIn(BaseModel):
    signer: str = Field(pattern=r"^S-[0-9a-f]{6}$")
    signs: list[SignId] = Field(min_length=1, max_length=3000)
    takes: int = Field(5, ge=1, le=50)


class TakeIn(BaseModel):
    sign: SignId
    accepted: bool
    frames: Frames | None = None


class MoveIn(BaseModel):
    index: int = Field(ge=0, le=3000)


class Guess(BaseModel):
    id: str = Field(max_length=60)
    label: str | None = Field(None, max_length=80)
    prob: float = Field(ge=0, le=1)
    novelty: float | None = Field(None, allow_inf_nan=False)


class FailureIn(BaseModel):
    frames: Frames
    predictions: list[Guess] = Field(default_factory=list, max_length=10)
    state: Literal["uncertain", "rejected", "corrected"]
    note: str | None = Field(None, max_length=200)


class FolderImporter:
    """Runs scripts/import_videos.py on a folder of the user's own computer, in a background thread."""

    def __init__(self, store: Store, extractor_factory=None):
        self.store = store
        self.extractor_factory = extractor_factory
        self.lock = threading.Lock()
        self.state = {"running": False, "done": 0, "total": 0, "current": "", "log": [], "error": None, "result": None}

    def _module(self):
        import importlib
        import sys

        scripts = str(config.ROOT / "scripts")
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        return importlib.import_module("import_videos")

    def _default_extractor(self, iv):
        def make():
            import download_models

            self.state["current"] = "Downloading landmark models (first time only)"
            if not download_models.fetch_all(config.FRONTEND_DIR / "models", quiet=True):
                raise RuntimeError("Could not download the MediaPipe model files. Check the internet connection, then try again.")
            return iv.make_extractor(config.FRONTEND_DIR / "models")
        return make

    def start(self, path: str, max_per_sign: int, dry_run: bool, dataset: str | None = None) -> None:
        root = Path(path.strip().strip('"\'').strip()).expanduser()
        if root.is_file() and root.suffix.lower() == ".zip":
            raise ValueError(f"That is a .zip file: {root}. Unzip it first (for a dataset split into several zips, "
                             "run: python scripts/merge_parts.py <new folder> <zip files...>) and paste the folder path.")
        if not root.is_dir():
            raise ValueError(f"That folder does not exist: {root}")
        iv = self._module()
        if not iv.find_videos(root):
            raise ValueError(
                "No videos or photos found. Each sign needs its own folder (for example A/photo1.jpg or "
                "Greetings/1. Hello/clip1.mp4); the folder just above the file is the sign's name.")
        with self.lock:
            if self.state["running"]:
                raise RuntimeError("an import is already running")
            self.state.update(running=True, done=0, total=0, current="Starting", log=[], error=None, result=None)
        threading.Thread(target=self._run, args=(iv, root, max_per_sign, dry_run, dataset), daemon=True).start()

    def _run(self, iv, root: Path, max_per_sign: int, dry_run: bool, dataset: str | None) -> None:
        msgs = self.state["log"]

        def say(msg: str) -> None:
            msgs.append(str(msg))
            del msgs[:-200]

        def progress(i: int, n: int, label: str) -> None:
            self.state.update(done=i, total=n, current=label)

        try:
            extractor = None
            if not dry_run:
                try:
                    extractor = (self.extractor_factory or self._default_extractor(iv))()
                except ImportError as e:
                    raise RuntimeError(f"Missing a library ({e.name}). Run once:  pip install -r requirements-import.txt") from e
                except SystemExit as e:
                    raise RuntimeError(str(e)) from e
            try:
                res = dict(iv.run(root, self.store, extractor, max_per_sign, None, dry_run, say, progress, dataset=dataset))
            finally:
                if hasattr(extractor, "close"):
                    extractor.close()
            res["dry_run"] = dry_run
            self.state["result"] = res
            self.state["done"] = self.state["total"]
        except Exception as e:  # noqa: BLE001 - background import thread: any failure is shown in the UI
            self.state["error"] = str(e)
        finally:
            self.state["running"] = False
            self.state["current"] = ""


class TrainingManager:
    """Runs training in a background thread and exposes progress."""

    def __init__(self, store: Store):
        self.store = store
        self.lock = threading.Lock()
        self.state = {"running": False, "stage": "", "progress": 0.0, "error": None, "report": None}
        self.model: model_mod.SignModel | None = None
        self.path = store.models_dir / "model.joblib"
        self.thresholds_path = store.models_dir / "thresholds.json"
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            try:
                self.model = model_mod.SignModel.load(self.path)
                self.state["report"] = self.model.meta.get("report")
            except ImportError as e:   # a CNN model saved where PyTorch was installed
                self.model = None
                self.state["error"] = f"The saved model needs {e.name or 'PyTorch'}: run pip install -r requirements.txt"
                log.warning("model_needs_package", extra={"fields": {"package": e.name}})
            except Exception:  # noqa: BLE001 - corrupted/incompatible model file: start without one, user retrains
                self.model = None

    def thresholds(self) -> dict:
        """Calibrated thresholds (scripts/evaluate.py --apply) or the defaults."""
        th = dict(config.DEFAULT_THRESHOLDS)
        try:
            th.update(json.loads(self.thresholds_path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
        return th

    def start(self, augment: int, mirror: bool) -> None:
        with self.lock:
            if self.state["running"]:
                raise RuntimeError("training already running")
            self.state.update(running=True, stage="Starting", progress=0.0, error=None)
        threading.Thread(target=self._run, args=(augment, mirror), daemon=True).start()

    def _progress(self, stage: str, frac: float) -> None:
        self.state["stage"], self.state["progress"] = stage, round(frac, 3)

    def _run(self, augment: int, mirror: bool) -> None:
        t0 = time.time()
        try:
            samples = [(label, frames, signer) for label, _sid, frames, signer in self.store.iter_samples_meta()]
            kinds = {v["id"]: v.get("kind", "word") for v in self.store.vocab()}
            samples = model_mod.training_view(samples, kinds)          # match what the live app sends
            mdl, report = model_mod.train(samples, augment=augment, mirror=mirror, progress=self._progress,
                                          meta={"train_view": config.TRAIN_VIEW,
                                                "spell_without_pose": config.SPELL_WITHOUT_POSE})
            mdl.save(self.path)
            self.model = mdl
            self.state["report"] = report
            log.info("trained", extra={"fields": {"signs": len(mdl.labels), "samples": report["n_real_samples"],
                                                  "seconds": round(time.time() - t0, 1)}})
        except Exception as e:  # noqa: BLE001 - background training thread: any failure is surfaced to the UI
            self.state["error"] = str(e)
            log.warning("training_failed", extra={"fields": {"error": type(e).__name__}})
        finally:
            self.state["running"] = False


def create_app(data_dir: Path | None = None, access_codes: list[str] | None = None) -> FastAPI:
    store = Store(data_dir)
    people = People(store.dir)
    trainer = TrainingManager(store)
    importer = FolderImporter(store)
    codes = config.ACCESS_CODES if access_codes is None else access_codes
    limiter = FailureLimiter(config.AUTH_MAX_FAILURES, config.AUTH_LOCK_SECONDS)
    app = FastAPI(title="ISL Translator", version=config.VERSION)
    app.state.importer, app.state.trainer, app.state.limiter = importer, trainer, limiter
    app.state.store = store

    def client_of(request: Request) -> str:
        return request.client.host if request.client else "?"

    @app.middleware("http")
    async def guard(request: Request, call_next):
        """Access code (when configured), JSON request log (no personal data) and safe default headers."""
        t0 = time.perf_counter()
        path = request.url.path
        if codes and path.startswith("/api") and path not in OPEN_PATHS:
            client = client_of(request)
            wait = limiter.locked(client)
            if wait:
                return JSONResponse({"detail": f"Too many wrong access codes. Try again in {int(wait) + 1} s."},
                                    status_code=429, headers={"Retry-After": str(int(wait) + 1)})
            given = request.headers.get("x-access-code") or request.cookies.get(COOKIE)
            if not check_code(given, codes):
                if given:
                    limiter.fail(client)
                return JSONResponse({"detail": "Access code required.", "login": True}, status_code=401)
        try:
            resp = await call_next(request)
        except Exception:
            log.exception("unhandled_error", extra={"fields": {"method": request.method, "path": _route(request)}})
            resp = JSONResponse({"detail": "internal error"}, status_code=500)
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("Referrer-Policy", "no-referrer")
        resp.headers.setdefault("Permissions-Policy", "camera=(self), microphone=(self), geolocation=()")
        if path == "/" or path.endswith((".html", ".js", ".css", ".webmanifest")) and "/vendor/" not in path:
            resp.headers["Cache-Control"] = "no-cache"   # browsers re-check the app's own files, so updates apply
        if path.startswith("/api"):
            log.info("request", extra={"fields": {"method": request.method, "path": _route(request),
                                                  "status": resp.status_code, "ms": round(1000 * (time.perf_counter() - t0), 1)}})
        return resp

    app.add_middleware(BodyLimit)
    if config.CORS_ORIGINS:
        from fastapi.middleware.cors import CORSMiddleware

        app.add_middleware(CORSMiddleware, allow_origins=config.CORS_ORIGINS, allow_credentials=True,
                           allow_methods=["GET", "POST", "PATCH", "DELETE"], allow_headers=["Content-Type", "X-Access-Code"])

    @app.exception_handler(ValueError)
    async def value_error(_request: Request, exc: ValueError):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    # ---- access ------------------------------------------------------------------------------
    @app.post("/api/login")
    def login(body: LoginIn, request: Request, response: Response):
        if not codes:
            return {"ok": True, "required": False}
        client = client_of(request)
        wait = limiter.locked(client)
        if wait:
            raise HTTPException(429, f"Too many wrong access codes. Try again in {int(wait) + 1} s.")
        if not check_code(body.code, codes):
            limiter.fail(client)
            raise HTTPException(401, "Wrong access code.")
        limiter.reset(client)
        response.set_cookie(COOKIE, body.code, httponly=True, samesite="strict", max_age=30 * 24 * 3600,
                            secure=request.url.scheme == "https")
        return {"ok": True, "required": True}

    @app.post("/api/logout")
    def logout(response: Response):
        response.delete_cookie(COOKIE)
        return {"ok": True}

    @app.get("/api/diagnostics")
    def diagnostics():
        import platform

        models_dir = config.FRONTEND_DIR / "models"
        try:
            probe = store.dir / ".write_test"
            probe.write_text("ok"); probe.unlink()
            writable = True
        except OSError:
            writable = False
        counts = store.counts()
        m = trainer.model
        return {
            "version": config.VERSION,
            "python": platform.python_version(),
            "data_dir": str(store.dir),
            "data_dir_writable": writable,
            "models_local": {f: (models_dir / f).exists() for f in config.MODEL_FILES},
            "vocab": len(counts),
            "signs_with_samples": sum(1 for n in counts.values() if n >= config.MIN_SAMPLES_PER_SIGN),
            "samples": sum(counts.values()),
            "model_ready": m is not None,
            "model_signs": len(m.labels) if m else 0,
            "model_stale": bool(m) and any(
                counts.get(l, 0) != (m.meta.get("report") or {}).get("samples_per_sign", {}).get(l) for l in counts if counts[l] >= config.MIN_SAMPLES_PER_SIGN),
            "thresholds_calibrated": bool(trainer.thresholds().get("calibrated")),
            "training": bool(trainer.state["running"]),
            "history_entries": len(store.history(10_000)),
            "access_control": bool(codes),
            "llm": llm.available(),
        }

    @app.get("/api/health")
    def health():
        return {"ok": True, "model_ready": trainer.model is not None, "llm": llm.available(), "access_control": bool(codes)}

    # ---- vocabulary -------------------------------------------------------
    @app.get("/api/vocab")
    def get_vocab():
        counts = store.counts()
        return [{**v, "samples": counts.get(v["id"], 0)} for v in store.vocab()]

    @app.post("/api/vocab")
    def add_sign(body: SignIn):
        return store.add_sign(body.label, body.kind, body.text, body.question, body.pos)

    @app.patch("/api/vocab/{sid}")
    def patch_sign(sid: str, body: SignPatch):
        try:
            return store.update_sign(sid, body.label, body.kind, body.text, body.question, body.pos)
        except KeyError:
            raise HTTPException(404, "unknown sign")

    @app.get("/api/packs")
    def get_packs():
        return store.pack_info()

    @app.post("/api/packs/{name}")
    def add_pack(name: str):
        try:
            return {"added": store.add_pack(name)}
        except KeyError:
            raise HTTPException(404, "unknown pack")

    @app.delete("/api/vocab/{sid}")
    def delete_sign(sid: str, samples: bool = True):
        store.delete_sign(sid, delete_samples=samples)
        return {"ok": True}

    # ---- samples ----------------------------------------------------------
    def _save_sample(label: str, frames: list[dict], signer: str | None, source: str) -> str:
        from .features import parse_frames, trim

        trim(*parse_frames(frames))                       # reject recordings with no usable hand data
        try:
            return store.add_sample(label, frames, signer, source=source)
        except KeyError as e:
            raise HTTPException(404, str(e))

    @app.post("/api/samples")
    def add_sample(body: SampleIn):
        sid = _save_sample(body.label, wire(body.frames), body.signer, body.source)
        return {"id": sid, "count": store.counts().get(body.label, 0)}

    @app.get("/api/samples/{label}")
    def list_samples(label: str):
        return {"ids": store.list_sample_ids(label)}

    @app.get("/api/samples/{label}/{sid}")
    def get_sample(label: str, sid: str):
        try:
            return {"frames": store.load_sample(label, sid)}
        except (FileNotFoundError, ValueError):
            raise HTTPException(404, "sample not found")

    @app.delete("/api/samples/{label}/{sid}")
    def delete_sample(label: str, sid: str):
        ok = store.delete_sample(label, sid)
        return {"deleted": ok, "count": store.counts().get(label, 0)}

    @app.delete("/api/samples/{label}")
    def delete_label(label: str):
        return {"deleted": store.delete_label_samples(label)}

    @app.get("/api/provenance")
    def provenance():
        """Sample counts per source with the source's licence (what the data card is built from)."""
        reg, out = datasets(), {}
        for m in store.sample_meta().values():
            src = m.get("source") or "untagged"
            out[src] = out.get(src, 0) + 1
        info = lambda s: reg.get(s.split(":", 1)[1] if s.startswith("dataset:") else s, {})
        return [{"source": s, "samples": n, "licence": info(s).get("licence", "unknown - check before commercial use"),
                 "title": info(s).get("title", s)} for s, n in sorted(out.items())]

    # ---- consent, signers and recording sessions ----------------------------------------------
    @app.get("/api/consent")
    def consent_text():
        return {"version": CONSENT_VERSION, "text": CONSENT_TEXT, "age_bands": AGE_BANDS, "hands": HANDS}

    @app.get("/api/signers")
    def get_signers():
        counts = store.signer_counts()
        reg = people.signers()
        return {"signers": [{**r, "samples": counts.get(sid, 0)} for sid, r in reg.items()],
                "other_tags": {k: v for k, v in counts.items() if k not in reg}}

    @app.post("/api/signers")
    def add_signer(body: SignerIn):
        return people.add_signer(body.consent, body.consent_version, body.age_band, body.dominant_hand,
                                 body.region, body.guardian_consent)

    @app.delete("/api/signers/{signer}")
    def withdraw_signer(signer: str, retrain: bool = True):
        """Withdraw consent: delete every sample, session and failure-log entry of the signer, then
        retrain (when a model exists) so no trained model keeps using their data."""
        if not SIGNER_RE.fullmatch(signer):
            raise HTTPException(400, "not a signer id")
        n = store.delete_signer_samples(signer)
        out = {"samples_deleted": n, **people.withdraw(signer), "retraining": False}
        if retrain and trainer.model is not None and n:
            try:
                trainer.start(config.DEFAULT_AUGMENT, False)
                out["retraining"] = True
            except RuntimeError:
                out["retraining"] = "already running - train again when it finishes"
            except ValueError:
                pass
        log.info("signer_withdrawn", extra={"fields": {"samples_deleted": n}})
        return out

    @app.get("/api/sessions")
    def list_sessions():
        return people.sessions()

    @app.post("/api/sessions")
    def new_session(body: SessionIn):
        known = store.vocab_map()
        bad = [s for s in body.signs if s not in known]
        if bad:
            raise HTTPException(400, f"unknown signs: {', '.join(bad[:5])}")
        try:
            return people.new_session(body.signer, body.signs, body.takes)
        except PermissionError as e:
            raise HTTPException(403, str(e))

    @app.get("/api/sessions/{sid}")
    def get_session(sid: str):
        try:
            return people.session(sid)
        except KeyError:
            raise HTTPException(404, "unknown session")

    @app.post("/api/sessions/{sid}/takes")
    def session_take(sid: str, body: TakeIn):
        """The operator accepted (saved) or rejected one take of the current sign."""
        try:
            s = people.session(sid)
        except KeyError:
            raise HTTPException(404, "unknown session")
        if not people.has_consent(s["signer"]):
            raise HTTPException(403, "this signer has withdrawn or has no consent on record")
        sample_id = None
        if body.accepted:
            if not body.frames:
                raise HTTPException(400, "an accepted take needs its frames")
            sample_id = _save_sample(body.sign, wire(body.frames), s["signer"], "recording:session")
        return {"session": people.record_take(sid, body.sign, body.accepted), "sample_id": sample_id}

    @app.post("/api/sessions/{sid}/move")
    def session_move(sid: str, body: MoveIn):
        try:
            return people.move(sid, body.index)
        except KeyError:
            raise HTTPException(404, "unknown session")

    # ---- opt-in failure log --------------------------------------------------------------------
    @app.post("/api/failures")
    def add_failure(body: FailureIn):
        """Only called when the user ticked "keep a log of signs it could not understand"."""
        people.log_failure({"state": body.state, "note": body.note, "frames": wire(body.frames),
                            "predictions": [g.model_dump(exclude_none=True) for g in body.predictions]})
        return {"ok": True}

    @app.get("/api/failures")
    def list_failures(limit: int = 200):
        return people.failures(max(1, min(limit, 2000)))

    @app.delete("/api/failures")
    def clear_failures():
        return {"deleted": people.clear_failures()}

    # ---- training ---------------------------------------------------------
    @app.post("/api/train")
    def start_train(body: TrainIn):
        try:
            trainer.start(body.augment, body.mirror)
        except RuntimeError as e:
            raise HTTPException(409, str(e))
        return {"started": True}

    @app.get("/api/train/status")
    def train_status():
        return trainer.state

    @app.get("/api/model")
    def model_info():
        m = trainer.model
        return {"ready": m is not None, "labels": m.labels if m else [], "report": trainer.state["report"],
                "thresholds": trainer.thresholds()}

    @app.get("/api/demo")
    def demo_preset():
        """The strongest signs of the current model and demo sentences made only from them."""
        m = trainer.model
        evaluation = None
        try:   # held-out evaluation of the app's data (scripts/evaluate.py), if there is one
            evaluation = json.loads((config.ROOT / "reports" / "eval.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        return demo.preset(m.meta.get("report") if m else None, store.vocab_map(), evaluation)

    # ---- recognition & translation ---------------------------------------
    @app.post("/api/predict")
    def predict(body: PredictIn):
        if trainer.model is None:
            raise HTTPException(409, "No trained model yet. Record samples and train first.")
        vocab = store.vocab_map()
        allow = None
        if body.mode != "all":
            spell = body.mode == "spell"
            allow = lambda sid: (vocab.get(sid, {}).get("kind") in SPELL_KINDS) == spell
        frames = wire(body.frames)
        if body.mode == "spell" and trainer.model.meta.get("spell_without_pose"):
            frames = without_pose(frames)              # letters/digits were learned without the body pose
        preds = trainer.model.predict(frames, max(body.top_k, 2), allow)
        out = []
        for p in preds:
            v = vocab.get(p["id"])
            if v:
                out.append({**p, "label": v["label"], "kind": v["kind"], "text": v["text"]})
        th = trainer.thresholds()
        return {"predictions": out[:body.top_k], "state": model_mod.confidence_state(out, th), "thresholds": th}

    @app.post("/api/translate")
    def translate(body: TranslateIn):
        tokens = [t.model_dump() for t in body.tokens] or body.ids
        out = assemble(tokens, store.vocab_map())
        if body.use_llm and llm.available():
            better = llm.refine(out["parts"], out["text"])
            if better:
                out["rules_text"], out["text"], out["method"] = out["text"], better, "ai"
        return out

    # ---- English -> sign ---------------------------------------------------
    @app.post("/api/text-to-sign")
    def text_to_sign(body: TextIn):
        out = reverse.plan(body.text, store.vocab_map())
        for s in out["signs"]:
            s["sample_id"] = store.representative_sample(s["id"])
        out["playable"] = sum(1 for s in out["signs"] if s["sample_id"])
        return out

    @app.get("/api/scenarios")
    def get_scenarios():
        return scen.check(scen.load(config.SCENARIO_DIR), store.vocab_map(), store.counts())

    # ---- conversation history ---------------------------------------------
    @app.get("/api/history")
    def get_history(limit: int = 200):
        return store.history(max(1, min(limit, 2000)))

    @app.post("/api/history")
    def add_history(body: HistoryIn):
        return store.add_history(body.text, body.gloss, body.method)

    @app.delete("/api/history")
    def clear_history():
        store.clear_history()
        return {"ok": True}

    # ---- dataset export / import -----------------------------------------
    @app.get("/api/export")
    def export_dataset():
        return Response(
            store.export_zip(),
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="isl-dataset.zip"'},
        )

    @app.post("/api/import")
    async def import_dataset(request: Request):
        data = await request.body()
        try:
            return store.import_zip(data)
        except Exception as e:  # noqa: BLE001 - untrusted user upload: any parse failure is a 400, never a 500
            raise HTTPException(400, f"import failed: {e}")

    @app.post("/api/import-folder")
    def import_folder(body: FolderImportIn, request: Request):
        host = request.client.host if request.client else ""
        if host not in ("127.0.0.1", "::1", "localhost", "testclient"):
            raise HTTPException(403, "Importing from a folder only works from the computer the app runs on.")
        try:
            importer.start(body.path, body.max_per_sign, body.dry_run, body.dataset)
        except RuntimeError as e:
            raise HTTPException(409, str(e))
        return {"started": True}

    @app.get("/api/import-folder/status")
    def import_folder_status():
        return importer.state

    # ---- frontend ---------------------------------------------------------
    if config.FRONTEND_DIR.exists():
        app.mount("/", StaticFiles(directory=config.FRONTEND_DIR, html=True), name="frontend")
    return app


def _route(request: Request) -> str:
    """The route template ("/api/samples/{label}/{sid}"), so ids never end up in the logs."""
    r = request.scope.get("route")
    return getattr(r, "path", None) or ("/api/?" if request.url.path.startswith("/api") else "static")


app = create_app()
