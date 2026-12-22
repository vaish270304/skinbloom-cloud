"""SkinBloom HTTPS scan API. Existing model weights and label order are required."""
import asyncio
import gc
import io
import logging
import os
import time
import uuid
import warnings
from pathlib import Path
from contextlib import asynccontextmanager
from collections import OrderedDict

import httpx
import numpy as np
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile, Request
from fastapi.responses import JSONResponse
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

LOG = logging.getLogger("skinbloom")
MODELS = Path(__file__).resolve().parent / "models"
CLASSES = {"acne": ["grade_0", "grade_1", "grade_2", "grade_3"],
           "pigmentation": ["negative", "positive"]}
MAX_PHOTO = 5 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 12_000_000
state = {"ready": False, "models": {}}
lock = asyncio.Lock()
limits = OrderedDict()

def config():
    url = os.getenv("SUPABASE_URL", "").rstrip("/")
    pub = os.getenv("SUPABASE_PUBLISHABLE_KEY", "")
    secret = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")
    if not url.startswith("https://") or not pub or not secret:
        raise RuntimeError("Missing HTTPS Supabase URL or server keys")
    return url, pub, secret

def admin_headers(key):
    headers = {"apikey": key}
    # Legacy service_role JWT uses bearer too; new sb_secret key uses apikey.
    if not key.startswith("sb_secret_"):
        headers["Authorization"] = "Bearer " + key
    return headers

def decode_image(raw):
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(raw)) as src:
            if src.format not in ("JPEG", "PNG"):
                raise ValueError("JPEG or PNG required")
            src.verify()
        with Image.open(io.BytesIO(raw)) as src:
            image = ImageOps.exif_transpose(src)
            image = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
            tensor = np.asarray(image, dtype=np.float32) / 255.0
    tensor = ((tensor - np.array([.485,.456,.406], np.float32)) /
              np.array([.229,.224,.225], np.float32)).transpose(2,0,1)[None].copy()
    return tensor

def infer_one(name, tensor):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    session = ort.InferenceSession(str(MODELS / f"{name}.onnx"), opts,
                                   providers=["CPUExecutionProvider"])
    try:
        logits = session.run(None, {session.get_inputs()[0].name: tensor})[0][0]
        if logits.shape != (len(CLASSES[name]),) or not np.isfinite(logits).all():
            raise ValueError("Unexpected model output")
        probabilities = np.exp(logits - logits.max())
        probabilities /= probabilities.sum()
        index = int(np.argmax(probabilities))
        confidence = float(probabilities[index])
        if name == "acne":
            label = CLASSES[name][index] if confidence >= .65 else "uncertain"
        else:
            label = "uncertain" if confidence < .75 else (
                "visible_signs" if index == 1 else "not_detected")
        return {"concern": name, "label": label, "model_version": "onnx-export-v1"}
    finally:
        del session
        gc.collect()

def model_check():
    import json
    # Synthetic input verifies shape/runtime only; no real scan or history record.
    tensor = np.zeros((1,3,224,224), dtype=np.float32)
    status = {}
    for name, classes in CLASSES.items():
        weights = MODELS / f"{name}.onnx"
        metrics = MODELS / f"{name}-metrics.json"
        try:
            if not weights.is_file() or not metrics.is_file():
                raise ValueError("Existing model or metrics missing")
            metadata = json.loads(metrics.read_text(encoding="utf-8-sig"))
            if metadata.get("classes") != classes or metadata.get("concern", name) != name:
                raise ValueError("Model class order does not match training metadata")
            infer_one(name, tensor)
            status[name] = {"ready": True}
        except Exception as exc:
            LOG.error("Model %s failed startup check: %s", name, type(exc).__name__)
            status[name] = {"ready": False, "reason": type(exc).__name__}
    state["models"] = status
    state["ready"] = all(m["ready"] for m in status.values())

@asynccontextmanager
async def lifespan(app):
    try:
        config()
        await run_in_threadpool(model_check)
    except Exception as exc:
        LOG.error("Startup check failed: %s", type(exc).__name__)
    yield

app = FastAPI(title="SkinBloom", lifespan=lifespan, docs_url=None, redoc_url=None,
              openapi_url=None)

@app.middleware("http")
async def bound_requests(request: Request, call_next):
    if request.url.path == "/api/scans/analyse":
        length = request.headers.get("content-length")
        if not length or not length.isdigit() or int(length) > MAX_PHOTO + 65536:
            return JSONResponse({"error": "Photo too large or request length missing"}, status_code=413)
        if not request.headers.get("authorization", "").startswith("Bearer "):
            return JSONResponse({"error": "Sign in to scan"}, status_code=401)
    return await call_next(request)

@app.exception_handler(HTTPException)
async def errors(_, exc):
    return JSONResponse({"error": str(exc.detail)}, status_code=exc.status_code)

@app.get("/")
@app.get("/api/health")
async def health():
    # No credentials, model predictions, user information, or filesystem paths.
    return JSONResponse({"app": "SkinBloom", "status": "running",
                         "ready": state["ready"], "models": state["models"]},
                        status_code=200 if state["ready"] else 503)

async def authenticated_user(client, base, public, authorization):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Sign in again")
    try:
        r = await client.get(base + "/auth/v1/user",
                             headers={"apikey": public, "Authorization": authorization})
    except httpx.HTTPError:
        raise HTTPException(503, "Account service is temporarily unavailable")
    if r.status_code in (401, 403):
        raise HTTPException(401, "Sign in again")
    if r.status_code != 200:
        raise HTTPException(503, "Account service is temporarily unavailable")
    try:
        return str(uuid.UUID(r.json()["id"]))
    except (KeyError, ValueError, TypeError):
        raise HTTPException(401, "Sign in again")

def check_limit(user):
    now = time.monotonic()
    previous = [t for t in limits.get(user, []) if now-t < 60]
    if len(previous) >= 4:
        raise HTTPException(429, "Please wait a minute before another scan")
    limits[user] = previous + [now]
    limits.move_to_end(user)
    while len(limits) > 2048:
        limits.popitem(last=False)

async def persist_scan(client, base, key, user, raw, mime, results):
    path = f"{user}/{uuid.uuid4()}.{ 'png' if mime == 'image/png' else 'jpg' }"
    headers = admin_headers(key)
    uploaded = False
    try:
        upload = await client.post(base + "/storage/v1/object/skin-scans/" + path,
                                   headers={**headers, "Content-Type": mime, "x-upsert": "false"},
                                   content=raw)
        if not upload.is_success:
            LOG.warning("Private scan upload failed: %s", upload.status_code)
            return False
        uploaded = True
        rows = [{"user_id": user, "concern": r["concern"], "result_label": r["label"],
                 "model_version": r["model_version"], "image_path": path} for r in results]
        response = await client.post(base + "/rest/v1/skin_scans",
                                     headers={**headers, "Prefer": "return=minimal"}, json=rows)
        if response.is_success:
            return True
        LOG.warning("Scan history insert failed: %s", response.status_code)
    except httpx.HTTPError as exc:
        LOG.warning("Scan persistence network error: %s", type(exc).__name__)
    # Keep a possibly referenced photo if the insert response was lost; never delete
    # an image after an ambiguous insert outcome.
    if uploaded and "response" in locals() and not response.is_success:
        try:
            await client.request("DELETE", base + "/storage/v1/object/skin-scans",
                                 headers=headers, json={"prefixes": [path]})
        except httpx.HTTPError:
            LOG.warning("Scan storage cleanup failed")
    return False

@app.post("/api/scans/analyse")
async def scan(photo: UploadFile = File(...), consent: str = Form("false"),
               authorization: str | None = Header(default=None)):
    if consent != "true":
        raise HTTPException(400, "Photo consent is required")
    if not state["ready"]:
        raise HTTPException(503, "Skin analysis is currently unavailable")
    if photo.content_type not in ("image/jpeg", "image/png"):
        raise HTTPException(400, "Choose a JPEG or PNG photo")
    base, pub, key = config()
    async with httpx.AsyncClient(timeout=20, follow_redirects=False, trust_env=False) as client:
        user = await authenticated_user(client, base, pub, authorization)
        check_limit(user)
        if lock.locked():
            raise HTTPException(503, "SkinBloom is processing another scan. Please retry shortly.")
        async with lock:
            raw = await photo.read(MAX_PHOTO + 1)
            if not raw or len(raw) > MAX_PHOTO:
                raise HTTPException(413, "Choose an image under 5 MB")
            try:
                tensor = await run_in_threadpool(decode_image, raw)
            except (ValueError, OSError, UnidentifiedImageError, Image.DecompressionBombError,
                    Image.DecompressionBombWarning):
                raise HTTPException(400, "Choose a clear JPEG or PNG photo")
            try:
                results = []
                for name in CLASSES:
                    results.append(await run_in_threadpool(infer_one, name, tensor))
            except Exception as exc:
                LOG.error("Scan inference failed: %s", type(exc).__name__)
                raise HTTPException(503, "Analysis is temporarily unavailable")
            saved = await persist_scan(client, base, key, user, raw, photo.content_type, results)
            return {"results": results, "saved": saved, "unavailable": []}
