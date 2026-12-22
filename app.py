import io
import os
import uuid
import secrets
import httpx
from fastapi import FastAPI, File, Form, Header, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image
import model_engine

app = FastAPI(title="SkinBloom")

BASE = os.environ["SUPABASE_URL"].rstrip("/")
PUBLIC = os.environ["SUPABASE_PUBLISHABLE_KEY"]
SECRET = os.environ["SUPABASE_SERVICE_ROLE_KEY"]

TOKEN = secrets.token_hex(32)
os.environ["AI_SERVICE_TOKEN"] = TOKEN

@app.get("/")
@app.get("/api/health")
async def health():
    models = model_engine.model_status()
    ready = all(
        m["weights_present"] and m["test_metrics_present"]
        for m in models.values()
    )
    return {
        "app": "SkinBloom",
        "ready": ready,
        "models": models
    }

@app.post("/api/scans/analyse")
async def scan(
    photo: UploadFile = File(...),
    consent: str = Form("false"),
    authorization: str = Header("")
):
    if consent != "true":
        return JSONResponse(
            {"error": "Photo consent required"},
            status_code=400
        )

    if not authorization.startswith("Bearer "):
        return JSONResponse(
            {"error": "Sign in required"},
            status_code=401
        )

    async with httpx.AsyncClient(
        timeout=40
    ) as client:

        auth = await client.get(
            BASE + "/auth/v1/user",
            headers={
                "apikey": PUBLIC,
                "Authorization": authorization
            }
        )

        if auth.status_code != 200:
            return JSONResponse(
                {"error": "Please sign in again"},
                status_code=401
            )

        user_id = str(uuid.UUID(auth.json()["id"]))

        raw = await photo.read(5242881)

        if len(raw) > 5242880:
            return JSONResponse(
                {"error": "Photo exceeds 5 MB"},
                status_code=413
            )

        await photo.seek(0)

        try:
            result = await model_engine.predict(
                photo,
                "Bearer " + TOKEN
            )
        except HTTPException as error:
            return JSONResponse(
                {"error": str(error.detail)},
                status_code=error.status_code
            )

        admin = {"apikey": SECRET}

        if not SECRET.startswith("sb_secret_"):
            admin["Authorization"] = "Bearer " + SECRET

        extension = (
            "png" if photo.content_type == "image/png"
            else "jpg"
        )

        path = f"{user_id}/{uuid.uuid4()}.{extension}"

        upload = await client.post(
            BASE + "/storage/v1/object/skin-scans/" + path,
            headers={
                **admin,
                "Content-Type": photo.content_type
            },
            content=raw
        )

        saved = False

        if upload.is_success:
            rows = [
                {
                    "user_id": user_id,
                    "concern": item["concern"],
                    "result_label": item["label"],
                    "model_version": item["model_version"],
                    "image_path": path
                }
                for item in result["results"]
            ]

            response = await client.post(
                BASE + "/rest/v1/skin_scans",
                headers={
                    **admin,
                    "Prefer": "return=minimal"
                },
                json=rows
            )

            saved = response.is_success

        result["saved"] = saved
        return result
