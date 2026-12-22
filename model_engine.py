"""SkinBloom academic image inference. Never produces synthetic model results."""
from pathlib import Path
import io, os
from fastapi import FastAPI, UploadFile, File, HTTPException, Header
from PIL import Image, ImageOps, UnidentifiedImageError
from functools import lru_cache
from dotenv import load_dotenv

app = FastAPI(title='SkinBloom AI Service')
BASE = Path(__file__).resolve().parent
load_dotenv(BASE / '.env')
MODELS = BASE / 'models'
ALLOWED = {'acne': ['grade_0', 'grade_1', 'grade_2', 'grade_3'],
           'pigmentation': ['negative', 'positive']}

def model_status():
    status = {}
    for concern in ALLOWED:
        weights = MODELS / f'{concern}.onnx'
        metrics = MODELS / f'{concern}-metrics.json'
        status[concern] = {'weights_present': weights.is_file(), 'test_metrics_present': metrics.is_file()}
    return status

@lru_cache(maxsize=2)
def get_session(concern):
    import onnxruntime as ort
    return ort.InferenceSession(str(MODELS / f'{concern}.onnx'), providers=['CPUExecutionProvider'])

@app.get('/health')
def health():
    return {'status': 'running', 'models': model_status()}

def require_service_token(authorization: str | None):
    import secrets
    token = os.getenv('AI_SERVICE_TOKEN', '')
    if not token or not authorization or not secrets.compare_digest(authorization, f'Bearer {token}'):
        raise HTTPException(status_code=401, detail='AI service authentication required')

@app.post('/predict')
async def predict(photo: UploadFile = File(...), authorization: str | None = Header(default=None)):
    require_service_token(authorization)
    if photo.content_type not in ('image/jpeg', 'image/png'):
        raise HTTPException(400, detail='JPEG or PNG required')
    raw = await photo.read(5 * 1024 * 1024 + 1)
    if len(raw) > 5 * 1024 * 1024:
        raise HTTPException(413, detail='Image exceeds 5 MB')
    try:
        source = Image.open(io.BytesIO(raw))
        source.verify()
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert('RGB')
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, detail='Image could not be opened')
    available = [c for c in ALLOWED if (MODELS / f'{c}.onnx').is_file() and (MODELS / f'{c}-metrics.json').is_file()]
    unavailable = [c for c in ALLOWED if c not in available]
    if not available:
        raise HTTPException(503, detail='No trained, evaluated model is installed. Training is required.')
    try:
        import numpy as np
        tensor = np.asarray(image.resize((224, 224), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        tensor = ((tensor - np.array([.485,.456,.406], dtype=np.float32)) / np.array([.229,.224,.225], dtype=np.float32)).transpose(2,0,1)[None].copy()
        results = []
        for concern in available:
            classes = ALLOWED[concern]
            session = get_session(concern)
            logits = session.run(None, {session.get_inputs()[0].name: tensor})[0][0]
            if logits.shape != (len(classes),) or not np.isfinite(logits).all():
                raise ValueError('Invalid model output')
            probabilities = np.exp(logits - logits.max())
            probabilities /= probabilities.sum()
            index = int(np.argmax(probabilities))
            if concern == 'acne':
                # These are ACNE04 grading labels, NOT acne-vs-no-acne labels.
                label = classes[index] if float(probabilities[index]) >= .65 else 'uncertain'
            else:
                # For a separately audited binary pigmentation training set.
                # Thresholds deliberately do not assert clinical calibration.
                confidence = float(probabilities[index])
                label = 'uncertain' if confidence < .75 else ('visible_signs' if index == 1 else 'not_detected')
            results.append({'concern': concern, 'label': label,
                            'model_version': 'onnx-export-v1'})
        return {'results': results, 'unavailable': unavailable,
                'notice': 'Experimental educational analysis, not a diagnosis. Unavailable models are not simulated.'}
    except Exception as exc:
        raise HTTPException(503, detail='Model loading or inference failed; review server logs') from exc
