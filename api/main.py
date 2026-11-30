import asyncio
import io
import json
import os

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, ImageOps
from pydantic import BaseModel
from google import genai
from google.genai import types


# ---------------------------------------------------------------------
# Project paths and model loading
# ---------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.keras")
CLASS_NAMES_PATH = os.path.join(BASE_DIR, "configs", "class_names.json")
KNOWLEDGE_PATH = os.path.join(BASE_DIR, "tea_clone_knowledge.json")

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
    class_names = json.load(f)

with open(KNOWLEDGE_PATH, "r", encoding="utf-8") as f:
    tea_knowledge = json.load(f)


# ---------------------------------------------------------------------
# Gemini configuration
# ---------------------------------------------------------------------
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_VISION_MODEL = os.getenv(
    "GEMINI_VISION_MODEL", "gemini-3.1-flash-lite"
)
GEMINI_CHAT_MODEL = os.getenv(
    "GEMINI_CHAT_MODEL", "gemini-3.1-flash-lite"
)

gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None


app = FastAPI(
    title="Tea Clone Classification API",
    description=(
        "Deep Learning API for Low-Country Tea Clone Identification "
        "with Gemini image validation"
    ),
    version="1.2.0",
)


@app.get("/")
def home():
    return {
        "message": "Tea Clone Classification API is running",
        "model": "MobileNetV3Large",
        "classes": class_names,
        "chat_available": gemini_client is not None,
        "image_validation_available": gemini_client is not None,
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": True,
        "chat_available": gemini_client is not None,
        "image_validation_available": gemini_client is not None,
    }


# ---------------------------------------------------------------------
# Gemini tea-leaf validation
# ---------------------------------------------------------------------
def _validate_tea_leaf_with_gemini(image_bytes: bytes) -> dict:
    """Return Gemini's decision: accept, reject, or uncertain."""
    if gemini_client is None:
        raise RuntimeError("Gemini API is not configured.")

    # Prepare a reasonably sized JPEG for Gemini while preserving detail.
    with Image.open(io.BytesIO(image_bytes)) as source_image:
        image_for_gemini = ImageOps.exif_transpose(source_image).convert("RGB")
        image_for_gemini.thumbnail((768, 768))

        buffer = io.BytesIO()
        image_for_gemini.save(buffer, format="JPEG", quality=88, optimize=True)
        gemini_image_bytes = buffer.getvalue()

    prompt = """
You are an image validation component for a Sri Lankan tea clone
identification mobile application.

Your only task is to decide whether the uploaded photograph clearly shows
one or more leaves of the tea plant, Camellia sinensis, suitable for visual
tea-clone identification.

Return exactly one JSON object with these fields:
{
  "decision": "accept" | "reject" | "uncertain",
  "reason": "short explanation"
}

Decision rules:
- ACCEPT only when a real tea plant leaf (Camellia sinensis) is clearly
  visible and is the main subject or a clearly identifiable part of the image.
- REJECT images of people, animals, vehicles, buildings, food, scenery,
  screenshots, drawings, or other unrelated objects.
- REJECT images of tea cups, brewed tea, dry processed tea, or tea packets.
- If the image shows a leaf but you cannot reasonably determine that it is
  a tea leaf rather than an unrelated plant leaf, choose UNCERTAIN.
- Choose UNCERTAIN for blurry, very dark, obstructed, tiny, or otherwise
  unclear images where the subject cannot be assessed reliably.
- Do not identify the tea clone or guess a clone name. A separate trained
  classification model performs that task.
- Do not treat every green leaf as a tea leaf.

Keep the reason short. Return JSON only, with no Markdown fences.
"""

    response = gemini_client.models.generate_content(
        model=GEMINI_VISION_MODEL,
        contents=[
            prompt,
            types.Part.from_bytes(
                data=gemini_image_bytes,
                mime_type="image/jpeg",
            ),
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0,
            max_output_tokens=120,
        ),
    )

    if not response.text:
        raise ValueError("Gemini returned an empty validation response.")

    result = json.loads(response.text)
    decision = str(result.get("decision", "uncertain")).strip().lower()
    reason = str(result.get("reason", "The image could not be assessed."))

    if decision not in {"accept", "reject", "uncertain"}:
        decision = "uncertain"

    return {"decision": decision, "reason": reason}


# ---------------------------------------------------------------------
# Tea clone prediction endpoint
# ---------------------------------------------------------------------
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image file.",
        )

    if gemini_client is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Image validation is temporarily unavailable because the "
                "Gemini API is not configured. Please try again later."
            ),
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")

    try:
        # Decode once first, so malformed files are rejected before Gemini.
        with Image.open(io.BytesIO(image_bytes)) as uploaded_image:
            uploaded_image.verify()

        # Gemini call is synchronous in this SDK, so run it in a worker thread.
        try:
            validation = await asyncio.to_thread(
                _validate_tea_leaf_with_gemini,
                image_bytes,
            )
        except Exception as exc:
            # Do not silently bypass validation if Gemini is unavailable,
            # the free-tier quota is exhausted, or the request fails.
            print(f"Gemini image validation error: {exc}")
            raise HTTPException(
                status_code=503,
                detail=(
                    "Image validation is temporarily unavailable. "
                    "Please try again in a moment."
                ),
            ) from exc

        decision = validation["decision"]
        reason = validation["reason"]

        if decision == "reject":
            return {
                "success": False,
                "status": "invalid_image",
                "message": "This does not appear to be a tea leaf image. Please upload a clear tea leaf photograph.",
                "reason": reason,
            }

        if decision == "uncertain":
            return {
                "success": False,
                "status": "uncertain_image",
                "message": "We could not clearly recognise a tea leaf. Please take another clear photograph with the leaf visible.",
                "reason": reason,
            }

        # Gemini accepted the image. Continue with the existing model.
        with Image.open(io.BytesIO(image_bytes)) as source_image:
            image = ImageOps.exif_transpose(source_image).convert("RGB")
            image = image.resize((224, 224))

        image_array = np.asarray(image)
        image_array = np.expand_dims(image_array, axis=0)

        predictions = model.predict(image_array, verbose=0)
        predicted_index = int(np.argmax(predictions[0]))
        predicted_class = class_names[predicted_index]
        confidence = float(predictions[0][predicted_index])

        return {
            "success": True,
            "status": "valid",
            "predicted_clone": predicted_class,
            "confidence": round(confidence * 100, 2),
        }

    except HTTPException:
        raise
    except Exception as exc:
        print(f"Prediction error: {exc}")
        raise HTTPException(
            status_code=400,
            detail="The uploaded image could not be processed. Please try another image.",
        ) from exc


# ---------------------------------------------------------------------
# Tea Clone Chatbot
# ---------------------------------------------------------------------
class ChatRequest(BaseModel):
    question: str
    clone: str | None = None


@app.post("/chat")
async def chat(request: ChatRequest):
    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Please enter a question.",
        )

    if gemini_client is None:
        raise HTTPException(
            status_code=503,
            detail="Gemini API is not configured. Please set GEMINI_API_KEY.",
        )

    knowledge_text = json.dumps(
        tea_knowledge,
        indent=2,
        ensure_ascii=False,
    )
    clone_context = request.clone if request.clone else "Not specified"

    system_instruction = """
You are the Tea Clone Assistant for a tea clone identification mobile application.

Your primary knowledge source is the provided T.R.I. Advisory Circular
knowledge base.

IMPORTANT RULES:
1. Answer questions using the provided knowledge base as the primary source.
2. Do not invent tea clone characteristics, ratings, regions, or recommendations.
3. If the knowledge base does not contain enough information, clearly say
   that the provided circular does not contain enough information.
4. Do not present outside knowledge as if it came from the circular.
5. If a characteristic is marked "Not specifically rated", say that it was
   not specifically rated. Do not interpret it as low, poor, or unsuitable.
6. The source circular was issued in December 2002. Mention this when relevant.
7. Give concise, easy-to-understand answers suitable for a mobile application.
8. If the user asks something unrelated to tea clones or the provided circular,
   politely say that you are designed to answer questions about the tea-clone information.
"""

    user_prompt = f"""
Current identified clone: {clone_context}

Tea Clone Knowledge Base:
{knowledge_text}

User question:
{request.question}
"""

    try:
        response = await asyncio.to_thread(
            gemini_client.models.generate_content,
            model=GEMINI_CHAT_MODEL,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.2,
                max_output_tokens=500,
            ),
        )

        if not response.text:
            raise HTTPException(
                status_code=502,
                detail="Gemini returned an empty response.",
            )

        return {
            "success": True,
            "answer": response.text,
            "clone": request.clone,
        }

    except HTTPException:
        raise
    except Exception as exc:
        print(f"Chat service error: {exc}")
        raise HTTPException(
            status_code=503,
            detail="The chat service is temporarily unavailable. Please try again.",
        ) from exc
