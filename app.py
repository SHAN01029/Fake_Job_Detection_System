from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import pandas as pd
import joblib
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

model = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global model
    try:
        model = joblib.load("model.pkl")
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise
    yield


app = FastAPI(lifespan=lifespan)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class Job(BaseModel):
    title: str
    company_profile: str = ""
    description: str = ""
    requirements: str = ""

    employment_type: str = "Unknown"
    required_experience: str = "Unknown"
    required_education: str = "Unknown"

    telecommuting: int = Field(default=0, ge=0, le=1)
    has_company_logo: int = Field(default=0, ge=0, le=1)
    has_questions: int = Field(default=0, ge=0, le=1)


@app.get("/")
def home():
    return FileResponse("index.html")


@app.get("/health")
def health_check():
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "healthy"}


@app.post("/predict")
def predict(job: Job):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        text = f"{job.title} {job.company_profile} {job.description} {job.requirements}".strip()
        row = pd.DataFrame([{
            "text": text,
            "employment_type": job.employment_type,
            "required_experience": job.required_experience,
            "required_education": job.required_education,
            "telecommuting": job.telecommuting,
            "has_company_logo": job.has_company_logo,
            "has_questions": job.has_questions
        }])

        if not hasattr(model, "predict_proba"):
            raise HTTPException(status_code=500, detail="Model does not support probability predictions")

        proba = model.predict_proba(row)[0]
        # Find index of fraudulent class (class == 1)
        try:
            fraud_idx = list(model.classes_).index(1)
        except ValueError:
            fraud_idx = 1  # fallback if class 1 not found

        prob = float(proba[fraud_idx])
        return {"fraudulent": int(prob > 0.5), "probability": round(prob, 2)}

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Prediction error")
        raise HTTPException(status_code=500, detail=str(e))