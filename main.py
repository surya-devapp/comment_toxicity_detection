from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from contextlib import asynccontextmanager
import os
import torch
from utils import load_inference_model, predict_toxicity, get_toxicity_status, detect_language

# 1. Define Request/Response Schemas using Pydantic
class CommentRequest(BaseModel):
    text: str
    safe_t: float = 0.4
    toxic_t: float = 0.7
    mask_entities: bool = True

class ToxicityResponse(BaseModel):
    status: str
    cleaned_text: str
    probabilities: dict
    language_detected: str

# 2. Lifecycle Manager (Replaces st.cache_resource)
ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = 'models/toxicity_model.pth'
    tokenizer_path = 'models/tokenizer.pkl'
    if os.path.exists(model_path) and os.path.exists(tokenizer_path):
        model, tokenizer = load_inference_model(model_path, tokenizer_path, vocab_size=15000)
        ml_models["model"] = model
        ml_models["tokenizer"] = tokenizer
    else:
        print("Warning: Model files not found.")
    yield
    ml_models.clear()

from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Toxicity Detection API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    return {"message": "Welcome to the Toxicity Detection API. Visit /docs for interactive documentation."}

# 3. Create the API Endpoint (Replaces the "Predict" button logic)
@app.post("/predict", response_model=ToxicityResponse)
async def predict_comment(request: CommentRequest):
    if "model" not in ml_models:
        raise HTTPException(status_code=503, detail="Model not loaded.")
        
    lang = detect_language(request.text)
    
    results, cleaned_text = predict_toxicity(
        request.text, 
        ml_models["model"], 
        ml_models["tokenizer"], 
        mask_entities=request.mask_entities
    )
    
    status, _ = get_toxicity_status(results, request.safe_t, request.toxic_t)
    
    # Convert numpy.float32 to standard python float for JSON serialization
    safe_results = {k: float(v) for k, v in results.items()}
    
    return {
        "status": status,
        "cleaned_text": cleaned_text,
        "probabilities": safe_results,
        "language_detected": lang
    }
