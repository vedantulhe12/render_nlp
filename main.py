import os
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch
from contextlib import asynccontextmanager
from sklearn.ensemble import IsolationForest
import logging
import time
from typing import Optional

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Environment variables with defaults
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",")
HF_MODEL_QNA = os.getenv("HF_MODEL_QNA", "Vedant367/model_qna")
HF_MODEL_ANOMALY = os.getenv("HF_MODEL_ANOMALY", "Vedant367/models_anamoly")
ENVIRONMENT = os.getenv("ENVIRONMENT", "production")
LOG_LEVEL = os.getenv("LOG_LEVEL", "info")

# Global models storage
models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models during startup and cleanup on shutdown"""
    logger.info("🚀 Starting Repair NLP Assistant API...")
    start_time = time.time()
    
    try:
        logger.info(f"📦 Loading Q&A model: {HF_MODEL_QNA}")
        models['qna_tokenizer'] = T5Tokenizer.from_pretrained(HF_MODEL_QNA)
        models['qna_model'] = T5ForConditionalGeneration.from_pretrained(HF_MODEL_QNA)
        logger.info("✅ Q&A model loaded successfully")
        
        logger.info(f"🔍 Loading anomaly detection model: {HF_MODEL_ANOMALY}")
        models['encoder_model'] = SentenceTransformer(HF_MODEL_ANOMALY)
        logger.info("✅ Anomaly detection model loaded successfully")
        
        # Initialize anomaly detector
        logger.info("🔧 Initializing anomaly detector...")
        models['anomaly_detector_model'] = IsolationForest(
            contamination=0.1,
            random_state=42,
            n_estimators=100
        )
        
        # Pre-train with normal repair steps
        normal_repair_steps = [
            "Remove the screws from the back panel carefully",
            "Disconnect the battery connector gently", 
            "Lift the battery out of the device slowly",
            "Insert the new battery into the correct position",
            "Connect the battery connector securely",
            "Replace the back panel screws tightly",
            "Power on the device to test functionality",
            "Check all connections are properly secured",
            "Ensure proper alignment of all components",
            "Use appropriate tools for safe disassembly",
            "Clean the connectors before reconnecting",
            "Apply thermal paste if required for CPU",
            "Check for any loose cables after assembly",
            "Test all ports and functions after repair",
            "Document the repair process for reference"
        ]
        
        normal_embeddings = models['encoder_model'].encode(normal_repair_steps)
        models['anomaly_detector_model'].fit(normal_embeddings)
        
        load_time = time.time() - start_time
        logger.info(f"✅ All models loaded successfully in {load_time:.2f} seconds!")
        
    except Exception as e:
        logger.error(f"❌ Error loading models: {e}")
        raise e
    
    yield
    
    # Cleanup
    logger.info("🧹 Cleaning up resources...")
    models.clear()

# Initialize FastAPI
app = FastAPI(
    title="Repair NLP Assistant API",
    description="AI-powered repair assistance with Q&A and anomaly detection capabilities",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# Pydantic models
class QARequest(BaseModel):
    question: str

class QAResponse(BaseModel):
    answer: str
    processing_time: Optional[float] = None

class AnomalyRequest(BaseModel):
    step_text: str

class AnomalyResponse(BaseModel):
    step_text: str
    is_anomaly: bool
    score: float
    status: str
    processing_time: Optional[float] = None

class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    version: str
    environment: str
    uptime_seconds: Optional[float] = None

# Startup time tracking
startup_time = time.time()

@app.get("/", response_model=HealthResponse, summary="Health check endpoint")
def health_check():
    """Check if the API is running and models are loaded"""
    models_ready = all(key in models for key in ['qna_model', 'qna_tokenizer', 'encoder_model', 'anomaly_detector_model'])
    uptime = time.time() - startup_time
    
    return HealthResponse(
        status="healthy" if models_ready else "loading",
        models_loaded=models_ready,
        version="1.0.0",
        environment=ENVIRONMENT,
        uptime_seconds=uptime
    )

@app.get("/health", response_model=HealthResponse, summary="Detailed health check")
def detailed_health_check():
    """Detailed health check with model status"""
    return health_check()

@app.post("/ask", response_model=QAResponse, summary="Ask a repair-related question")
def ask_question(request: QARequest):
    """
    Generate an answer to a repair-related question using the AI model.
    
    - **question**: The repair question to answer (required)
    
    Returns a comprehensive answer based on repair domain knowledge.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    
    if 'qna_model' not in models or 'qna_tokenizer' not in models:
        raise HTTPException(
            status_code=503, 
            detail="AI models are still loading. Please try again in a moment."
        )
    
    start_time = time.time()
    
    try:
        # Prepare input for T5 model
        input_text = f"question: {request.question.strip()}"
        
        # Tokenize input
        input_ids = models['qna_tokenizer'](
            input_text, 
            return_tensors="pt", 
            max_length=512, 
            truncation=True,
            padding=True
        ).input_ids
        
        # Generate answer
        with torch.no_grad():
            outputs = models['qna_model'].generate(
                input_ids, 
                max_length=512, 
                num_beams=4, 
                no_repeat_ngram_size=2, 
                early_stopping=True,
                do_sample=False,
                temperature=1.0
            )
        
        # Decode and clean answer
        answer = models['qna_tokenizer'].decode(outputs[0], skip_special_tokens=True)
        
        # Remove any residual formatting
        if answer.lower().startswith("question:"):
            answer = answer[9:].strip()
        
        processing_time = time.time() - start_time
        
        if not answer:
            answer = "I couldn't generate a good answer for that question. Please try rephrasing it or asking about a different repair topic."
        
        return QAResponse(
            answer=answer,
            processing_time=processing_time
        )
    
    except Exception as e:
        logger.error(f"❌ Error in Q&A generation: {e}")
        raise HTTPException(
            status_code=500, 
            detail=f"Error generating answer: {str(e)[:100]}"
        )

@app.post("/detect", response_model=AnomalyResponse, summary="Detect anomalies in repair steps")
def detect_anomaly(request: AnomalyRequest):
    """
    Analyze a repair step to detect potential anomalies or dangerous procedures.
    
    - **step_text**: The repair step to analyze (required)
    
    Returns safety analysis with anomaly score and status.
    """
    if not request.step_text.strip():
        raise HTTPException(status_code=400, detail="Step text cannot be empty")
    
    if 'encoder_model' not in models or 'anomaly_detector_model' not in models:
        raise HTTPException(
            status_code=503,
            detail="Anomaly detection models are still loading. Please try again in a moment."
        )

    start_time = time.time()

    try:
        # Generate embedding
        embedding = models['encoder_model'].encode([request.step_text.strip()])
        
        # Get anomaly prediction and score
        score = models['anomaly_detector_model'].decision_function(embedding)[0]
        prediction = models['anomaly_detector_model'].predict(embedding)[0]
        is_anomaly = prediction == -1
        
        # Determine status
        if is_anomaly:
            status = "DANGEROUS"
        else:
            status = "SAFE"
        
        processing_time = time.time() - start_time
        
        return AnomalyResponse(
            step_text=request.step_text,
            is_anomaly=is_anomaly,
            score=float(score),
            status=status,
            processing_time=processing_time
        )
        
    except Exception as e:
        logger.error(f"❌ Error in anomaly detection: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error in anomaly detection: {str(e)[:100]}"
        )

@app.get("/models", summary="Get model information")
def get_model_info():
    """Get information about loaded models"""
    return {
        "qna_model": HF_MODEL_QNA,
        "anomaly_model": HF_MODEL_ANOMALY,
        "models_loaded": {
            "qna_tokenizer": "qna_tokenizer" in models,
            "qna_model": "qna_model" in models,
            "encoder_model": "encoder_model" in models,
            "anomaly_detector": "anomaly_detector_model" in models
        },
        "total_models": len(models)
    }

# Error handlers
@app.exception_handler(404)
async def not_found_handler(request, exc):
    return {"error": "Endpoint not found", "status_code": 404}

@app.exception_handler(500)
async def internal_error_handler(request, exc):
    return {"error": "Internal server error", "status_code": 500}

# Add startup event logging
@app.on_event("startup")
async def startup_event():
    logger.info("🌟 Repair NLP Assistant API is starting up...")
    logger.info(f"🔧 Environment: {ENVIRONMENT}")
    logger.info(f"🌐 CORS Origins: {CORS_ORIGINS}")

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(
        "main:app", 
        host="0.0.0.0", 
        port=port, 
        reload=False,  # Disable reload in production
        log_level=LOG_LEVEL.lower()
    )