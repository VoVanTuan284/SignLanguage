"""FastAPI application entry point with predictor lifespan management."""

from contextlib import asynccontextmanager
import os

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routers import health, predict, reports
from src.inference.predictor import SignLanguagePredictor


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = SignLanguagePredictor()
    try:
        yield
    finally:
        app.state.predictor.close()


app = FastAPI(
    title="Vietnamese Sign Language Recognition API",
    description="Backend phục vụ nhiều kiến trúc mô hình nhận diện Ngôn ngữ Ký hiệu Tiếng Việt.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, prefix="/api/v1", tags=["Health"])
app.include_router(predict.router, prefix="/api/v1", tags=["Predict"])
app.include_router(reports.router, prefix="/api/v1", tags=["Reports"])
