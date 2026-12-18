
from fastapi import FastAPI
from app.api.routes import router
from app.core.logging_config import setup_logging

setup_logging()

app = FastAPI(
    title="ScholarBot API",
    description="A document-based AI question answering system using RAG.",
    version="1.0.0"
)

app.include_router(router)


@app.get("/")
def root():
    return {
        "message": "Welcome to ScholarBot API",
        "docs": "/docs"
    }
