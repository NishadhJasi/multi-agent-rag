from fastapi import FastAPI

app = FastAPI(title="Multi-Agent RAG API", version="0.1.0")


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "message": "Multi-Agent RAG backend is running",
    }