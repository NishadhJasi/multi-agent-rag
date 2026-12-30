from fastapi import FastAPI, File, HTTPException, UploadFile
from ingestion import extract_and_chunk_markdown, extract_and_chunk_pdf

app = FastAPI(title="Multi-Agent RAG API", version="0.1.0")


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "message": "Multi-Agent RAG backend is running",
    }


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    filename = file.filename or "unknown"
    lower_name = filename.lower()

    if not (lower_name.endswith(".pdf") or lower_name.endswith(".md")):
        raise HTTPException(
            status_code=400,
            detail="Only .pdf and .md files are supported.",
        )

    file_bytes = await file.read()

    if lower_name.endswith(".pdf"):
        chunks = extract_and_chunk_pdf(file_bytes, filename)
    else:
        chunks = extract_and_chunk_markdown(file_bytes, filename)

    return {
        "filename": filename,
        "total_chunks": len(chunks),
        "sample_chunks": chunks[:3],
    }