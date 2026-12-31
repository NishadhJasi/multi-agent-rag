from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from ingestion import extract_and_chunk_markdown, extract_and_chunk_pdf
from vector_store import index_chunks, search_similar_chunks

app = FastAPI(title="Multi-Agent RAG API", version="0.2.0")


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

    indexed_count = index_chunks(chunks)

    return {
        "filename": filename,
        "total_chunks": len(chunks),
        "indexed_in_qdrant": indexed_count,
        "sample_chunks": chunks[:2],
    }


@app.get("/search")
async def search_documents(
    query: str = Query(..., description="Search query"),
    top_k: int = Query(3, ge=1, le=10),
):
    results = search_similar_chunks(query=query, top_k=top_k)
    return {
        "query": query,
        "results": results,
    }