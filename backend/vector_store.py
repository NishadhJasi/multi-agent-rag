import uuid
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

COLLECTION_NAME = "documents"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
VECTOR_SIZE = 384

# Initialize local Qdrant storage and embedding model
client = QdrantClient(path="./qdrant_data")
embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)


def ensure_collection_exists() -> None:
    """Create the Qdrant collection if it doesn't exist yet."""
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )


def index_chunks(chunks: list[dict]) -> int:
    """Embed chunks locally and upsert them into Qdrant with metadata."""
    ensure_collection_exists()
    if not chunks:
        return 0

    texts = [chunk["content"] for chunk in chunks]
    vectors = embedder.encode(texts, show_progress_bar=False).tolist()

    points = []
    for chunk, vector in zip(chunks, vectors):
        points.append(
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={
                    "content": chunk["content"],
                    "chunk_index": chunk["chunk_index"],
                    "filename": chunk["metadata"]["filename"],
                    "page_number": chunk["metadata"]["page_number"],
                },
            )
        )

    client.upsert(collection_name=COLLECTION_NAME, points=points)
    return len(points)


def search_similar_chunks(query: str, top_k: int = 3) -> list[dict]:
    """Embed a query and retrieve the top-k most similar chunks from Qdrant."""
    ensure_collection_exists()
    query_vector = embedder.encode(query, show_progress_bar=False).tolist()

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
    ).points

    return [
        {
            "score": round(hit.score, 4),
            "content": hit.payload["content"],
            "metadata": {
                "filename": hit.payload["filename"],
                "page_number": hit.payload["page_number"],
                "chunk_index": hit.payload["chunk_index"],
            },
        }
        for hit in results
    ]