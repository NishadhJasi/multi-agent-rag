from io import BytesIO
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def extract_and_chunk_pdf(
        file_bytes: bytes,
        filename: str,
        chunk_size: int =500,
        chunk_overlap: int = 75
) -> list[str]:
    """Extract text page-by-page from a PDF and split into overlapping chunks with metadata."""
    reader = PdfReader(BytesIO(file_bytes))
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
  ) 
    chunks = []
    chunk_index = 0

    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if not text.strip():
            continue

        page_chunks = splitter.split_text(text)
        for content in page_chunks:
            chunks.append(
                {
                    "chunk_index": chunk_index,
                    "content": content,
                    "metadata": {
                        "filename": filename,
                        "page_number": page_num,
                    },
                }
            )
            chunk_index += 1

    return chunks


def extract_and_chunk_markdown(
    file_bytes: bytes,
    filename: str,
    chunk_size: int = 500,
    chunk_overlap: int = 75,
) -> list[dict]:
    """Decode Markdown/text file and split into overlapping chunks with metadata."""
    text = file_bytes.decode("utf-8", errors="ignore")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    for chunk_index, content in enumerate(splitter.split_text(text)):
        chunks.append(
            {
                "chunk_index": chunk_index,
                "content": content,
                "metadata": {
                    "filename": filename,
                    "page_number": 1,
                },
            }
        )

    return chunks