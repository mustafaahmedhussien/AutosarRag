"""
Stage 1 - naive ingest.
Reads one AUTOSAR PDF, cuts it into fixed-size chunks, embeds them,
and stores them in a local Qdrant database (no server needed).

Usage:
    python ingest.py AUTOSAR_CP_SWS_CANInterface.pdf
"""
# --- Imports ---------------------------------------------------------------
import sys    # to read the PDF path from the command line (sys.argv) and to exit with a message
import uuid   # to give every stored chunk a unique random ID

import fitz  # PyMuPDF: opens the PDF and extracts its text
from qdrant_client import QdrantClient   # the vector database client (runs locally from a folder)
from qdrant_client.models import Distance, PointStruct, VectorParams   # building blocks for a collection and its points
from sentence_transformers import SentenceTransformer   # turns text into embedding vectors

# --- Settings --------------------------------------------------------------
DB_PATH = "./qdrant_data"   # folder where Qdrant keeps its data on disk
COLLECTION = "autosar"      # name of the "table" inside Qdrant that holds our chunks
EMBED_MODEL = "BAAI/bge-small-en-v1.5"   # small + fast; try bge-m3 later
CHUNK_SIZE = 1500      # characters
CHUNK_OVERLAP = 200    # characters shared between neighbouring chunks


def read_pdf(path):
    """Return a list of (page_number, text) tuples."""
    doc = fitz.open(path)   # open the PDF file
    # Walk over every page; enumerate counts from 0, so add 1 to get human page numbers.
    pages = [(i + 1, page.get_text()) for i, page in enumerate(doc)]
    doc.close()   # release the file
    return pages


def chunk_pages(pages, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Naive fixed-size chunking. Deliberately ignores document structure:
    seeing where this breaks is the point of stage 1."""
    chunks = []
    for page_no, text in pages:
        text = " ".join(text.split())  # collapse whitespace
        start = 0
        # Slide a window of `size` characters over the page text.
        while start < len(text):
            piece = text[start:start + size]   # cut one window out of the text
            if piece.strip():                  # skip windows that are only spaces
                chunks.append({"page": page_no, "text": piece})
            # Move forward by less than a full window, so neighbouring chunks overlap
            # and a sentence cut at a border still appears whole in one of them.
            start += size - overlap
    return chunks


def main():
    # Step 1: check the command line has exactly one argument (the PDF path).
    if len(sys.argv) != 2:
        sys.exit("Usage: python ingest.py <spec.pdf>")
    pdf_path = sys.argv[1]

    # Step 2: read the PDF and cut it into chunks.
    print(f"Reading {pdf_path} ...")
    pages = read_pdf(pdf_path)
    chunks = chunk_pages(pages)
    print(f"{len(pages)} pages -> {len(chunks)} chunks")

    # Step 3: turn every chunk's text into a vector (a list of numbers that captures its meaning).
    print(f"Loading embedding model {EMBED_MODEL} ...")
    model = SentenceTransformer(EMBED_MODEL)   # downloads the model the first time
    vectors = model.encode(
        [c["text"] for c in chunks],
        normalize_embeddings=True,   # unit-length vectors, so cosine similarity works well
        show_progress_bar=True,
        batch_size=32,               # embed 32 chunks at a time
    )

    # Step 4: open the local database and start from a fresh, empty collection.
    client = QdrantClient(path=DB_PATH)
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)   # throw away the results of an earlier run
    client.create_collection(
        COLLECTION,
        # vectors.shape[1] is the vector length the model produces (384 for bge-small).
        vectors_config=VectorParams(size=vectors.shape[1], distance=Distance.COSINE),
    )

    # Step 5: package each chunk as a Qdrant "point": an ID, its vector, and a payload
    # (extra data stored next to the vector and returned with search results).
    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=vec.tolist(),
            payload={"text": c["text"], "page": c["page"], "source": pdf_path},
        )
        for c, vec in zip(chunks, vectors)   # pair each chunk with its own vector
    ]
    # Step 6: write all points into the collection.
    client.upsert(COLLECTION, points=points)
    print(f"Stored {len(points)} chunks in {DB_PATH}/{COLLECTION}")


# Run main() only when this file is executed directly (not when it is imported).
if __name__ == "__main__":
    main()
