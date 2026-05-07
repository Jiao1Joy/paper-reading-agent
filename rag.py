import re
import chromadb
from openai import OpenAI
from config import (
    CHROMA_PERSIST_DIR, CHUNK_SIZE, CHUNK_OVERLAP,
    EMBEDDING_MODEL, EMBEDDING_BASE_URL, EMBEDDING_API_KEY,
)

BATCH_SIZE = 32  # Ollama can handle small batches efficiently


class RAGEngine:
    """Vector indexing and semantic retrieval for paper content."""

    def __init__(self):
        print(f"[RAG] Embedding via Ollama: {EMBEDDING_MODEL} @ {EMBEDDING_BASE_URL}")
        self.embed_client = OpenAI(
            api_key=EMBEDDING_API_KEY,
            base_url=EMBEDDING_BASE_URL,
        )
        self.embedding_model = EMBEDDING_MODEL
        self.client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
        print("[RAG] Ready.")

    def _embed(self, texts):
        """Call Ollama embedding API (OpenAI-compatible) in batches."""
        all_embeddings = []
        for i in range(0, len(texts), BATCH_SIZE):
            batch = texts[i:i + BATCH_SIZE]
            resp = self.embed_client.embeddings.create(
                model=self.embedding_model,
                input=batch,
            )
            all_embeddings.extend([d.embedding for d in resp.data])
        return all_embeddings

    def _collection_name(self, paper_id):
        return f"paper_{paper_id}"

    def _get_collection(self, paper_id):
        name = self._collection_name(paper_id)
        return self.client.get_or_create_collection(name=name)

    # ── Indexing ──────────────────────────────────

    def index_paper(self, paper_id, full_text):
        """Chunk the paper and store embeddings in ChromaDB."""
        if not full_text:
            return 0

        chunks = self._chunk_text(full_text)
        if not chunks:
            return 0

        collection = self._get_collection(paper_id)

        # Clear previous chunks if re-indexing
        try:
            existing = collection.get()
            if existing.get("ids"):
                collection.delete(ids=existing["ids"])
        except Exception:
            pass

        embeddings = self._embed(chunks)
        metadatas = [{"chunk_idx": i, "preview": chunks[i][:150]} for i in range(len(chunks))]

        collection.add(
            ids=[f"c{i}" for i in range(len(chunks))],
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadatas,
        )
        return len(chunks)

    # ── Retrieval ─────────────────────────────────

    def search(self, paper_id, query, top_k=5):
        """Return the top_k most relevant chunks for the query."""
        collection = self._get_collection(paper_id)
        query_embedding = self._embed([query])

        results = collection.query(
            query_embeddings=query_embedding,
            n_results=min(top_k, 20),
        )

        chunks = []
        if results.get("documents") and results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                meta = results["metadatas"][0][i] if results.get("metadatas") else {}
                chunks.append({
                    "text": doc,
                    "chunk_idx": meta.get("chunk_idx", i),
                    "preview": meta.get("preview", doc[:100]),
                })
        return chunks

    # ── Chunking ──────────────────────────────────

    def _chunk_text(self, text):
        """Split text into overlapping chunks at natural boundaries."""
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r'[ \t]{3,}', '  ', text)

        chunks = []
        start = 0
        while start < len(text):
            end = min(start + CHUNK_SIZE, len(text))
            if end < len(text):
                # Prefer splitting at sentence endings, then paragraphs
                for sep in ['. ', '.\n', '!\n', '?\n', '\n\n', '\n', ' ']:
                    last = text.rfind(sep, start + CHUNK_SIZE // 2, end)
                    if last != -1:
                        end = last + len(sep)
                        break
            chunk = text[start:end].strip()
            if chunk and len(chunk) > 50:
                chunks.append(chunk)
            start = end - CHUNK_OVERLAP

        return chunks

    # ── Housekeeping ──────────────────────────────

    def delete_paper(self, paper_id):
        try:
            self.client.delete_collection(name=self._collection_name(paper_id))
        except Exception:
            pass


# Singleton
rag = RAGEngine()
