import chromadb
from langchain_community.embeddings import HuggingFaceEmbeddings
from typing import List, Dict, Any
import os

class VectorStoreManager:
    def __init__(self, persist_dir: str = "./data/vector_db"):
        os.makedirs(persist_dir, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_dir)
        
        # This downloads a lightweight, fast embedding model automatically
        self.embedding_fn = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        self.collection = self.client.get_or_create_collection(
            name="research_documents",
            metadata={"hnsw:space": "cosine"}
        )

    def add_chunks(self, chunks: List[Dict[str, Any]], file_name: str, category: str = "Uncategorized"):
        ids = [c["chunk_id"] for c in chunks]
        texts = [c["text"] for c in chunks]
        metadatas = [
            {
                "doc_id": c["doc_id"],
                "file_name": file_name,
                "page_number": c["page_number"],
                "category": category
            }
            for c in chunks
        ]

        # Embed and store the documents
        self.collection.add(
            ids=ids,
            documents=texts,
            metadatas=metadatas
        )