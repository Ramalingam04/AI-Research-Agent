from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List, Dict, Any

class DocumentChunker:
    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 120):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", "; ", " ", ""]
        )

    def create_chunks(self, pages_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        chunks = []
        chunk_counter = 0

        for page in pages_data:
            split_texts = self.splitter.split_text(page["text"])
            for text_segment in split_texts:
                chunk_counter += 1
                chunks.append({
                    "chunk_id": f"{page['doc_id']}_c{chunk_counter}",
                    "doc_id": page["doc_id"],
                    "page_number": page["page_number"],
                    "text": text_segment
                })
        return chunks