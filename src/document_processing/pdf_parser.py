import fitz  # PyMuPDF
from typing import List, Dict, Any
import os

class PDFParser:
    @staticmethod
    def extract_text_by_page(file_path: str, doc_id: str) -> List[Dict[str, Any]]:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        doc = fitz.open(file_path)
        pages_data = []

        for page_index in range(len(doc)):
            page = doc[page_index]
            text = page.get_text("text").strip()
            if text:
                pages_data.append({
                    "doc_id": doc_id,
                    "page_number": page_index + 1,
                    "text": text
                })
        doc.close()
        return pages_data