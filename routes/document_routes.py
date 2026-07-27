from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks, Depends
from sqlalchemy.orm import Session
import os
import uuid

from config.settings import settings
from src.database.base import get_db, SessionLocal
from src.database.models import DocumentMetadata
from src.document_processing.pdf_parser import PDFParser
from src.document_processing.chunker import DocumentChunker
from src.vector_store.manager import VectorStoreManager

router = APIRouter(prefix="/documents", tags=["Document Management"])
os.makedirs(settings.upload_dir, exist_ok=True)

# Initialize the Vector Store 
vector_store = VectorStoreManager(persist_dir=settings.vector_db_dir)
chunker = DocumentChunker()

def process_document_pipeline(doc_id: str, file_path: str, file_name: str):
    """Background task to extract, chunk, and embed the PDF."""
    db = SessionLocal()
    try:
        # 1. Extract text
        pages_data = PDFParser.extract_text_by_page(file_path, doc_id)
        
        # 2. Chunk text
        chunks = chunker.create_chunks(pages_data)
        
        # 3. Store in Vector DB
        vector_store.add_chunks(chunks, file_name, category="Uncategorized")
        
        # 4. Update Database Status
        doc = db.query(DocumentMetadata).filter(DocumentMetadata.doc_id == doc_id).first()
        if doc:
            doc.processing_status = "PROCESSED"
            doc.total_pages = len(pages_data)
            doc.total_chunks = len(chunks)
            db.commit()
    except Exception as e:
        doc = db.query(DocumentMetadata).filter(DocumentMetadata.doc_id == doc_id).first()
        if doc:
            doc.processing_status = "FAILED"
            db.commit()
        print(f"Error processing document: {e}")
    finally:
        db.close()

@router.post("/upload")
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    doc_id = str(uuid.uuid4())
    file_path = os.path.join(settings.upload_dir, f"{doc_id}_{file.filename}")

    # Save the physical file
    with open(file_path, "wb") as buffer:
        buffer.write(await file.read())

    # Create initial database record
    new_doc = DocumentMetadata(
        doc_id=doc_id,
        file_name=file.filename,
        file_path=file_path,
        processing_status="PENDING"
    )
    db.add(new_doc)
    db.commit()

    # Send heavy AI work to the background so the API doesn't freeze
    background_tasks.add_task(process_document_pipeline, doc_id, file_path, file.filename)

    return {"message": "Document uploaded. Processing started.", "doc_id": doc_id}

@router.get("/")
def list_documents(db: Session = Depends(get_db)):
    """See all uploaded documents and their status."""
    return db.query(DocumentMetadata).all()