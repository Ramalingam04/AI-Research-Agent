from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from config.settings import settings
from src.rag.qa_chain import RAGQuestionAnswering
from src.ml.predictor import DocumentClassifier

router = APIRouter(prefix="/ai", tags=["AI Interactions"])

# Initialize our AI tools
try:
    rag_engine = RAGQuestionAnswering(
        vector_db_dir=settings.vector_db_dir,
        openai_api_key=settings.openai_api_key
    )
except Exception as e:
    print(f"Warning: Could not initialize RAG engine. Check API key. Error: {e}")
    rag_engine = None

classifier = DocumentClassifier(
    model_path="./models/tf_classifier.keras",
    cat_path="./models/categories.pickle"
)

# Define the shape of the data we expect from the user
class QuestionRequest(BaseModel):
    question: str

class ClassifyRequest(BaseModel):
    text_sample: str

@router.post("/ask")
def ask_question(request: QuestionRequest):
    """Ask a question about the uploaded documents."""
    if not rag_engine:
        raise HTTPException(status_code=500, detail="AI engine not configured properly.")
    
    response = rag_engine.answer_question(query=request.question)
    return response

@router.post("/classify")
def classify_text(request: ClassifyRequest):
    """Test the TensorFlow model by passing in a sample sentence."""
    category = classifier.predict(request.text_sample)
    return {"predicted_category": category}