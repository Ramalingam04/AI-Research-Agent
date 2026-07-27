# AI Research Assistant

A full-stack backend API that allows users to upload technical PDF documents, automatically classify their content using a custom Machine Learning model, and ask questions about the documents using a Retrieval-Augmented Generation (RAG) engine.

## Features
* **Document Processing:** Upload PDFs, extract text, and split into manageable chunks.
* **Vector Database:** Locally embed and store document chunks using ChromaDB and HuggingFace sentence transformers.
* **Text Classification:** Custom-trained TensorFlow Deep Learning model to categorize technical text (e.g., Cloud Computing, Machine Learning, Cyber Security).
* **RAG Question Answering:** Uses OpenAI's LLM to generate precise answers based *only* on the uploaded document context, complete with page number citations.
* **REST API:** Fully interactive Swagger UI built with FastAPI.

## Tech Stack
* **Framework:** FastAPI, Uvicorn
* **Machine Learning:** TensorFlow, Keras, NumPy
* **AI & NLP:** LangChain, OpenAI API, HuggingFace (`all-MiniLM-L6-v2`)
* **Database:** ChromaDB (Vector), SQLite (Metadata)

## Setup and Installation

1. **Clone the repository:**
   ```bash
   git clone (https://github.com/Ramalingam04/AI-Research-Agent.git)
   cd AI-Research-Agent