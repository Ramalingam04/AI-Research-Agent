from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
import os

class RAGQuestionAnswering:
    def __init__(self, vector_db_dir: str, openai_api_key: str):
        # 1. Connect to the local vector database
        self.embedding_fn = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        self.vector_store = Chroma(
            persist_directory=vector_db_dir,
            embedding_function=self.embedding_fn
        )
        
        # 2. Connect to the LLM
        self.llm = ChatOpenAI(
            model_name="gpt-3.5-turbo", 
            temperature=0.0, 
            openai_api_key=openai_api_key
        )

    def answer_question(self, query: str, session_history: str = "") -> dict:
        # 3. Retrieve the top 4 most relevant chunks from your PDFs
        retriever = self.vector_store.as_retriever(search_kwargs={"k": 4})
        docs = retriever.invoke(query)

        if not docs:
            return {
                "answer": "I cannot determine the answer from the provided documents.",
                "citations": []
            }

        # 4. Format the retrieved context and track citations
        context_str = ""
        citations = []
        for d in docs:
            doc_name = d.metadata.get("file_name", "Unknown")
            page_no = d.metadata.get("page_number", "N/A")
            context_str += f"\n--- Source: {doc_name} (Page {page_no}) ---\n{d.page_content}\n"
            citations.append({"document": doc_name, "page": page_no})

        # 5. Build the strict AI Prompt
        prompt_template = """
        You are an AI Research Assistant. Answer the user's question using ONLY the provided document context below.
        If the context does not contain sufficient information to answer, state clearly: "I cannot determine the answer from the provided documents."

        Conversation History (if any):
        {history}

        Context:
        {context}

        Question: {question}

        Provide a clear, direct answer.
        """

        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["history", "context", "question"]
        )

        formatted_prompt = prompt.format(
            history=session_history,
            context=context_str,
            question=query
        )

        # 6. Generate the answer
        response = self.llm.invoke(formatted_prompt)

        return {
            "answer": response.content,
            "citations": citations
        }