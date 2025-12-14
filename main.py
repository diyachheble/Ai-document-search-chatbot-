# main.py
from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel
from typing import List, Optional
import os
import logging
from pathlib import Path
import tempfile
import shutil
from contextlib import asynccontextmanager
from fastapi.middleware.cors import CORSMiddleware

# LangChain imports
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_qdrant import QdrantVectorStore


# Qdrant client
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

# Environment variables
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Enhanced PDF Chatbot API with Unified Chat", version="2.0.0")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models
class ChatRequest(BaseModel):
    question: str
    use_pdf_only: Optional[bool] = False  # Force PDF-only mode
    similarity_threshold: Optional[float] = 0.7  # User-provided, but internally overridden/adapted

class ChatResponse(BaseModel):
    answer: str
    source_type: str  # "pdf", "gemini", or "hybrid"
    sources: List[dict] = []  # Enhanced source info
    similarity_scores: List[float] = []  # Relevance scores

class ProcessResponse(BaseModel):
    message: str
    processed_files: List[str]

class UploadResponse(BaseModel):
    message: str
    filename: str
    chunks_created: int

# Global variables
vector_store = None
embeddings = None
llm = None
qdrant_client = None

# Configuration
PDF_DIRECTORY = "backend"
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
COLLECTION_NAME = "pdf_documents"
INTERNAL_MIN_SIMILARITY = 0.38  # Fixed internal minimum, but adaptive on top

if not GOOGLE_API_KEY:
    raise ValueError("Please set GOOGLE_API_KEY in your .env file")

def initialize_components():
    """Initialize LangChain and Qdrant components"""
    global embeddings, llm, qdrant_client, vector_store
    
    try:
        # Initialize embeddings
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=GOOGLE_API_KEY
        )
        
        # Initialize LLM
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=GOOGLE_API_KEY,
            temperature=0.1
        )
        
        # Initialize Qdrant client
        qdrant_client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
        logger.info(f"Connected to Qdrant at {QDRANT_HOST}:{QDRANT_PORT}")
        
        # Check if collection exists, if not create it
        try:
            collection_info = qdrant_client.get_collection(COLLECTION_NAME)
            logger.info(f"Collection '{COLLECTION_NAME}' already exists with {collection_info.points_count} points")
        except Exception:
            # Create collection if it doesn't exist
            qdrant_client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(size=768, distance=Distance.COSINE)
            )
            logger.info(f"Created new collection '{COLLECTION_NAME}'")
        
        # Initialize vector store
        vector_store = QdrantVectorStore(
            client=qdrant_client,
            collection_name=COLLECTION_NAME,
            embedding=embeddings
        )
        
        logger.info("All components initialized successfully")
        
    except Exception as e:
        logger.error(f"Error initializing components: {e}")
        raise

def load_and_process_pdf(file_path: str, filename: str = None):
    """Load and process a single PDF file"""
    try:
        loader = PyPDFLoader(file_path)
        pdf_docs = loader.load()
        
        # Add metadata
        for doc in pdf_docs:
            doc.metadata['source'] = filename or Path(file_path).name
            doc.metadata['file_path'] = str(file_path)
        
        # Split documents
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )
        
        split_documents = text_splitter.split_documents(pdf_docs)
        logger.info(f"Split PDF into {len(split_documents)} chunks")
        
        return split_documents
        
    except Exception as e:
        logger.error(f"Error processing PDF {file_path}: {e}")
        raise

def load_and_process_pdfs(directory: str):
    """Load and process PDF files from directory"""
    documents = []
    pdf_files = []
    
    # Create directory if it doesn't exist
    Path(directory).mkdir(exist_ok=True)
    
    # Check if directory has PDF files
    pdf_paths = list(Path(directory).glob("*.pdf"))
    
    if not pdf_paths:
        logger.warning(f"No PDF files found in {directory}")
        return [], []
    
    for pdf_path in pdf_paths:
        try:
            pdf_documents = load_and_process_pdf(str(pdf_path))
            documents.extend(pdf_documents)
            pdf_files.append(pdf_path.name)
            logger.info(f"Loaded PDF: {pdf_path.name}")
            
        except Exception as e:
            logger.error(f"Error loading {pdf_path.name}: {e}")
    
    return documents, pdf_files

def search_similar_documents(query: str, k: int = 5):
    """Search for similar documents with scores"""
    try:
        if not vector_store:
            return [], []
        
        # Use similarity search with scores
        results = vector_store.similarity_search_with_score(query, k=k)
        
        documents = []
        scores = []
        
        for doc, score in results:
            documents.append(doc)
            # Convert distance to similarity (1 - distance for cosine)
            similarity = 1 - score if score < 1 else 0
            scores.append(similarity)
        
        return documents, scores
        
    except Exception as e:
        logger.error(f"Error searching documents: {e}")
        return [], []

def get_gemini_response(question: str):
    """Get response from Gemini directly"""
    try:
        response = llm.invoke(question)
        return response.content
    except Exception as e:
        logger.error(f"Error getting Gemini response: {e}")
        return "Sorry, I couldn't process your question with Gemini."

def analyze_query_intent(question: str) -> dict:
    """Analyze the intent of the query for adaptive thresholding"""
    words = set(question.lower().split())
    word_count = len(words)
    
    # Keywords indicating document-specific queries
    document_keywords = {'pdf', 'document', 'report', 'file', 'page', 'section', 'chapter', 'appendix'}
    is_document_query = bool(words.intersection(document_keywords))
    
    # Short queries might be more specific/entity-focused
    is_entity_query = word_count <= 4
    
    is_general = not is_document_query and not is_entity_query
    
    return {
        "is_document_query": is_document_query,
        "is_entity_query": is_entity_query,
        "is_general": is_general,
        "word_count": word_count
    }

def calculate_adaptive_threshold(query_intent: dict, scores: list[float], user_threshold: float = None) -> float:
    """Calculate an adaptive similarity threshold based on query intent and available scores"""
    # FIXED: Don't use user_threshold as base, use INTERNAL_MIN_SIMILARITY
    base_threshold = INTERNAL_MIN_SIMILARITY  # Always start from 0.38
    
    if query_intent["is_document_query"]:
        adjustment = 0.05  # REDUCED from 0.15
    elif query_intent["is_entity_query"]:
        adjustment = 0.02  # REDUCED from 0.05
    else:
        adjustment = 0.0   # CHANGED from -0.1
    
    adaptive = base_threshold + adjustment
    
    # If user wants stricter, honor it (but cap at 0.6)
    if user_threshold and user_threshold > adaptive:
        adaptive = min(user_threshold, 0.6)
    
    # Adjust based on available scores
    if scores:
        max_score = max(scores)
        if max_score < 0.5 and max_score > INTERNAL_MIN_SIMILARITY:
            adaptive = min(adaptive, max_score * 0.95)
    
    # Clamp between 0.38 and 0.6 (not 0.85!)
    adaptive = max(INTERNAL_MIN_SIMILARITY, min(0.6, adaptive))
    
    return adaptive




def build_gemini_prompt(question: str, context: str, has_relevant_docs: bool) -> str:
    """Build a robust prompt for Gemini that handles both PDF context and general knowledge"""
    if has_relevant_docs:
        return f"""You are a knowledgeable assistant. Use the provided context from PDF documents to answer the question accurately and concisely. If the context is insufficient to fully answer the question, supplement with general knowledge and indicate "(General knowledge)" at the end of the relevant section.

Context: {context}

Question: {question}

Answer:"""
    else:
        return f"""You are a knowledgeable assistant. The provided documents do not contain relevant information to answer the question. Provide a detailed and accurate answer using your general knowledge. End the answer with "(General knowledge)".

Question: {question}

Answer:"""

def build_sources(docs: list, scores: list) -> list[dict]:
    """Build source info list with metadata and scores"""
    sources = []
    for i, doc in enumerate(docs):
        source_info = {
            "filename": doc.metadata.get("source", "Unknown"),
            "page": doc.metadata.get("page", "Unknown"),
            "file_path": doc.metadata.get("file_path", ""),
            "content_preview": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
            "similarity_score": scores[i] if i < len(scores) else 0.0
        }
        sources.append(source_info)
    return sources

@app.on_event("startup")
async def startup_event():
    """Initialize the application on startup"""
    try:
        initialize_components()
        
        # Try to process PDFs from directory if no docs exist
        try:
            collection_info = qdrant_client.get_collection(COLLECTION_NAME)
            if collection_info.points_count == 0:
                documents, pdf_files = load_and_process_pdfs(PDF_DIRECTORY)
                if documents:
                    vector_store.add_documents(documents)
                    logger.info(f"Processed and added {len(pdf_files)} PDF files to Qdrant on startup")
                else:
                    logger.info("No PDFs found on startup. Use /upload-pdf or /process-pdfs endpoint to add documents.")
        except Exception as e:
            logger.warning(f"Could not check/process PDFs on startup: {e}")
            
    except Exception as e:
        logger.error(f"Startup error: {e}")
        # Don't raise here - let the app start

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Enhanced PDF Chatbot API with Unified Chat is running",
        "qdrant": {
            "host": QDRANT_HOST,
            "port": QDRANT_PORT,
            "collection": COLLECTION_NAME
        },
        "endpoints": {
            "chat": "POST /chat - Unified chat (PDF + Gemini)",
            "upload_pdf": "POST /upload-pdf - Upload and process PDF",
            "process": "POST /process-pdfs", 
            "health": "GET /health",
            "collection_info": "GET /collection-info",
            "list_pdfs": "GET /list-pdfs",
            "clear_collection": "POST /clear-collection",
            "debug_similarity": "POST /debug-similarity",
            "docs": "GET /docs"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    qdrant_status = "disconnected"
    collection_points = 0
    
    try:
        qdrant_client.get_collections()
        qdrant_status = "connected"
        collection_info = qdrant_client.get_collection(COLLECTION_NAME)
        collection_points = collection_info.points_count
    except Exception as e:
        logger.error(f"Qdrant health check failed: {e}")
    
    return {
        "status": "healthy",
        "components": {
            "embeddings": embeddings is not None,
            "llm": llm is not None,
            "qdrant": qdrant_status,
            "vector_store": vector_store is not None
        },
        "qdrant": {
            "host": QDRANT_HOST,
            "port": QDRANT_PORT,
            "collection": COLLECTION_NAME,
            "documents": collection_points
        },
        "pdf_directory": PDF_DIRECTORY,
        "internal_min_similarity": INTERNAL_MIN_SIMILARITY
    }

@app.get("/collection-info")
async def collection_info():
    """Get Qdrant collection information"""
    try:
        collection_info = qdrant_client.get_collection(COLLECTION_NAME)
        return {
            "collection_name": COLLECTION_NAME,
            "points_count": collection_info.points_count,
            "status": collection_info.status,
            "vectors_count": collection_info.vectors_count,
            "config": {
                "distance": collection_info.config.params.vectors.distance.name,
                "size": collection_info.config.params.vectors.size
            }
        }
    except Exception as e:
        logger.error(f"Error getting collection info: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat", response_model=ChatResponse)
async def unified_chat(request: ChatRequest):
    """
    Unified chat endpoint with adaptive similarity handling and Gemini as final answer generator.
    - PDF-only: Strict context use, no fallback.
    - Hybrid: Adaptive threshold, context if relevant, else detailed Gemini fallback.
    - Always Gemini/LLM for final answer with proper prompt.
    """
    try:
        # Check if PDFs exist
        try:
            collection_info = qdrant_client.get_collection(COLLECTION_NAME)
            has_pdfs = collection_info.points_count > 0
        except Exception:
            has_pdfs = False
        
        if request.use_pdf_only:
            if not has_pdfs:
                raise HTTPException(
                    status_code=400,
                    detail="PDF-only mode requested but no PDFs are available. Please upload PDFs first."
                )
            
            # PDF-only: Retrieve and filter with adaptive threshold
            docs, scores = search_similar_documents(request.question, k=5)
            query_intent = analyze_query_intent(request.question)
            adaptive_threshold = calculate_adaptive_threshold(query_intent, scores, request.similarity_threshold)
            
            relevant_docs = [doc for doc, score in zip(docs, scores) if score >= adaptive_threshold]
            relevant_scores = [score for score in scores if score >= adaptive_threshold]
            
            if not relevant_docs:
                answer = "No relevant information found in the documents."
                sources = []
                similarity_scores = []
            else:
                context = "\n\n".join(doc.page_content for doc in relevant_docs)
                prompt = f"""You are a helpful assistant. Only use the information from the following PDF context to answer the question. 
Do not use external knowledge or make assumptions. If the information is insufficient, respond with "I don't have sufficient information from the documents."

Context: {context}

Question: {request.question}

Answer:"""
                response = llm.invoke(prompt)
                answer = response.content
                sources = build_sources(relevant_docs, relevant_scores)
                similarity_scores = relevant_scores
            
            source_type = "pdf"
            
        else:
            # Hybrid mode: Check PDFs, use adaptive threshold, fall back to Gemini
            if not has_pdfs:
                prompt = build_gemini_prompt(request.question, "", False)
                answer = llm.invoke(prompt).content
                source_type = "gemini"
                sources = []
                similarity_scores = []
            else:
                docs, scores = search_similar_documents(request.question, k=5)
                query_intent = analyze_query_intent(request.question)
                adaptive_threshold = calculate_adaptive_threshold(query_intent, scores, request.similarity_threshold)
                
                relevant_docs = [doc for doc, score in zip(docs, scores) if score >= adaptive_threshold]
                relevant_scores = [score for score in scores if score >= adaptive_threshold]
                
                context = "\n\n".join(doc.page_content for doc in relevant_docs) if relevant_docs else ""
                prompt = build_gemini_prompt(request.question, context, bool(relevant_docs))
                answer = llm.invoke(prompt).content
                source_type = "hybrid" if relevant_docs else "gemini"
                sources = build_sources(relevant_docs, relevant_scores) if relevant_docs else []
                similarity_scores = relevant_scores if relevant_docs else []
        
        return ChatResponse(
            answer=answer,
            source_type=source_type,
            sources=sources,
            similarity_scores=similarity_scores
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing question: {str(e)}")

@app.post("/upload-pdf", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)):
    """
    Upload and process a single PDF file
    """
    # Validate file type
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")
    
    try:
        # Create temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as temp_file:
            # Copy uploaded file to temp file
            shutil.copyfileobj(file.file, temp_file)
            temp_path = temp_file.name
        
        try:
            # Process the PDF
            documents = load_and_process_pdf(temp_path, file.filename)
            
            if not documents:
                raise HTTPException(status_code=400, detail="Could not extract text from PDF")
            
            # Add documents to vector store
            vector_store.add_documents(documents)
            
            # Also save to backend directory for persistence
            backend_path = Path(PDF_DIRECTORY)
            backend_path.mkdir(exist_ok=True)
            final_path = backend_path / file.filename
            
            # Copy to backend directory
            shutil.copy2(temp_path, final_path)
            
            logger.info(f"Successfully processed and saved PDF: {file.filename}")
            
            return UploadResponse(
                message=f"Successfully processed PDF '{file.filename}'",
                filename=file.filename,
                chunks_created=len(documents)
            )
            
        finally:
            # Clean up temp file
            Path(temp_path).unlink()
            
    except Exception as e:
        logger.error(f"PDF upload error: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing PDF: {str(e)}")

@app.post("/process-pdfs", response_model=ProcessResponse)
async def process_pdfs():
    """Process PDFs in the backend directory and add to Qdrant"""
    try:
        # Load and process PDFs
        documents, pdf_files = load_and_process_pdfs(PDF_DIRECTORY)
        
        if not documents:
            return ProcessResponse(
                message="No PDF files found in 'backend' directory. Please add PDF files and try again.",
                processed_files=[]
            )
        
        # Add documents to Qdrant vector store
        vector_store.add_documents(documents)
        
        return ProcessResponse(
            message=f"Successfully processed {len(pdf_files)} PDF files with {len(documents)} text chunks and added to Qdrant",
            processed_files=pdf_files
        )
        
    except Exception as e:
        logger.error(f"PDF processing error: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing PDFs: {str(e)}")

@app.post("/debug-similarity")
async def debug_similarity(request: ChatRequest):
    """Debug endpoint to understand similarity scoring and decision making"""
    try:
        try:
            collection_info = qdrant_client.get_collection(COLLECTION_NAME)
            has_pdfs = collection_info.points_count > 0
        except Exception:
            has_pdfs = False
        
        if not has_pdfs:
            return {"error": "No PDFs loaded"}
        
        # Analyze query intent
        query_intent = analyze_query_intent(request.question)
        
        # Search similar documents
        docs, scores = search_similar_documents(request.question, k=5)
        
        # Calculate adaptive threshold
        adaptive_threshold = calculate_adaptive_threshold(query_intent, scores, request.similarity_threshold)
        
        # Simulate PDF answer for quality (use direct LLM call with context for preview)
        if docs:
            context = "\n\n".join(doc.page_content for doc in docs[:3])  # Top 3 for preview
            prompt = f"Based on this context, briefly answer: {request.question}\n\nContext: {context}\n\nAnswer:"
            pdf_answer_preview = llm.invoke(prompt).content
        else:
            pdf_answer_preview = ""
        
        # Decision making simulation
        relevant_scores = [s for s in scores if s >= adaptive_threshold]
        use_pdf = len(relevant_scores) > 0 and len(pdf_answer_preview.split()) > 5
        
        # Detailed analysis
        debug_info = {
            "query": request.question,
            "query_intent": query_intent,
            "similarity_scores": scores,
            "user_threshold": request.similarity_threshold,
            "adaptive_threshold": adaptive_threshold,
            "max_similarity": max(scores) if scores else 0,
            "num_relevant": len(relevant_scores),
            "decision_use_pdf": use_pdf,
            "pdf_answer_preview": pdf_answer_preview[:200] + "..." if len(pdf_answer_preview) > 200 else pdf_answer_preview,
            "sources_found": len(docs),
            "recommendation": {
                "internal_min_used": adaptive_threshold <= INTERNAL_MIN_SIMILARITY,
                "reasoning": f"Query type: {'Document-focused' if query_intent['is_document_query'] else 'Entity-focused' if query_intent['is_entity_query'] else 'General knowledge'}. Adjusted threshold for relevance."
            }
        }
        
        return debug_info
        
    except Exception as e:
        logger.error(f"Debug similarity error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

def clear_collection():
    """Clear all documents from Qdrant collection"""
    try:
        # Delete and recreate collection
        qdrant_client.delete_collection(COLLECTION_NAME)
        qdrant_client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=768, distance=Distance.COSINE)
        )
        
        logger.info(f"Cleared collection '{COLLECTION_NAME}'")
        return {"message": f"Collection '{COLLECTION_NAME}' cleared successfully"}
        
    except Exception as e:
        logger.error(f"Error clearing collection: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/clear-collection")
async def clear_collection_endpoint():
    """Endpoint to clear the collection"""
    return clear_collection()

@app.get("/list-pdfs")
async def list_pdfs():
    """List PDF files in backend directory"""
    try:
        pdf_files = []
        backend_path = Path(PDF_DIRECTORY)
        
        if backend_path.exists():
            pdf_files = [f.name for f in backend_path.glob("*.pdf")]
        
        return {
            "directory": PDF_DIRECTORY,
            "pdf_files": pdf_files,
            "count": len(pdf_files)
        }
        
    except Exception as e:
        logger.error(f"Error listing PDFs: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=True)