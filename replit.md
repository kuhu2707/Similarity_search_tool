# PDF ChatBot - RAG System

## Overview

This is a PDF question-answering system built using Retrieval-Augmented Generation (RAG). The application allows users to upload PDF documents and ask questions about their content. The system extracts text from PDFs, processes it into searchable chunks, and uses TF-IDF vectorization combined with Groq's LLM API to provide accurate answers based on the document content.

The application consists of:
- A Streamlit frontend for user interaction
- A Flask backend API for PDF processing and question answering
- A RAG system using TF-IDF for document retrieval and Groq for answer generation

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
**Technology**: Streamlit web framework

**Design Pattern**: Session-based state management
- Maintains conversation history in `st.session_state.messages`
- Tracks PDF upload and processing status across user interactions
- Uses a wide layout configuration for better document viewing

**Problem Addressed**: Need for a simple, interactive interface where users can upload PDFs and chat with their content

**Solution**: Streamlit provides rapid UI development with built-in state management, making it ideal for ML/AI demos and prototypes

### Backend Architecture
**Technology**: Flask with Flask-CORS

**Design Pattern**: RESTful API with stateful RAG system
- `/health` - Health check endpoint
- `/upload_pdf` - Handles PDF upload and processing
- `/query` - Processes user questions and returns answers

**Solution Rationale**: Flask offers lightweight HTTP serving with easy integration to Python-based ML systems. CORS enabled to allow frontend-backend communication across different ports.

**File Handling**: Uses Python's `tempfile` module to safely handle uploaded PDFs without persistent storage, reducing security risks and storage overhead.

### RAG (Retrieval-Augmented Generation) System

**Core Components**:

1. **Document Processing Pipeline**:
   - PDF text extraction using PyPDF2
   - Text cleaning and normalization (remove extra whitespace, special characters, page numbers)
   - Chunking with overlap (1000 char chunks, 200 char overlap) to preserve context across boundaries

2. **Retrieval Mechanism**:
   - **Technology**: TF-IDF (Term Frequency-Inverse Document Frequency) vectorization via scikit-learn
   - **Why TF-IDF**: Lightweight, no GPU required, fast for small-to-medium documents, good baseline performance
   - **Alternative Considered**: Dense embeddings (e.g., sentence-transformers) - would provide better semantic understanding but requires more compute resources
   - Cosine similarity for finding most relevant document chunks

3. **Generation Component**:
   - **LLM Provider**: Groq API
   - **Why Groq**: Fast inference speeds, API-based (no local model hosting), cost-effective for demos
   - System generates answers by providing retrieved context to the LLM

**Pros of Current Approach**:
- Lightweight and fast
- No GPU requirements
- Simple to understand and debug
- Works well for factual question-answering

**Cons**:
- TF-IDF lacks semantic understanding (keyword-based only)
- Limited to PDF documents
- No persistent storage of processed documents

### Text Processing Utilities

**Chunking Strategy**: Sentence-aware chunking
- Splits on sentence boundaries (periods, exclamation marks, question marks)
- Creates overlapping chunks to maintain context across boundaries
- Prevents mid-sentence cuts that could lose meaning

**Text Cleaning**: Regex-based preprocessing
- Normalizes whitespace and line breaks
- Removes page numbers and common header/footer patterns
- Strips special characters while preserving punctuation
- Ensures consistent text format for vectorization

## External Dependencies

### Third-Party APIs
- **Groq API**: LLM inference for answer generation
  - Requires `GROQ_API_KEY` environment variable
  - Used for natural language generation based on retrieved context

### Python Libraries

**Core ML/NLP**:
- `scikit-learn`: TF-IDF vectorization and cosine similarity
- `numpy`: Numerical operations for vector handling
- `groq`: Groq API client

**Document Processing**:
- `PyPDF2`: PDF text extraction

**Web Frameworks**:
- `streamlit`: Frontend web application
- `flask`: Backend REST API
- `flask-cors`: Cross-origin resource sharing

**HTTP & Utilities**:
- `requests`: HTTP client for frontend-backend communication
- Built-in `tempfile`, `logging`, `re` modules for file handling and utilities

### Environment Configuration
- `GROQ_API_KEY`: Required environment variable for LLM access
- Backend runs on `http://localhost:8000`
- No database currently used (in-memory document storage)

### Potential Future Integrations
- Vector database (Pinecone, Weaviate, ChromaDB) for persistent document storage
- Advanced embedding models (OpenAI, Cohere) for better semantic search
- Support for additional document formats (DOCX, TXT, HTML)