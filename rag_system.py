import os
import logging
from typing import List, Dict, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from groq import Groq
import PyPDF2
from utils import chunk_text, clean_text

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGSystem:
    def __init__(self):
        """Initialize the RAG system with embeddings model and Groq client"""
        self.embedding_model = None
        self.vector_store = None
        self.document_chunks = []
        self.groq_client = None
        self.is_initialized = False
        
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize the embedding model and Groq client"""
        try:
            # Initialize sentence transformer for embeddings
            logger.info("Loading sentence transformer model...")
            self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
            
            # Initialize Groq client
            groq_api_key = os.getenv("GROQ_API_KEY", "")
            if not groq_api_key:
                logger.warning("GROQ_API_KEY not found in environment variables")
                # Try common alternative names
                groq_api_key = os.getenv("GROQ_KEY", "")
                if not groq_api_key:
                    logger.error("No Groq API key found. Please set GROQ_API_KEY environment variable.")
                    return False
            
            self.groq_client = Groq(api_key=groq_api_key)
            logger.info("RAG system initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error initializing RAG system: {str(e)}")
            return False
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text content from PDF file"""
        try:
            text = ""
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                for page_num, page in enumerate(pdf_reader.pages):
                    try:
                        page_text = page.extract_text()
                        if page_text.strip():
                            text += f"\n--- Page {page_num + 1} ---\n"
                            text += page_text + "\n"
                    except Exception as e:
                        logger.warning(f"Error extracting text from page {page_num + 1}: {str(e)}")
                        continue
            
            if not text.strip():
                raise Exception("No text could be extracted from the PDF")
            
            logger.info(f"Successfully extracted {len(text)} characters from PDF")
            return clean_text(text)
            
        except Exception as e:
            logger.error(f"Error extracting text from PDF: {str(e)}")
            raise
    
    def create_embeddings(self, chunks: List[str]) -> np.ndarray:
        """Create embeddings for text chunks"""
        try:
            logger.info(f"Creating embeddings for {len(chunks)} chunks...")
            embeddings = self.embedding_model.encode(chunks, show_progress_bar=True)
            logger.info(f"Created embeddings with shape: {embeddings.shape}")
            return embeddings
            
        except Exception as e:
            logger.error(f"Error creating embeddings: {str(e)}")
            raise
    
    def build_vector_store(self, embeddings: np.ndarray):
        """Build FAISS vector store from embeddings"""
        try:
            # Initialize FAISS index
            dimension = embeddings.shape[1]
            self.vector_store = faiss.IndexFlatL2(dimension)
            
            # Add embeddings to the index
            self.vector_store.add(embeddings.astype('float32'))
            
            logger.info(f"Built vector store with {self.vector_store.ntotal} vectors")
            
        except Exception as e:
            logger.error(f"Error building vector store: {str(e)}")
            raise
    
    def similarity_search(self, query: str, k: int = 5) -> List[Dict]:
        """Perform similarity search to find relevant chunks"""
        try:
            # Create embedding for query
            query_embedding = self.embedding_model.encode([query])
            
            # Search for similar vectors
            distances, indices = self.vector_store.search(
                query_embedding.astype('float32'), k
            )
            
            # Prepare results
            results = []
            for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
                if idx < len(self.document_chunks):
                    results.append({
                        'text': self.document_chunks[idx],
                        'distance': float(distance),
                        'index': int(idx),
                        'similarity': max(0, 1 - (distance / 2))  # Convert distance to similarity
                    })
            
            logger.info(f"Found {len(results)} similar chunks for query")
            return results
            
        except Exception as e:
            logger.error(f"Error in similarity search: {str(e)}")
            raise
    
    def generate_answer(self, query: str, context: str) -> str:
        """Generate answer using Groq API with RAG context"""
        try:
            # Construct prompt for RAG
            prompt = f"""Based on the following context from the document, answer the user's question. If the context doesn't contain enough information to answer the question, say so clearly.

Context:
{context}

Question: {query}

Please provide a clear and accurate answer based on the context provided. If you cannot find the answer in the context, please state that clearly."""

            # Call Groq API
            chat_completion = self.groq_client.chat.completions.create(
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful assistant that answers questions based on provided document context. Always be accurate and cite the context when possible."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                model="llama3-8b-8192",  # You can change this to other available models
                temperature=0.3,
                max_tokens=1000
            )
            
            answer = chat_completion.choices[0].message.content.strip()
            logger.info("Successfully generated answer using Groq API")
            return answer
            
        except Exception as e:
            logger.error(f"Error generating answer with Groq: {str(e)}")
            return f"I apologize, but I encountered an error while generating the answer: {str(e)}"
    
    def process_pdf(self, pdf_path: str) -> bool:
        """Process PDF file and prepare it for RAG queries"""
        try:
            logger.info(f"Processing PDF: {pdf_path}")
            
            # Extract text from PDF
            text = self.extract_text_from_pdf(pdf_path)
            
            # Chunk the text
            self.document_chunks = chunk_text(text, chunk_size=1000, overlap=200)
            logger.info(f"Created {len(self.document_chunks)} chunks")
            
            if not self.document_chunks:
                raise Exception("No text chunks created from PDF")
            
            # Create embeddings
            embeddings = self.create_embeddings(self.document_chunks)
            
            # Build vector store
            self.build_vector_store(embeddings)
            
            self.is_initialized = True
            logger.info("PDF processed successfully and ready for queries")
            return True
            
        except Exception as e:
            logger.error(f"Error processing PDF: {str(e)}")
            self.reset()
            return False
    
    def query(self, question: str) -> Optional[Dict]:
        """Query the RAG system with a question"""
        try:
            if not self.is_ready():
                raise Exception("RAG system not initialized. Please process a PDF first.")
            
            logger.info(f"Processing query: {question[:100]}...")
            
            # Find relevant chunks
            relevant_chunks = self.similarity_search(question, k=5)
            
            if not relevant_chunks:
                return {
                    "answer": "I couldn't find relevant information in the document to answer your question.",
                    "context": "",
                    "confidence": 0
                }
            
            # Prepare context from top chunks
            context_parts = []
            for chunk in relevant_chunks[:3]:  # Use top 3 most relevant chunks
                context_parts.append(chunk['text'])
            
            context = "\n\n".join(context_parts)
            
            # Generate answer
            answer = self.generate_answer(question, context)
            
            # Calculate overall confidence
            avg_similarity = np.mean([chunk['similarity'] for chunk in relevant_chunks[:3]])
            
            return {
                "answer": answer,
                "context": context,
                "confidence": float(avg_similarity)
            }
            
        except Exception as e:
            logger.error(f"Error processing query: {str(e)}")
            return None
    
    def is_ready(self) -> bool:
        """Check if the RAG system is ready for queries"""
        return (self.is_initialized and 
                self.vector_store is not None and 
                len(self.document_chunks) > 0 and
                self.embedding_model is not None and
                self.groq_client is not None)
    
    def reset(self):
        """Reset the RAG system"""
        try:
            self.vector_store = None
            self.document_chunks = []
            self.is_initialized = False
            logger.info("RAG system reset successfully")
            
        except Exception as e:
            logger.error(f"Error resetting RAG system: {str(e)}")
