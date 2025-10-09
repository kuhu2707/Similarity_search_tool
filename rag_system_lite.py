import os
import logging
from typing import List, Dict, Optional
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from groq import Groq
import PyPDF2
from utils import chunk_text, clean_text

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGSystem:
    def __init__(self):
        """Initialize the RAG system with TF-IDF vectorizer and Groq client"""
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        self.document_chunks = []
        self.document_vectors = None
        self.groq_client = None
        self.is_initialized = False
        
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize the TF-IDF vectorizer and Groq client"""
        try:
            # Initialize Groq client
            groq_api_key = os.getenv("GROQ_API_KEY", "")
            if not groq_api_key:
                logger.warning("GROQ_API_KEY not found in environment variables")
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
    
    def create_vectors(self, chunks: List[str]) -> np.ndarray:
        """Create TF-IDF vectors for text chunks"""
        try:
            logger.info(f"Creating TF-IDF vectors for {len(chunks)} chunks...")
            vectors = self.vectorizer.fit_transform(chunks)
            logger.info(f"Created vectors with shape: {vectors.shape}")
            return vectors
            
        except Exception as e:
            logger.error(f"Error creating vectors: {str(e)}")
            raise
    
    def similarity_search(self, query: str, k: int = 5) -> List[Dict]:
        """Perform similarity search to find relevant chunks"""
        try:
            # Create vector for query
            query_vector = self.vectorizer.transform([query])
            
            # Calculate cosine similarity
            similarities = cosine_similarity(query_vector, self.document_vectors)[0]
            
            # Get top k indices
            top_indices = np.argsort(similarities)[::-1][:k]
            
            # Prepare results
            results = []
            for idx in top_indices:
                if idx < len(self.document_chunks) and similarities[idx] > 0:
                    results.append({
                        'text': self.document_chunks[idx],
                        'similarity': float(similarities[idx]),
                        'index': int(idx)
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
                model="llama-3.1-8b-instant",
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
            
            # Create TF-IDF vectors
            self.document_vectors = self.create_vectors(self.document_chunks)
            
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
                self.document_vectors is not None and 
                len(self.document_chunks) > 0 and
                self.vectorizer is not None and
                self.groq_client is not None)
    
    def reset(self):
        """Reset the RAG system"""
        try:
            self.document_vectors = None
            self.document_chunks = []
            self.is_initialized = False
            self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
            logger.info("RAG system reset successfully")
            
        except Exception as e:
            logger.error(f"Error resetting RAG system: {str(e)}")
