import re
from typing import List
import logging

logger = logging.getLogger(__name__)

def clean_text(text: str) -> str:
    """Clean and preprocess extracted text"""
    try:
        # Remove extra whitespace and normalize line breaks
        text = re.sub(r'\s+', ' ', text)
        
        # Remove page numbers and headers/footers patterns
        text = re.sub(r'Page \d+', '', text)
        text = re.sub(r'\d+\s*$', '', text, flags=re.MULTILINE)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s\-.,!?;:()\[\]{}"\'/]', ' ', text)
        
        # Remove extra spaces
        text = ' '.join(text.split())
        
        return text.strip()
        
    except Exception as e:
        logger.error(f"Error cleaning text: {str(e)}")
        return text

def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """Split text into overlapping chunks for better context preservation"""
    try:
        if not text or not text.strip():
            return []
        
        # Split text into sentences for better chunk boundaries
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        chunks = []
        current_chunk = ""
        current_length = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            sentence_length = len(sentence)
            
            # If adding this sentence would exceed chunk size, start a new chunk
            if current_length + sentence_length > chunk_size and current_chunk:
                chunks.append(current_chunk.strip())
                
                # Start new chunk with overlap
                overlap_text = ""
                if overlap > 0 and chunks:
                    # Take last part of previous chunk for overlap
                    words = current_chunk.split()
                    overlap_words = words[-min(overlap//10, len(words)):]  # Approximate word-based overlap
                    overlap_text = " ".join(overlap_words)
                
                current_chunk = overlap_text + " " + sentence if overlap_text else sentence
                current_length = len(current_chunk)
            else:
                # Add sentence to current chunk
                current_chunk += " " + sentence if current_chunk else sentence
                current_length += sentence_length + 1  # +1 for space
        
        # Add the last chunk if it has content
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        
        # Remove empty chunks and very short chunks
        filtered_chunks = [chunk for chunk in chunks if len(chunk.strip()) > 50]
        
        logger.info(f"Created {len(filtered_chunks)} text chunks from {len(text)} characters")
        return filtered_chunks
        
    except Exception as e:
        logger.error(f"Error chunking text: {str(e)}")
        return [text] if text else []

def format_context_for_display(context: str, max_length: int = 500) -> str:
    """Format context text for display in the UI"""
    try:
        if not context:
            return "No context available"
        
        # Truncate if too long
        if len(context) > max_length:
            context = context[:max_length] + "..."
        
        # Add some basic formatting
        context = context.replace('\n\n', '\n')
        context = context.strip()
        
        return context
        
    except Exception as e:
        logger.error(f"Error formatting context: {str(e)}")
        return context

def validate_pdf_file(file_path: str) -> bool:
    """Validate if file is a valid PDF"""
    try:
        import os
        
        if not os.path.exists(file_path):
            return False
        
        if not file_path.lower().endswith('.pdf'):
            return False
        
        # Check if file is not empty
        if os.path.getsize(file_path) == 0:
            return False
        
        # Basic PDF header check
        with open(file_path, 'rb') as f:
            header = f.read(5)
            if not header.startswith(b'%PDF-'):
                return False
        
        return True
        
    except Exception as e:
        logger.error(f"Error validating PDF file: {str(e)}")
        return False
