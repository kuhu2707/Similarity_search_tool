

from flask import Flask, request, jsonify
from flask_cors import CORS
import os
from rag_system_lite import RAGSystem
import tempfile
import logging
from dotenv import load_dotenv

load_dotenv()

# Configure logging to see detailed output in your terminal
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# --- STATE MANAGEMENT ---
# This is the correct way to handle state.
# A single instance of RAGSystem is created when the server starts.
# This same object will handle all user requests, remembering the processed PDF.
logger.info("Initializing RAG System...")
rag_system = RAGSystem()
logger.info("RAG System initialized.")


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({"status": "healthy", "message": "Backend is running"})

@app.route('/upload_pdf', methods=['POST'])
def upload_pdf():
    """Upload and process PDF file"""
    try:
        if 'file' not in request.files:
            return jsonify({"success": False, "error": "No file provided"}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({"success": False, "error": "No file selected"}), 400
        
        if not file.filename.lower().endswith('.pdf'):
            return jsonify({"success": False, "error": "Only PDF files are allowed"}), 400
        
        # Save uploaded file to temporary location
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
            file.save(tmp_file.name)
            temp_path = tmp_file.name
        
        try:
            # Process PDF with RAG system
            logger.info(f"Processing PDF from temporary path: {temp_path}")
            success = rag_system.process_pdf(temp_path)
            
            if success:
                logger.info(f"Successfully processed PDF: {file.filename}")
                return jsonify({
                    "success": True, 
                    "message": f"PDF '{file.filename}' processed successfully"
                })
            else:
                logger.error("rag_system.process_pdf returned False.")
                return jsonify({
                    "success": False, 
                    "error": "Failed to process PDF"
                }), 500
        
        finally:
            # Clean up temporary file
            if os.path.exists(temp_path):
                os.unlink(temp_path)
    
    except Exception as e:
        logger.error(f"Error processing PDF upload: {str(e)}", exc_info=True)
        return jsonify({
            "success": False, 
            "error": f"Internal server error: {str(e)}"
        }), 500

@app.route('/query', methods=['POST'])
def query_pdf():
    """Query the processed PDF using RAG"""
    try:
        data = request.get_json()
        
        if not data or 'question' not in data:
            return jsonify({"success": False, "error": "No question provided"}), 400
        
        question = data['question'].strip()
        if not question:
            return jsonify({"success": False, "error": "Empty question provided"}), 400
        
        # Check if PDF has been processed
        # This check relies on the is_ready() method in your RAGSystem class
        if not rag_system.is_ready():
            logger.warning("Query attempted before PDF was processed.")
            return jsonify({
                "success": False, 
                "error": "No PDF has been processed yet. Please upload and process a PDF first."
            }), 400
        
        # Get answer using RAG system
        logger.info(f"Querying with question: {question[:50]}...")
        result = rag_system.query(question)
        
        if result:
            logger.info(f"Successfully answered question.")
            return jsonify({
                "success": True,
                "answer": result.get("answer", "I couldn't find a relevant answer."),
                "context": result.get("context", ""),
                "confidence": result.get("confidence", 0)
            })
        else:
            logger.error("rag_system.query returned None or False.")
            return jsonify({
                "success": False,
                "error": "Failed to generate answer"
            }), 500
    
    except Exception as e:
        logger.error(f"Error processing query: {str(e)}", exc_info=True)
        return jsonify({
            "success": False,
            "error": f"Internal server error: {str(e)}"
        }), 500

@app.route('/reset', methods=['POST'])
def reset_system():
    """Reset the RAG system"""
    try:
        rag_system.reset()
        logger.info("RAG system reset successfully")
        return jsonify({
            "success": True,
            "message": "System reset successfully"
        })
    
    except Exception as e:
        logger.error(f"Error resetting system: {str(e)}", exc_info=True)
        return jsonify({
            "success": False,
            "error": f"Failed to reset system: {str(e)}"
        }), 500

@app.errorhandler(404)
def not_found(error):
    return jsonify({"success": False, "error": "Endpoint not found"}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({"success": False, "error": "Internal server error"}), 500

if __name__ == '__main__':
    logger.info("Starting Flask backend server...")
    # Use debug=True for development to see more detailed errors
    app.run(host='0.0.0.0', port=8000, debug=True)
