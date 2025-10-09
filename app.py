import streamlit as st
import requests
import base64
from io import BytesIO
import time
import os

# Page configuration
st.set_page_config(
    page_title="PDF ChatBot - RAG System",
    page_icon="📚",
    layout="wide"
)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pdf_uploaded" not in st.session_state:
    st.session_state.pdf_uploaded = False
if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False
if "current_pdf" not in st.session_state:
    st.session_state.current_pdf = None

# Backend URL
BACKEND_URL = "http://localhost:8000"

def upload_pdf_to_backend(pdf_file):
    """Upload PDF to backend for processing"""
    try:
        files = {"file": (pdf_file.name, pdf_file.getvalue(), "application/pdf")}
        response = requests.post(f"{BACKEND_URL}/upload_pdf", files=files, timeout=60)
        
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Error uploading PDF: {response.text}")
            return None
    except requests.exceptions.RequestException as e:
        st.error(f"Connection error: {str(e)}")
        return None

def query_pdf(question):
    """Send question to backend for RAG processing"""
    try:
        data = {"question": question}
        response = requests.post(f"{BACKEND_URL}/query", json=data, timeout=30)
        
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Error querying PDF: {response.text}")
            return None
    except requests.exceptions.RequestException as e:
        st.error(f"Connection error: {str(e)}")
        return None

def reset_conversation():
    """Reset the conversation and PDF processing"""
    try:
        response = requests.post(f"{BACKEND_URL}/reset", timeout=10)
        if response.status_code == 200:
            st.session_state.messages = []
            st.session_state.pdf_uploaded = False
            st.session_state.pdf_processed = False
            st.session_state.current_pdf = None
            st.success("Conversation reset successfully!")
            st.rerun()
    except requests.exceptions.RequestException as e:
        st.error(f"Error resetting conversation: {str(e)}")

# Main title
st.title("📚 PDF ChatBot with RAG System")
st.markdown("Upload a PDF and ask questions about its content using advanced AI")

# Sidebar for PDF upload
with st.sidebar:
    st.header("📄 PDF Upload")
    
    # Reset button
    if st.button("🔄 Reset Conversation", use_container_width=True):
        reset_conversation()
    
    st.divider()
    
    # PDF upload
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type="pdf",
        help="Upload a PDF document to start asking questions"
    )
    
    if uploaded_file is not None:
        if st.session_state.current_pdf != uploaded_file.name:
            st.session_state.pdf_uploaded = True
            st.session_state.pdf_processed = False
            st.session_state.current_pdf = uploaded_file.name
            st.session_state.messages = []
        
        st.success(f"✅ PDF uploaded: {uploaded_file.name}")
        
        # Process PDF button
        if not st.session_state.pdf_processed:
            if st.button("🔄 Process PDF", use_container_width=True):
                with st.spinner("Processing PDF... This may take a moment."):
                    result = upload_pdf_to_backend(uploaded_file)
                    
                    if result and result.get("success"):
                        st.session_state.pdf_processed = True
                        st.success("✅ PDF processed successfully!")
                        st.rerun()
                    else:
                        st.error("❌ Failed to process PDF")
        else:
            st.success("✅ PDF ready for questions!")
    
    # PDF info
    if st.session_state.pdf_processed:
        st.divider()
        st.markdown("### 📊 Document Status")
        st.markdown("✅ **Ready for Questions**")
        st.markdown("You can now ask questions about the uploaded PDF content.")

# Main chat interface
if st.session_state.pdf_processed:
    # Chat messages container
    chat_container = st.container()
    
    with chat_container:
        # Display chat messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                
                # Display source context for assistant messages
                if message["role"] == "assistant" and "context" in message:
                    with st.expander("📄 Source Context"):
                        st.markdown(message["context"])
    
    # Chat input
    if prompt := st.chat_input("Ask a question about your PDF..."):
        # Add user message to chat
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Get AI response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = query_pdf(prompt)
                
                if response and response.get("success"):
                    answer = response.get("answer", "I couldn't find a relevant answer.")
                    context = response.get("context", "")
                    
                    st.markdown(answer)
                    
                    # Add assistant message to chat
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": answer,
                        "context": context
                    })
                    
                    # Display source context
                    if context:
                        with st.expander("📄 Source Context"):
                            st.markdown(context)
                else:
                    error_msg = "Sorry, I encountered an error while processing your question. Please try again."
                    st.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": error_msg
                    })

else:
    # Welcome screen
    st.markdown("## 🚀 Getting Started")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        ### 1️⃣ Upload PDF
        Use the sidebar to upload your PDF document.
        """)
    
    with col2:
        st.markdown("""
        ### 2️⃣ Process Document
        Click "Process PDF" to analyze and index your document.
        """)
    
    with col3:
        st.markdown("""
        ### 3️⃣ Ask Questions
        Start asking questions about your PDF content!
        """)
    
    st.divider()
    
    st.markdown("""
    ## 🔍 What you can do:
    
    - **Ask specific questions** about the content of your PDF
    - **Request summaries** of sections or the entire document
    - **Find information** quickly using natural language queries
    - **Get contextual answers** with source references
    
    **Example questions:**
    - "What is the main topic of this document?"
    - "Can you summarize the key points?"
    - "What does the document say about [specific topic]?"
    """)

# Footer
st.divider()
st.markdown(
    "<p style='text-align: center; color: gray;'>Powered by RAG System with Groq AI 🤖</p>", 
    unsafe_allow_html=True
)
