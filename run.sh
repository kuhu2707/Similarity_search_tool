#!/bin/bash

# Start the Flask backend server in the background
echo "--- STARTING FLASK BACKEND ---"
gunicorn --bind 0.0.0.0:8000 backend:app &

# Wait for a few seconds to ensure the backend is up
sleep 5

# Start the Streamlit frontend in the foreground
# This will be the main process for the Hugging Face Space
echo "--- STARTING STREAMLIT FRONTEND ---"
streamlit run app.py --server.port 7860 --server.address 0.0.0.0