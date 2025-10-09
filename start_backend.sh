#!/bin/bash

# Install required dependencies
python3 -m pip install --quiet flask flask-cors scikit-learn groq PyPDF2 numpy 2>/dev/null

# Start the backend server
python3 backend.py
