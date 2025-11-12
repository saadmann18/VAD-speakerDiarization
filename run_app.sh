#!/bin/bash
# Quick launcher for Gradio app with HF token

echo "=========================================="
echo "VAD + Speaker Diarization - Gradio App"
echo "=========================================="

# Check if .env file exists
if [ -f ".env" ]; then
    echo "✓ Found .env file"
    # Load token from .env
    export HF_TOKEN=$(grep HF_TOKEN .env | cut -d '=' -f2)
fi

# Check if token is set
if [ -z "$HF_TOKEN" ]; then
    echo ""
    echo "❌ HF_TOKEN not set!"
    echo ""
    echo "Please set your Hugging Face token:"
    echo "  export HF_TOKEN='your_token_here'"
    echo ""
    echo "Or create a .env file with:"
    echo "  HF_TOKEN=your_token_here"
    echo ""
    echo "Get your token at: https://huggingface.co/settings/tokens"
    echo "Accept model at: https://huggingface.co/pyannote/speaker-diarization-3.1"
    echo ""
    exit 1
fi

echo "✓ HF_TOKEN is set"
echo ""
echo "Starting Gradio app..."
echo "Open browser to: http://localhost:7860"
echo ""
echo "Press Ctrl+C to stop"
echo "=========================================="
echo ""

# Run the app
python app.py
