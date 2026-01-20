# Mistral-7B-Instruct FastAPI Server

A FastAPI application for serving the Mistral-7B-Instruct-v0.3 model using vLLM engine.

## Features

- FastAPI REST API with OpenAI-compatible endpoints
- vLLM engine for efficient inference
- Support for chat completions and text completions
- Automatic GPU detection (CUDA for NVIDIA GPUs, Metal for Apple Silicon)
- Token usage tracking
- CORS enabled for web applications

## Prerequisites

### For macOS (Apple Silicon)
- macOS with Apple Silicon (M1/M2/M3)
- Python 3.8 or higher
- At least 16GB RAM recommended (model requires ~14GB)

### For Linux/Windows with NVIDIA GPU
- NVIDIA GPU with CUDA support
- CUDA 11.8 or higher
- Python 3.8 or higher
- At least 16GB GPU memory recommended

## Installation

1. **Clone or navigate to the project directory:**
```bash
cd model.deployment.server
```

2. **Create a virtual environment (recommended):**
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Note for macOS:** vLLM on macOS uses Metal backend. If you encounter issues, you may need to install additional dependencies:
```bash
pip install torch torchvision torchaudio
```

**Note for CUDA:** If you're using CUDA, ensure you have the correct PyTorch version:
```bash
# For CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## Configuration

You can modify the model settings in `main.py`:

```python
MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.3"
MAX_MODEL_LEN = 4096  # Adjust based on your GPU memory
GPU_MEMORY_UTILIZATION = 0.9  # Use 90% of available GPU memory
```

## Running the Server

### Start the server:
```bash
python main.py
```

Or using uvicorn directly:
```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

The server will:
1. Download the model on first run (this may take several minutes)
2. Load the model into memory
3. Start the API server on http://localhost:8000

### Check if the server is running:
```bash
curl http://localhost:8000/health
```

## API Endpoints

### Health Check
```bash
GET /health
```

### Chat Completions (OpenAI-compatible)
```bash
POST /v1/chat/completions
Content-Type: application/json

{
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Explain machine learning in simple terms."}
  ],
  "temperature": 0.7,
  "max_tokens": 256
}
```

### Text Completions
```bash
POST /v1/completions
Content-Type: application/json

{
  "prompt": "The future of AI is",
  "temperature": 0.7,
  "max_tokens": 256
}
```

## Example Usage

### Using curl:

**Chat completion:**
```bash
curl -X POST "http://localhost:8000/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "What is the capital of France?"}
    ],
    "temperature": 0.7,
    "max_tokens": 100
  }'
```

**Text completion:**
```bash
curl -X POST "http://localhost:8000/v1/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Once upon a time",
    "temperature": 0.7,
    "max_tokens": 100
  }'
```

### Using Python:

```python
import requests

# Chat completion
response = requests.post(
    "http://localhost:8000/v1/chat/completions",
    json={
        "messages": [
            {"role": "user", "content": "Explain quantum computing"}
        ],
        "temperature": 0.7,
        "max_tokens": 256
    }
)
print(response.json())
```

## API Documentation

Once the server is running, visit:
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## Important Notes

### macOS Considerations
- **CUDA is not available on macOS**. vLLM will automatically use Metal backend on Apple Silicon.
- The model will run on CPU/Metal, which may be slower than CUDA.
- Ensure you have sufficient RAM (16GB+ recommended).

### Performance Tips
- Reduce `MAX_MODEL_LEN` if you encounter out-of-memory errors
- Adjust `GPU_MEMORY_UTILIZATION` based on your system
- For Apple Silicon, consider using quantization for better performance

### Troubleshooting

**Out of memory errors:**
- Reduce `MAX_MODEL_LEN` in `main.py`
- Reduce `GPU_MEMORY_UTILIZATION`
- Use a quantized version of the model

**Model download issues:**
- Ensure you have sufficient disk space (~14GB)
- Check your internet connection
- The model will be cached in `~/.cache/huggingface/`

**Import errors:**
- Ensure all dependencies are installed: `pip install -r requirements.txt`
- For macOS, ensure PyTorch with Metal support is installed

## License

This project uses the Mistral-7B-Instruct-v0.3 model, which is licensed under Apache 2.0.

