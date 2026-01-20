"""
FastAPI application for serving Mistral-7B-Instruct-v0.3 using vLLM engine.
"""
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from vllm import LLM, SamplingParams


# Model configuration
MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.3"
MAX_MODEL_LEN = 4096  # Adjust based on your GPU memory
GPU_MEMORY_UTILIZATION = 0.9  # Use 90% of available GPU memory


# Global model instance
llm: LLM | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load model on startup and cleanup on shutdown."""
    global llm
    
    print("Loading Mistral-7B-Instruct-v0.3 model...")
    try:
        # vLLM will automatically use Metal on Apple Silicon Macs
        # For CUDA, it would detect NVIDIA GPUs automatically
        llm = LLM(
            model=MODEL_NAME,
            max_model_len=MAX_MODEL_LEN,
            gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
            trust_remote_code=True,
        )
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        raise
    
    yield
    
    # Cleanup
    print("Shutting down model...")
    llm = None


app = FastAPI(
    title="Mistral-7B-Instruct API",
    description="FastAPI server for Mistral-7B-Instruct-v0.3 using vLLM",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request/Response models
class Message(BaseModel):
    role: str = Field(..., description="Role of the message sender (user, assistant, system)")
    content: str = Field(..., description="Content of the message")


class ChatRequest(BaseModel):
    messages: list[Message] = Field(..., description="List of chat messages")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0, description="Sampling temperature")
    max_tokens: int = Field(default=256, ge=1, le=4096, description="Maximum tokens to generate")
    top_p: float = Field(default=1.0, ge=0.0, le=1.0, description="Top-p sampling parameter")
    top_k: int = Field(default=-1, ge=-1, description="Top-k sampling parameter (-1 for disabled)")


class ChatResponse(BaseModel):
    response: str = Field(..., description="Generated response")
    finish_reason: str = Field(..., description="Reason for completion")
    usage: dict[str, int] = Field(..., description="Token usage statistics")


class CompletionRequest(BaseModel):
    prompt: str = Field(..., description="Input prompt")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0, description="Sampling temperature")
    max_tokens: int = Field(default=256, ge=1, le=4096, description="Maximum tokens to generate")
    top_p: float = Field(default=1.0, ge=0.0, le=1.0, description="Top-p sampling parameter")
    top_k: int = Field(default=-1, ge=-1, description="Top-k sampling parameter (-1 for disabled)")
    stop: list[str] | None = Field(default=None, description="Stop sequences")


class CompletionResponse(BaseModel):
    text: str = Field(..., description="Generated text")
    finish_reason: str = Field(..., description="Reason for completion")
    usage: dict[str, int] = Field(..., description="Token usage statistics")


@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model": MODEL_NAME,
        "message": "Mistral-7B-Instruct API is running"
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": llm is not None
    }


@app.post("/v1/chat/completions", response_model=ChatResponse)
async def chat_completions(request: ChatRequest):
    """
    Chat completion endpoint following OpenAI API format.
    """
    if llm is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Format messages for Mistral's chat template
        formatted_prompt = llm.get_tokenizer().apply_chat_template(
            [{"role": msg.role, "content": msg.content} for msg in request.messages],
            tokenize=False,
            add_generation_prompt=True
        )
        
        # Create sampling parameters
        sampling_params = SamplingParams(
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            top_p=request.top_p,
            top_k=request.top_k if request.top_k > 0 else None,
        )
        
        # Generate response
        outputs = llm.generate([formatted_prompt], sampling_params)
        
        # Extract response
        generated_text = outputs[0].outputs[0].text
        finish_reason = outputs[0].outputs[0].finish_reason
        
        # Calculate token usage
        prompt_tokens = len(outputs[0].prompt_token_ids)
        completion_tokens = len(outputs[0].outputs[0].token_ids)
        total_tokens = prompt_tokens + completion_tokens
        
        return ChatResponse(
            response=generated_text,
            finish_reason=finish_reason,
            usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens
            }
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation error: {str(e)}")


@app.post("/v1/completions", response_model=CompletionResponse)
async def completions(request: CompletionRequest):
    """
    Text completion endpoint.
    """
    if llm is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Create sampling parameters
        sampling_params = SamplingParams(
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            top_p=request.top_p,
            top_k=request.top_k if request.top_k > 0 else None,
            stop=request.stop,
        )
        
        # Generate response
        outputs = llm.generate([request.prompt], sampling_params)
        
        # Extract response
        generated_text = outputs[0].outputs[0].text
        finish_reason = outputs[0].outputs[0].finish_reason
        
        # Calculate token usage
        prompt_tokens = len(outputs[0].prompt_token_ids)
        completion_tokens = len(outputs[0].outputs[0].token_ids)
        total_tokens = prompt_tokens + completion_tokens
        
        return CompletionResponse(
            text=generated_text,
            finish_reason=finish_reason,
            usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens
            }
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation error: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)

