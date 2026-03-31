"""
serve.py — Production FastAPI inference server.

Exposes an OpenAI-compatible API so you can use your model with any
client that supports the OpenAI format (LangChain, Continue, etc).

Endpoints:
  POST /v1/chat/completions     — Chat completions (streaming + non-streaming)
  POST /v1/completions          — Raw text completions
  GET  /v1/models               — List available models
  GET  /health                  — Health check

Usage:
    # Start the server
    python serve.py --ckpt ./checkpoints/rlhf/best.pt --port 8000

    # Test with curl
    curl -X POST http://localhost:8000/v1/chat/completions \
      -H "Content-Type: application/json" \
      -d '{"model": "myLLM", "messages": [{"role": "user", "content": "Hello!"}]}'
"""

from __future__ import annotations
import argparse
import asyncio
import time
import uuid
from typing import AsyncGenerator, Optional, Literal

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field
import uvicorn

from model.gpt import LanguageModel
from tokenizer.tokenizer import MyTokenizer

# ─────────────────────────────────────────────────────────────────────────────
# REQUEST / RESPONSE SCHEMAS (OpenAI compatible)
# ─────────────────────────────────────────────────────────────────────────────

class Message(BaseModel):
    role:    Literal["system", "user", "assistant"]
    content: str

class ChatCompletionRequest(BaseModel):
    model:             str = "myLLM"
    messages:          list[Message]
    max_tokens:        int   = Field(default=512, ge=1, le=4096)
    temperature:       float = Field(default=0.7,  ge=0.0, le=2.0)
    top_p:             float = Field(default=0.9,  ge=0.0, le=1.0)
    top_k:             int   = Field(default=50,   ge=0)
    repetition_penalty:float = Field(default=1.1,  ge=1.0, le=2.0)
    stream:            bool  = False
    stop:              Optional[list[str]] = None

class CompletionRequest(BaseModel):
    model:      str   = "myLLM"
    prompt:     str
    max_tokens: int   = Field(default=256, ge=1, le=4096)
    temperature:float = Field(default=0.7)
    top_p:      float = Field(default=0.9)
    top_k:      int   = Field(default=50)
    stream:     bool  = False


# ─────────────────────────────────────────────────────────────────────────────
# MODEL STATE (loaded once at startup)
# ─────────────────────────────────────────────────────────────────────────────

class ModelState:
    model:     LanguageModel | None = None
    tokenizer: MyTokenizer   | None = None
    device:    torch.device  | None = None
    model_id:  str                  = "myLLM"

state = ModelState()


# ─────────────────────────────────────────────────────────────────────────────
# FASTAPI APP
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="myLLM API",
    description="OpenAI-compatible inference API for your custom LLM",
    version="1.0.0",
)


@app.on_event("startup")
async def startup():
    """Warm up: run a short generation to JIT-compile the model graph."""
    if state.model is not None:
        print("Warming up model...")
        dummy = torch.tensor([[state.tokenizer.bos_id]], device=state.device)
        _ = state.model.generate(dummy, max_new_tokens=5)
        print("Model ready.")


@app.get("/health")
async def health():
    return {
        "status":   "ok",
        "model":    state.model_id,
        "device":   str(state.device),
        "has_model":state.model is not None,
    }


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [{
            "id":      state.model_id,
            "object":  "model",
            "created": int(time.time()),
            "owned_by":"local",
        }]
    }


# ─────────────────────────────────────────────────────────────────────────────
# GENERATION HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _encode_chat(messages: list[Message]) -> list[int]:
    """Format chat messages and encode to token IDs."""
    msg_dicts = [{"role": m.role, "content": m.content} for m in messages]
    return state.tokenizer.encode_chat(msg_dicts, add_generation_prompt=True)


async def _stream_tokens(
    input_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
    stop_strings: list[str],
    request_id: str,
    object_type: str,
) -> AsyncGenerator[str, None]:
    """
    Async generator that yields Server-Sent Events for streaming.
    Generates one token at a time and yields each as an SSE chunk.
    """
    import json

    model     = state.model
    tokenizer = state.tokenizer
    device    = state.device

    model.eval()
    kv_cache = [{} for _ in range(model.config.n_layers)]

    # Prefill
    _ = model.forward(input_ids, kv_cache=kv_cache)

    generated_text = ""
    generated_ids  = []

    for _ in range(max_new_tokens):
        last_id = input_ids[:, -1:] if not generated_ids else \
                  torch.tensor([[generated_ids[-1]]], device=device)

        with torch.no_grad(), torch.autocast(device_type=device.type,
                                              dtype=torch.bfloat16):
            out    = model.forward(last_id, kv_cache=kv_cache)
            logits = out["logits"][:, -1, :]

        # Sampling
        if repetition_penalty != 1.0:
            for tid in set(generated_ids):
                logits[0, tid] = logits[0, tid] / repetition_penalty \
                    if logits[0, tid] > 0 else logits[0, tid] * repetition_penalty

        logits = logits / max(temperature, 1e-8)

        if top_k > 0:
            kval = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1, None]
            logits = logits.masked_fill(logits < kval, float("-inf"))

        if top_p < 1.0:
            sorted_probs, sorted_idx = torch.sort(torch.softmax(logits, -1), descending=True)
            cum = sorted_probs.cumsum(-1)
            sorted_probs[cum - sorted_probs > top_p] = 0
            sorted_probs /= sorted_probs.sum(-1, keepdim=True)
            next_id = sorted_idx.gather(1, torch.multinomial(sorted_probs, 1))
        else:
            next_id = torch.multinomial(torch.softmax(logits, -1), 1)

        token_id = next_id.item()

        if token_id == tokenizer.eos_id:
            break

        generated_ids.append(token_id)
        token_text = tokenizer.decode([token_id], skip_special_tokens=True)
        generated_text += token_text

        # Build SSE chunk
        if object_type == "chat":
            delta = {"role": "assistant", "content": token_text}
            chunk = {
                "id":      request_id,
                "object":  "chat.completion.chunk",
                "created": int(time.time()),
                "model":   state.model_id,
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
        else:
            chunk = {
                "id":      request_id,
                "object":  "text_completion",
                "created": int(time.time()),
                "model":   state.model_id,
                "choices": [{"text": token_text, "index": 0, "finish_reason": None}],
            }

        yield f"data: {json.dumps(chunk)}\n\n"
        await asyncio.sleep(0)  # yield control back to event loop

        # Check stop strings
        if stop_strings:
            if any(s in generated_text for s in stop_strings):
                break

    # Final chunk with finish_reason
    if object_type == "chat":
        final = {
            "id": request_id, "object": "chat.completion.chunk",
            "created": int(time.time()), "model": state.model_id,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
    else:
        final = {
            "id": request_id, "object": "text_completion",
            "created": int(time.time()), "model": state.model_id,
            "choices": [{"text": "", "index": 0, "finish_reason": "stop"}],
        }

    import json
    yield f"data: {json.dumps(final)}\n\n"
    yield "data: [DONE]\n\n"


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    if state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    request_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    ids        = _encode_chat(request.messages)
    ids_tensor = torch.tensor([ids], dtype=torch.long, device=state.device)
    stop_strs  = request.stop or []

    if request.stream:
        return StreamingResponse(
            _stream_tokens(ids_tensor, request.max_tokens, request.temperature,
                           request.top_p, request.top_k, request.repetition_penalty,
                           stop_strs, request_id, "chat"),
            media_type="text/event-stream",
            headers={"X-Accel-Buffering": "no"},
        )

    # Non-streaming: generate full response
    with torch.no_grad():
        out_ids  = state.model.generate(
            ids_tensor,
            max_new_tokens   = request.max_tokens,
            temperature      = request.temperature,
            top_p            = request.top_p,
            top_k            = request.top_k,
            repetition_penalty=request.repetition_penalty,
            eos_token_id     = state.tokenizer.eos_id,
        )

    new_ids  = out_ids[0, len(ids):].tolist()
    response_text = state.tokenizer.decode(new_ids)

    # Trim at stop strings
    for s in stop_strs:
        if s in response_text:
            response_text = response_text[:response_text.index(s)]

    prompt_tokens    = len(ids)
    completion_tokens= len(new_ids)

    return {
        "id":      request_id,
        "object":  "chat.completion",
        "created": int(time.time()),
        "model":   state.model_id,
        "choices": [{
            "index":         0,
            "message":       {"role": "assistant", "content": response_text.strip()},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens":     prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens":      prompt_tokens + completion_tokens,
        }
    }


@app.post("/v1/completions")
async def completions(request: CompletionRequest):
    if state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    request_id = f"cmpl-{uuid.uuid4().hex[:12]}"
    ids        = state.tokenizer.encode(request.prompt)
    ids_tensor = torch.tensor([ids], dtype=torch.long, device=state.device)

    if request.stream:
        return StreamingResponse(
            _stream_tokens(ids_tensor, request.max_tokens, request.temperature,
                           request.top_p, request.top_k, 1.0, [], request_id, "text"),
            media_type="text/event-stream",
        )

    with torch.no_grad():
        out_ids = state.model.generate(
            ids_tensor,
            max_new_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
        )

    new_ids  = out_ids[0, len(ids):].tolist()
    text_out = state.tokenizer.decode(new_ids)

    return {
        "id":      request_id,
        "object":  "text_completion",
        "created": int(time.time()),
        "model":   state.model_id,
        "choices": [{"text": text_out, "index": 0, "finish_reason": "stop", "logprobs": None}],
        "usage":   {"prompt_tokens": len(ids), "completion_tokens": len(new_ids),
                    "total_tokens": len(ids) + len(new_ids)},
    }


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Serve language model via FastAPI")
    parser.add_argument("--ckpt",       required=True, help="Path to model checkpoint")
    parser.add_argument("--tokenizer",  default="./tokenizer/tokenizer.json")
    parser.add_argument("--host",       default="0.0.0.0")
    parser.add_argument("--port",       type=int, default=8000)
    parser.add_argument("--workers",    type=int, default=1)
    parser.add_argument("--model-id",   default="myLLM")
    parser.add_argument("--device",     default=None, help="'cuda', 'cpu', or None for auto")
    args = parser.parse_args()

    # ── Load model ────────────────────────────────────────────────────────────
    if args.device:
        device = torch.device(args.device)
    else:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

    print(f"Loading model from {args.ckpt} on {device}...")
    state.device    = device
    state.model_id  = args.model_id
    state.tokenizer = MyTokenizer(args.tokenizer)
    state.model     = LanguageModel.load(args.ckpt, device=str(device))
    state.model.eval()

    if hasattr(torch, "compile") and device.type == "cuda":
        print("Compiling model with torch.compile()...")
        state.model = torch.compile(state.model)

    print(f"Model loaded: {state.model}")
    print(f"Serving at http://{args.host}:{args.port}")
    print(f"API docs at  http://{args.host}:{args.port}/docs")

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        workers=args.workers,
        log_level="info",
    )


if __name__ == "__main__":
    main()
