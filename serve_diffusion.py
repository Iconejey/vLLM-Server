import argparse
import base64
import io
import time
import torch
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel
from typing import Optional, List
import uvicorn
from diffusers import StableDiffusionXLPipeline

app = FastAPI(title="Stable Diffusion XL Serving API")
pipe = None
model_name = "unknown"

class ImageGenerationRequest(BaseModel):
    prompt: str
    negative_prompt: Optional[str] = None
    n: Optional[int] = 1
    size: Optional[str] = "1024x1024"
    response_format: Optional[str] = "b64_json"
    num_inference_steps: Optional[int] = 30
    guidance_scale: Optional[float] = 7.5

class ImageResponseData(BaseModel):
    b64_json: Optional[str] = None
    url: Optional[str] = None

class ImageGenerationResponse(BaseModel):
    created: int
    data: List[ImageResponseData]

@app.post("/v1/images/generations", response_model=ImageGenerationResponse)
async def generate_image(request: ImageGenerationRequest):
    global pipe
    if pipe is None:
        raise HTTPException(status_code=500, detail="Diffusion model not loaded")
    
    try:
        # Default size
        width, height = 1024, 1024
        if request.size:
            parts = request.size.split("x")
            if len(parts) == 2:
                try:
                    width = int(parts[0])
                    height = int(parts[1])
                except ValueError:
                    pass
        
        # Run inference in bfloat16 & inference mode
        with torch.inference_mode():
            images = pipe(
                prompt=request.prompt,
                negative_prompt=request.negative_prompt,
                num_inference_steps=request.num_inference_steps,
                guidance_scale=request.guidance_scale,
                width=width,
                height=height,
                num_images_per_prompt=request.n or 1
            ).images
        
        data = []
        for img in images:
            buffered = io.BytesIO()
            img.save(buffered, format="PNG")
            img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
            
            if request.response_format == "b64_json":
                data.append(ImageResponseData(b64_json=img_str))
            else:
                data.append(ImageResponseData(url=f"data:image/png;base64,{img_str}"))
                
        return ImageGenerationResponse(
            created=int(time.time()),
            data=data
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
@app.get("/v1/health")
async def health():
    return {"status": "ok", "model": model_name}

@app.get("/v1/models")
async def models():
    return {
        "object": "list",
        "data": [
            {
                "id": model_name,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "organization"
            }
        ]
    }

@app.get("/metrics")
async def metrics():
    # Return mock Prometheus metrics matching the expectations of server.js
    metrics_data = (
        '# HELP vllm:cache_config_info Cache config info\n'
        '# TYPE vllm:cache_config_info gauge\n'
        'vllm:cache_config_info{kv_cache_size_tokens="1024"} 1.0\n'
        '# HELP vllm:kv_cache_usage_perc KV cache usage percentage\n'
        '# TYPE vllm:kv_cache_usage_perc gauge\n'
        'vllm:kv_cache_usage_perc 0.0\n'
        '# HELP vllm:cpu_cache_usage_perc CPU cache usage percentage\n'
        '# TYPE vllm:cpu_cache_usage_perc gauge\n'
        'vllm:cpu_cache_usage_perc 0.0\n'
        '# HELP vllm:prompt_tokens_total Prompt tokens total\n'
        '# TYPE vllm:prompt_tokens_total counter\n'
        'vllm:prompt_tokens_total 0.0\n'
        '# HELP vllm:generation_tokens_total Generation tokens total\n'
        '# TYPE vllm:generation_tokens_total counter\n'
        'vllm:generation_tokens_total 0.0\n'
    )
    return Response(content=metrics_data, media_type="text/plain")

def main():
    global pipe, model_name
    parser = argparse.ArgumentParser(description="Serve Stable Diffusion Models on Port 8002")
    parser.add_argument("--model", type=str, required=True, help="Hugging Face model ID or path")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8002)
    parser.add_argument("--vae-use-slicing", action="store_true", help="Enable VAE slicing to save memory")
    parser.add_argument("--vae-use-tiling", action="store_true", help="Enable VAE tiling to save memory")
    
    # parse_known_args is used to ignore extra unrecognized vLLM-specific arguments safely
    args, unknown = parser.parse_known_args()
    
    model_name = args.model
    print(f"Loading diffusion model: {model_name} on CUDA device {torch.cuda.current_device()}...")
    print(f"Ignored arguments: {unknown}")
    
    # Load model XL pipeline in bf16
    pipe = StableDiffusionXLPipeline.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        use_safetensors=True
    )
    
    # Apply memory saving optimizations
    if args.vae_use_slicing:
        print("Enabling VAE slicing...")
        if hasattr(pipe, "enable_vae_slicing"):
            pipe.enable_vae_slicing()
        elif hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
            pipe.vae.enable_slicing()
    if args.vae_use_tiling:
        print("Enabling VAE tiling...")
        if hasattr(pipe, "enable_vae_tiling"):
            pipe.enable_vae_tiling()
        elif hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()
        
    pipe.to("cuda")
    print("Diffusion model loaded successfully on CUDA!")
    
    uvicorn.run(app, host=args.host, port=args.port)

if __name__ == "__main__":
    main()
