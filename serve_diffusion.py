import argparse
import base64
import io
import time
import torch
import os
import json
import uuid
import requests
from dotenv import load_dotenv
from PIL import Image
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel
from typing import Optional, List, Tuple
import uvicorn
from diffusers import StableDiffusionXLPipeline

# Load environment variables from .env
load_dotenv("/home/nicolas/vllm-server/.env")

app = FastAPI(title="Stable Diffusion XL Serving API")
pipe = None
model_name = "unknown"
ip_adapter_loaded = False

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
    reference_images: Optional[List[str]] = None
    search_queries: Optional[List[str]] = None

def get_active_text_port() -> int:
    try:
        if os.path.exists("/home/nicolas/vllm-server/active_config.json"):
            with open("/home/nicolas/vllm-server/active_config.json", "r") as f:
                active = json.load(f)
            config_name = active.get("name")
            if config_name and os.path.exists("/home/nicolas/vllm-server/configs.json"):
                with open("/home/nicolas/vllm-server/configs.json", "r") as f:
                    configs = json.load(f)
                for cfg in configs:
                    if cfg.get("name") == config_name:
                        for svc in cfg.get("services", []):
                            if svc.get("type") == "text":
                                port = svc.get("vllm_arguments", {}).get("port")
                                if port:
                                    return int(port)
    except Exception as e:
        print(f"Error reading config port, fallback to 8001: {e}")
    return 8001

def get_text_model_name(port: int) -> str:
    headers = {}
    vllm_api_key = os.environ.get("VLLM_API_KEY")
    if vllm_api_key:
        headers["Authorization"] = f"Bearer {vllm_api_key}"
    try:
        r = requests.get(f"http://127.0.0.1:{port}/v1/models", headers=headers, timeout=5)
        if r.status_code == 200:
            data = r.json()
            if "data" in data and len(data["data"]) > 0:
                return data["data"][0]["id"]
    except Exception as e:
        print(f"Error fetching model name from vLLM on port {port}: {e}")
    return "/home/nicolas/vllm-server/Dhanishtha-nsfw-INT4"

def generate_search_queries(prompt: str) -> List[str]:
    port = get_active_text_port()
    m_name = get_text_model_name(port)
    headers = {"Content-Type": "application/json"}
    vllm_api_key = os.environ.get("VLLM_API_KEY")
    if vllm_api_key:
        headers["Authorization"] = f"Bearer {vllm_api_key}"
    
    system_prompt = (
        "You are an assistant that translates a user's image generation prompt into exactly 3 highly relevant, distinct search queries for Google Images. "
        "These search queries will be used to find reference images for the character, object, style, or setting.\n"
        "Respond with EXACTLY 3 lines, each containing exactly one search query. Do not add any bullet points, numbers, markdown formatting, or introductory/explanatory text. "
        "Just the search queries, one per line."
    )
    
    payload = {
        "model": m_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"User Prompt: {prompt}"}
        ],
        "temperature": 0.5,
        "max_tokens": 100
    }
    
    try:
        r = requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=payload, headers=headers, timeout=15)
        if r.status_code == 200:
            content = r.json()["choices"][0]["message"]["content"]
            import re
            # Strip any <think>...</think> blocks and their content
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL)
            # Strip any loose or remaining think tags
            content = re.sub(r"</?think>", "", content, flags=re.IGNORECASE)
            
            lines = [line.strip() for line in content.strip().split("\n") if line.strip()]
            queries = []
            for l in lines:
                l_cleaned = l
                for prefix in ["1.", "2.", "3.", "-", "*"]:
                    if l_cleaned.startswith(prefix):
                        l_cleaned = l_cleaned[len(prefix):].strip()
                l_cleaned = l_cleaned.strip("\"' ")
                if l_cleaned:
                    queries.append(l_cleaned)
            return queries[:3]
    except Exception as e:
        print(f"Error generating search queries: {e}")
    
    words = [w.strip() for w in prompt.split() if len(w.strip()) > 3]
    if len(words) >= 3:
        return [" ".join(words[:3]), " ".join(words[1:4]), " ".join(words[2:5])][:3]
    return [prompt[:50]]

def get_ddg_image_urls(queries: List[str]) -> List[str]:
    from ddgs import DDGS
    import hashlib
    
    urls = []
    seen = set()
    print(f"Querying DuckDuckGo Image Search for queries: {queries}")
    
    for q in queries:
        try:
            with DDGS() as ddgs:
                results = list(ddgs.images(q, max_results=3))
                for r in results:
                    img_url = r.get("image")
                    if img_url and img_url not in seen:
                        seen.add(img_url)
                        urls.append(img_url)
        except Exception as e:
            print(f"Error querying DuckDuckGo Image Search for '{q}': {e}")
            
    if not urls:
        print("DuckDuckGo search returned empty or was blocked. Using picsum.photos fallback urls.")
        for i, q in enumerate(queries[:3]):
            h = hashlib.md5(q.encode('utf-8')).hexdigest()[:8]
            urls.append(f"https://picsum.photos/seed/{h}_{i}/512/512")
            
    return urls

def download_and_verify_images(urls: List[str]) -> Tuple[List[str], List[str]]:
    os.makedirs("/home/nicolas/vllm-server/web_view/reference_images", exist_ok=True)
    
    local_paths = []
    web_urls = []
    
    for url in urls:
        if len(local_paths) >= 3:
            break
        try:
            r = requests.get(url, timeout=5)
            if r.status_code == 200:
                img_data = r.content
                img = Image.open(io.BytesIO(img_data))
                img.verify()
                
                img = Image.open(io.BytesIO(img_data))
                if img.mode != "RGB":
                    img = img.convert("RGB")
                
                filename = f"ref_{uuid.uuid4().hex}.jpg"
                local_path = os.path.join("/home/nicolas/vllm-server/web_view/reference_images", filename)
                img.save(local_path, "JPEG")
                
                local_paths.append(local_path)
                web_urls.append(f"/reference_images/{filename}")
                print(f"Downloaded and verified reference: {url} -> {local_path}")
        except Exception as e:
            print(f"Error downloading/verifying {url}: {e}")
            
    return local_paths, web_urls

def load_ip_adapter_if_needed():
    global pipe, ip_adapter_loaded
    if pipe is None:
        return
    if not ip_adapter_loaded:
        try:
            print("Loading IP-Adapter weights...")
            pipe.load_ip_adapter(
                "h94/IP-Adapter",
                subfolder="sdxl_models",
                weight_name="ip-adapter_sdxl.safetensors"
            )
            ip_adapter_loaded = True
            print("IP-Adapter loaded successfully!")
        except Exception as e:
            print(f"Error loading IP-Adapter: {e}")

def get_active_config() -> str:
    active_config_path = "/home/nicolas/vllm-server/active_config.json"
    try:
        if os.path.exists(active_config_path):
            with open(active_config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data.get("selected") or data.get("name") or "Single 27B Coder"
    except Exception as e:
        print(f"Error reading active config: {e}")
    return "Single 27B Coder"

def clear_reference_images_folder():
    folder = "/home/nicolas/vllm-server/web_view/reference_images"
    if os.path.exists(folder):
        print("Clearing old reference image files...")
        for filename in os.listdir(folder):
            file_path = os.path.join(folder, filename)
            try:
                if os.path.isfile(file_path) or os.path.islink(file_path):
                    os.unlink(file_path)
                elif os.path.isdir(file_path):
                    import shutil
                    shutil.rmtree(file_path)
            except Exception as e:
                print(f"Failed to delete {file_path}. Reason: {e}")

@app.post("/v1/images/generations", response_model=ImageGenerationResponse)
async def generate_image(request: ImageGenerationRequest):
    global pipe, ip_adapter_loaded
    if pipe is None:
        raise HTTPException(status_code=500, detail="Diffusion model not loaded")
    
    clear_reference_images_folder()
    
    try:
        width, height = 1024, 1024
        if request.size:
            parts = request.size.split("x")
            if len(parts) == 2:
                try:
                    width = int(parts[0])
                    height = int(parts[1])
                except ValueError:
                    pass
        
        # Reference images logic
        ref_image_urls = []
        search_queries = None
        ip_images = None
        use_ip = False
        
        active_config = get_active_config()
        if active_config == "Dual Text and Image":
            try:
                print("Starting reference image injection pipeline...")
                queries = generate_search_queries(request.prompt)
                search_queries = queries
                print(f"Generated search queries: {queries}")
                urls = get_ddg_image_urls(queries)
                print(f"Found search URLs: {urls}")
                local_paths, ref_image_urls = download_and_verify_images(urls)
                print(f"Verified reference images: {local_paths}")
                
                if local_paths:
                    load_ip_adapter_if_needed()
                    if ip_adapter_loaded:
                        pil_images = [Image.open(p) for p in local_paths]
                        ip_images = [pil_images]
                        pipe.set_ip_adapter_scale(0.6)
                        use_ip = True
                        print(f"IP-Adapter configured with {len(pil_images)} reference images.")
            except Exception as ref_err:
                print(f"Error in reference injection pipeline: {ref_err}")
        
        if ip_adapter_loaded and not use_ip:
            pipe.set_ip_adapter_scale(0.0)
            ip_images = Image.new("RGB", (224, 224), (0, 0, 0))
            
        pipe_kwargs = {
            "prompt": request.prompt,
            "negative_prompt": request.negative_prompt,
            "num_inference_steps": request.num_inference_steps,
            "guidance_scale": request.guidance_scale,
            "width": width,
            "height": height,
            "num_images_per_prompt": request.n or 1
        }
        
        if ip_adapter_loaded:
            pipe_kwargs["ip_adapter_image"] = ip_images

        # Run inference in bfloat16 & inference mode
        with torch.inference_mode():
            images = pipe(**pipe_kwargs).images
        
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
            data=data,
            reference_images=ref_image_urls if ref_image_urls else None,
            search_queries=search_queries if search_queries else None
        )
        
    except Exception as e:
        print(f"Error during generation: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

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
    parser = argparse.ArgumentParser(description="Stable Diffusion XL Serving API")
    parser.add_argument("--model", type=str, required=True, help="Path or HuggingFace ID of the model")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host address to bind to")
    parser.add_argument("--port", type=int, default=8002, help="Port to run the server on")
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
