"""ComfyUI の API でポーズ制御の比較画像を作る (src/prompts/01-image-model-bakeoff.md)。研究機で実行する。

jobs.json = [{"name", "ref" (input/ 内の PNG・無ければ null), "lllite", "strength", "end", "prompt", "negative", "seed"}, ...]
"""
import json
import sys
import time
import urllib.request

API = "http://127.0.0.1:8188"


def anima_graph(j):
    """Anima base v1.0 + ControlNet-LLLite の 1 枚分のグラフ。"""
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "anima-base-v1.0.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_06b_base.safetensors", "type": "stable_diffusion"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": j["prompt"]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": j["negative"]}},
        "6": {"class_type": "EmptyLatentImage", "inputs": {"width": j.get("w", 832), "height": j.get("h", 1216), "batch_size": 1}},
        "9": {"class_type": "KSampler", "inputs": {
            "model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0], "seed": j["seed"],
            "steps": 30, "cfg": 4.0, "sampler_name": "er_sde", "scheduler": "simple", "denoise": 1.0}},
        "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["3", 0]}},
        "11": {"class_type": "SaveImage", "inputs": {"images": ["10", 0], "filename_prefix": j["name"]}},
    }
    if j.get("ref"):
        g["7"] = {"class_type": "LoadImage", "inputs": {"image": j["ref"]}}
        g["8"] = {"class_type": "AnimaLLLiteApply_sdscripts", "inputs": {
            "model": ["1", 0], "image": ["7", 0], "lllite_name": j["lllite"], "strength": j["strength"],
            "start_percent": 0.0, "end_percent": j.get("end", 1.0), "preserve_wrapper": True}}
        g["9"]["inputs"]["model"] = ["8", 0]
    return g


def sdxl_graph(j):
    """Illustrious XL + SDXL ControlNet union (奥行き図) の 1 枚分のグラフ。"""
    g = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "Illustrious-XL-v0.1.safetensors"}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": j["prompt"]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": j["negative"]}},
        "6": {"class_type": "EmptyLatentImage", "inputs": {"width": j.get("w", 832), "height": j.get("h", 1216), "batch_size": 1}},
        "9": {"class_type": "KSampler", "inputs": {
            "model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0], "seed": j["seed"],
            "steps": 28, "cfg": 6.0, "sampler_name": "euler_ancestral", "scheduler": "normal", "denoise": 1.0}},
        "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["1", 2]}},
        "11": {"class_type": "SaveImage", "inputs": {"images": ["10", 0], "filename_prefix": j["name"]}},
    }
    if j.get("ref"):
        g["2"] = {"class_type": "ControlNetLoader", "inputs": {"control_net_name": "xinsir-union-sdxl-promax.safetensors"}}
        g["3"] = {"class_type": "SetUnionControlNetType", "inputs": {"control_net": ["2", 0], "type": "depth"}}
        g["7"] = {"class_type": "LoadImage", "inputs": {"image": j["ref"]}}
        g["8"] = {"class_type": "ControlNetApplyAdvanced", "inputs": {
            "positive": ["4", 0], "negative": ["5", 0], "control_net": ["3", 0], "image": ["7", 0], "vae": ["1", 2],
            "strength": j["strength"], "start_percent": 0.0, "end_percent": j.get("end", 1.0)}}
        g["9"]["inputs"].update(positive=["8", 0], negative=["8", 1])
    return g


def call(path, body=None):
    req = urllib.request.Request(API + path, json.dumps(body).encode() if body else None, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def main():
    with open(sys.argv[1], encoding="utf-8") as f:
        jobs = json.load(f)
    for j in jobs:
        t0 = time.time()
        pid = call("/prompt", {"prompt": (sdxl_graph if j.get("model") == "S" else anima_graph)(j)})["prompt_id"]
        while pid not in (h := call(f"/history/{pid}")):
            time.sleep(0.5)
        st = h[pid]["status"]["status_str"]
        print(f"{j['name']} {st} {time.time() - t0:.1f}s", flush=True)
        if st != "success":
            print(json.dumps(h[pid]["status"]["messages"][-1], ensure_ascii=False)[:1500])


if __name__ == "__main__":
    main()
