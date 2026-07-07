import sys
sys.path.insert(0, "/data/home/202412012250/lga_mvp")
import torch
from model_interface import build_model
from lgnsp import compute_localization_jacobian

MODEL_PATH = "/data/home/202412012250/models/Qwen2.5-VL-7B-Instruct"

def mem(tag):
    a = torch.cuda.memory_allocated() / 1e9
    r = torch.cuda.memory_reserved() / 1e9
    print(f"[{tag}] allocated={a:.2f}GB reserved={r:.2f}GB", flush=True)

payload = torch.load("/data/home/202412012250/lga_mvp/_tmp_handoff.pt", weights_only=False)
trained_state = payload["state"]
anchors = payload["anchors"]

wrapper = build_model(MODEL_PATH, lora_rank=8, device="cuda")
mem("after build_model in CHILD process")
with torch.no_grad():
    fresh_state = dict(wrapper.model.named_parameters())
    for n, v in trained_state.items():
        fresh_state[n].copy_(v.to(fresh_state[n].device, fresh_state[n].dtype))

J = compute_localization_jacobian(wrapper, anchors)
mem("after jacobian in CHILD process")
print("OK", flush=True)
