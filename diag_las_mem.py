import sys
sys.path.insert(0, "/data/home/202412012250/lga_mvp")
import torch
from model_interface import build_model
from data_interface import build_task_stream
from lgnsp import compute_localization_jacobian

wrapper = build_model(
    "/data/home/202412012250/models/Qwen2.5-VL-7B-Instruct",
    lora_rank=8,
    device="cuda",
)
stream = build_task_stream(
    "/data/home/202412012250/data", protocol="domain",
    model_path="/data/home/202412012250/models/Qwen2.5-VL-7B-Instruct",
    batch_size=2,
)
pool = stream[0]["anchor_pool"]
print("pool size:", len(pool), flush=True)

def mem():
    return torch.cuda.memory_allocated() / 1e9, torch.cuda.memory_reserved() / 1e9

print("before loop: allocated=%.2fGB reserved=%.2fGB" % mem(), flush=True)
for i, sample in enumerate(pool[:40]):
    J = compute_localization_jacobian(wrapper, sample, max_anchor_samples=1)
    a, r = mem()
    print(f"iter {i}: allocated={a:.2f}GB reserved={r:.2f}GB J.norm={J.norm().item():.4f}", flush=True)
print("OK", flush=True)
