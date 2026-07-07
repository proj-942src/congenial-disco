import sys, time
sys.path.insert(0, "/data/home/202412012250/lga_mvp")
import torch
from model_interface import build_model
from data_interface import build_task_stream
from lgnsp import compute_localization_jacobian, top_localization_subspace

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
anchor = stream[0]["anchor_pool"][0]
print("anchor keys/shapes:", {k: (v.shape if torch.is_tensor(v) else type(v)) for k, v in anchor.items()}, flush=True)

t0 = time.time()
J = compute_localization_jacobian(wrapper, anchor, max_anchor_samples=1)
print("jacobian shape:", J.shape, "time:", time.time() - t0, flush=True)

subspace = top_localization_subspace(J, rank=4)
print("subspace shape:", subspace.shape, flush=True)
print("OK", flush=True)
