import sys, gc
sys.path.insert(0, "/data/home/202412012250/lga_mvp")
import torch
from model_interface import build_model, regression_loss
from data_interface import build_task_stream
from lgnsp import compute_localization_jacobian
from las import STRATEGIES


def mem(tag):
    a = torch.cuda.memory_allocated() / 1e9
    r = torch.cuda.memory_reserved() / 1e9
    print(f"[{tag}] allocated={a:.2f}GB reserved={r:.2f}GB", flush=True)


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
task = stream[0]

pool_shapes = [s["pixel_values"].shape[0] for s in task["anchor_pool"]]
print("pool pixel_values patch-count: min=%d max=%d mean=%.1f" % (
    min(pool_shapes), max(pool_shapes), sum(pool_shapes) / len(pool_shapes)), flush=True)

strategy_fn = STRATEGIES["high_jacobian_norm"]
anchors = strategy_fn(wrapper, task["anchor_pool"], 10)
gc.collect()
torch.cuda.empty_cache()

anchor_shapes = [a["pixel_values"].shape[0] for a in anchors]
print("selected anchors patch-counts:", anchor_shapes, flush=True)

mem("baseline before per-anchor test")
for i, a in enumerate(anchors):
    try:
        J = compute_localization_jacobian(wrapper, a, max_anchor_samples=1)
        mem(f"anchor {i} (patches={a['pixel_values'].shape[0]}) OK")
    except torch.OutOfMemoryError as e:
        print(f"anchor {i} (patches={a['pixel_values'].shape[0]}) OOM: {e}", flush=True)
        torch.cuda.empty_cache()
        break
print("OK", flush=True)
