import sys, gc
sys.path.insert(0, "/data/home/202412012250/lga_mvp")
import torch
from model_interface import build_model, regression_loss
from data_interface import build_task_stream
from lgnsp import compute_localization_jacobian, top_localization_subspace, apply_lgnsp_projection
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
mem("after build_model")

stream = build_task_stream(
    "/data/home/202412012250/data", protocol="domain",
    model_path="/data/home/202412012250/models/Qwen2.5-VL-7B-Instruct",
    batch_size=2,
)
mem("after build_task_stream")

task = stream[0]
strategy_fn = STRATEGIES["high_jacobian_norm"]
anchors = strategy_fn(wrapper, task["anchor_pool"], 10)
mem("after LAS select (before cleanup)")
gc.collect()
torch.cuda.empty_cache()
mem("after LAS select (after cleanup)")

optimizer = torch.optim.AdamW(
    [p for p in wrapper.model.parameters() if p.requires_grad], lr=2e-5
)
wrapper.model.train()
loader = task["train_loader"]
step = 0
for epoch in range(3):
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        pred = wrapper.predict(batch)
        loss = regression_loss(pred, batch["target"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in wrapper.model.parameters() if p.requires_grad], max_norm=1.0
        )
        optimizer.step()
        step += 1
        if step % 50 == 0:
            mem(f"training step {step}")

mem("after training (before cleanup)")
del optimizer
gc.collect()
torch.cuda.empty_cache()
for p in wrapper.model.parameters():
    p.grad = None
wrapper.model.eval()
mem("after training (after cleanup)")

J = compute_localization_jacobian(wrapper, anchors)
mem("after final jacobian")
print("OK", flush=True)
