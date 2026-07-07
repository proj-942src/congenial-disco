import sys, gc
sys.path.insert(0, "/data/home/202412012250/lga_mvp")
import torch
from model_interface import build_model, regression_loss
from data_interface import build_task_stream
from lgnsp import compute_localization_jacobian
from las import STRATEGIES

MODEL_PATH = "/data/home/202412012250/models/Qwen2.5-VL-7B-Instruct"


def mem(tag):
    a = torch.cuda.memory_allocated() / 1e9
    r = torch.cuda.memory_reserved() / 1e9
    print(f"[{tag}] allocated={a:.2f}GB reserved={r:.2f}GB", flush=True)


wrapper = build_model(MODEL_PATH, lora_rank=8, device="cuda")
mem("after build_model")

stream = build_task_stream(MODEL_PATH, protocol="domain", model_path=MODEL_PATH, batch_size=2) if False else None
stream = build_task_stream("/data/home/202412012250/data", protocol="domain", model_path=MODEL_PATH, batch_size=2)
task = stream[0]

strategy_fn = STRATEGIES["high_jacobian_norm"]
anchors = strategy_fn(wrapper, task["anchor_pool"], 10)
gc.collect()
torch.cuda.empty_cache()

optimizer = torch.optim.AdamW([p for p in wrapper.model.parameters() if p.requires_grad], lr=2e-5)
wrapper.model.train()
loader = task["train_loader"]
step = 0
for epoch in range(3):
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        pred = wrapper.predict(batch)
        loss = regression_loss(pred, batch["target"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in wrapper.model.parameters() if p.requires_grad], max_norm=1.0)
        optimizer.step()
        step += 1
mem("after training")

# Save just the trainable (LoRA + head) state to CPU.
trained_state = {
    n: p.detach().cpu().clone()
    for n, p in wrapper.model.named_parameters()
    if p.requires_grad
}
print("saved", len(trained_state), "trained tensors", flush=True)

del optimizer, wrapper
gc.collect()
torch.cuda.empty_cache()
mem("after deleting old wrapper")

fresh_wrapper = build_model(MODEL_PATH, lora_rank=8, device="cuda")
mem("after building fresh wrapper")

with torch.no_grad():
    fresh_state = dict(fresh_wrapper.model.named_parameters())
    for n, v in trained_state.items():
        fresh_state[n].copy_(v.to(fresh_state[n].device, fresh_state[n].dtype))
print("loaded trained weights into fresh wrapper", flush=True)

J = compute_localization_jacobian(fresh_wrapper, anchors)
mem("after jacobian on FRESH wrapper")
print("OK", flush=True)
