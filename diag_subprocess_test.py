import sys, gc, os
sys.path.insert(0, "/data/home/202412012250/lga_mvp")
import torch
from model_interface import build_model, regression_loss
from data_interface import build_task_stream
from las import STRATEGIES

MODEL_PATH = "/data/home/202412012250/models/Qwen2.5-VL-7B-Instruct"


def mem(tag):
    a = torch.cuda.memory_allocated() / 1e9
    r = torch.cuda.memory_reserved() / 1e9
    print(f"[{tag}] allocated={a:.2f}GB reserved={r:.2f}GB", flush=True)


wrapper = build_model(MODEL_PATH, lora_rank=8, device="cuda")
stream = build_task_stream("/data/home/202412012250/data", protocol="domain", model_path=MODEL_PATH, batch_size=2)
task = stream[0]

strategy_fn = STRATEGIES["high_jacobian_norm"]
anchors = strategy_fn(wrapper, task["anchor_pool"], 10)
gc.collect()
torch.cuda.empty_cache()

optimizer = torch.optim.AdamW([p for p in wrapper.model.parameters() if p.requires_grad], lr=2e-5)
wrapper.model.train()
loader = task["train_loader"]
for epoch in range(3):
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        pred = wrapper.predict(batch)
        loss = regression_loss(pred, batch["target"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in wrapper.model.parameters() if p.requires_grad], max_norm=1.0)
        optimizer.step()
mem("after training")

trained_state = {n: p.detach().cpu().clone() for n, p in wrapper.model.named_parameters() if p.requires_grad}
torch.save({"state": trained_state, "anchors": anchors}, "/data/home/202412012250/lga_mvp/_tmp_handoff.pt")
print("saved handoff file, parent process done", flush=True)
print("OK", flush=True)
