import sys
sys.path.insert(0, "/data/home/202412012250/lga_mvp")
import torch
from model_interface import build_model, regression_loss, box_accuracy
from data_interface import build_task_stream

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
loader = stream[0]["train_loader"]

optimizer = torch.optim.AdamW(
    [p for p in wrapper.model.parameters() if p.requires_grad], lr=1e-4
)
wrapper.model.train()

n_trainable = sum(p.numel() for p in wrapper.model.parameters() if p.requires_grad)
print("n_trainable params:", n_trainable, flush=True)

step = 0
for batch in loader:
    optimizer.zero_grad(set_to_none=True)
    pred = wrapper.predict(batch)
    loss = regression_loss(pred, batch["target"])
    loss.backward()
    gnorm = sum(
        p.grad.norm().item() ** 2
        for p in wrapper.model.parameters() if p.requires_grad and p.grad is not None
    ) ** 0.5
    optimizer.step()
    print(
        f"step {step} loss={loss.item():.5f} grad_norm={gnorm:.6f} "
        f"pred0={pred[0].detach().float().cpu().tolist()} "
        f"target0={batch['target'][0].detach().float().cpu().tolist()}",
        flush=True,
    )
    step += 1
    if step >= 20:
        break
