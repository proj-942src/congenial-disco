import sys
sys.path.insert(0, "/data/home/202412012250/lga_mvp")
import torch
from model_interface import build_model, D_OUT

MODEL_PATH = "/data/home/202412012250/models/Qwen2.5-VL-7B-Instruct"


def mem(tag):
    a = torch.cuda.memory_allocated() / 1e9
    r = torch.cuda.memory_reserved() / 1e9
    print(f"[{tag}] allocated={a:.2f}GB reserved={r:.2f}GB", flush=True)


payload = torch.load("/data/home/202412012250/lga_mvp/_tmp_handoff.pt", weights_only=False)
trained_state = payload["state"]
anchors = payload["anchors"]

wrapper = build_model(MODEL_PATH, lora_rank=8, device="cuda")
mem("after build_model (untrained weights)")

with torch.no_grad():
    fresh_state = dict(wrapper.model.named_parameters())
    for n, v in trained_state.items():
        fresh_state[n].copy_(v.to(fresh_state[n].device, fresh_state[n].dtype))
print("loaded TRAINED weights (no jacrev/vmap used at all in this script)", flush=True)

lora_params = list(wrapper.lora_named_parameters().values())
anchor = anchors[0]

rows = []
for o in range(D_OUT):
    wrapper.model.zero_grad(set_to_none=True)
    pred = wrapper.predict(anchor)  # re-forward each time; backward() frees the graph
    pred.reshape(-1)[o].backward(retain_graph=False)
    row = torch.cat([
        (p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros_like(p).reshape(-1))
        for p in lora_params
    ])
    rows.append(row)
    mem(f"after manual backward output {o}")

J = torch.stack(rows, dim=0)
print("J shape:", J.shape, flush=True)
print("OK", flush=True)
