import sys
sys.path.insert(0, "/data/home/202412012250/lga_mvp")
import torch
from model_interface import build_model, regression_loss, box_accuracy
from data_interface import build_task_stream
from cl_utils import evaluate_task
from train import set_seed, train_one_task
from las import STRATEGIES

MODEL_PATH = "/data/home/202412012250/models/Qwen2.5-VL-7B-Instruct"
DATA_ROOT = "/data/home/202412012250/data"
SEED = 42


def run_naive():
    set_seed(SEED)
    wrapper = build_model(MODEL_PATH, lora_rank=8, device="cuda")
    stream = build_task_stream(DATA_ROOT, protocol="domain", model_path=MODEL_PATH, batch_size=2)
    task0 = stream[0]

    class Args:
        lr = 2e-5

    train_one_task(wrapper, task0["train_loader"], Args(), 3)
    acc = evaluate_task(
        wrapper.model,
        lambda model, batch: box_accuracy(wrapper.predict(batch), batch["target"]),
        task0["eval_loader"],
    )
    print(f"[naive] task0 acc = {acc:.4f}", flush=True)
    del wrapper
    torch.cuda.empty_cache()
    return acc


def run_lgnsp_task0():
    set_seed(SEED)
    wrapper = build_model(MODEL_PATH, lora_rank=8, device="cuda")
    stream = build_task_stream(DATA_ROOT, protocol="domain", model_path=MODEL_PATH, batch_size=2)
    task0 = stream[0]

    # Replicate train.py's lgnsp task_train_fn for task 0 EXACTLY, including
    # the LAS anchor-selection call that happens BEFORE the training loop --
    # this is the step under suspicion for silently consuming RNG state
    # differently from the naive path (no such step exists there).
    strategy_fn = STRATEGIES["high_jacobian_norm"]
    print("model.training before LAS:", wrapper.model.training, flush=True)
    anchors = strategy_fn(wrapper, task0["anchor_pool"], 10)
    print("model.training after LAS:", wrapper.model.training, flush=True)

    optimizer = torch.optim.AdamW(
        [p for p in wrapper.model.parameters() if p.requires_grad], lr=2e-5
    )
    wrapper.model.train()
    for _ in range(3):
        for batch in task0["train_loader"]:
            optimizer.zero_grad(set_to_none=True)
            pred = wrapper.predict(batch)
            loss = regression_loss(pred, batch["target"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in wrapper.model.parameters() if p.requires_grad], max_norm=1.0
            )
            optimizer.step()

    acc = evaluate_task(
        wrapper.model,
        lambda model, batch: box_accuracy(wrapper.predict(batch), batch["target"]),
        task0["eval_loader"],
    )
    print(f"[lgnsp] task0 acc = {acc:.4f}", flush=True)
    del wrapper
    torch.cuda.empty_cache()
    return acc


acc_naive = run_naive()
acc_lgnsp = run_lgnsp_task0()
print("MATCH:" if abs(acc_naive - acc_lgnsp) < 1e-9 else "MISMATCH:", acc_naive, acc_lgnsp, flush=True)
print("OK", flush=True)
