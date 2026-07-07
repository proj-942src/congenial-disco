import sys
sys.path.insert(0, "/data/home/202412012250/lga_mvp")
import torch
from model_interface import build_model, regression_loss, box_accuracy
from data_interface import build_task_stream
from cl_utils import evaluate_task
from train import set_seed, train_one_task

MODEL_PATH = "/data/home/202412012250/models/Qwen2.5-VL-7B-Instruct"
DATA_ROOT = "/data/home/202412012250/data"
SEED = 42


class Args:
    lr = 2e-5
    epochs_per_task = 3
    batch_size = 2


def run_task0_only(label):
    set_seed(SEED)
    wrapper = build_model(MODEL_PATH, lora_rank=8, device="cuda")
    stream = build_task_stream(DATA_ROOT, protocol="domain", model_path=MODEL_PATH, batch_size=2)
    task0 = stream[0]
    train_one_task(wrapper, task0["train_loader"], Args(), Args.epochs_per_task)
    acc = evaluate_task(
        wrapper.model,
        lambda model, batch: box_accuracy(wrapper.predict(batch), batch["target"]),
        task0["eval_loader"],
    )
    print(f"[{label}] task0 acc = {acc:.4f}", flush=True)
    del wrapper
    torch.cuda.empty_cache()
    return acc


acc_a = run_task0_only("run_A (naive path)")
acc_b = run_task0_only("run_B (naive path, same seed, second time)")
print("MATCH:" if abs(acc_a - acc_b) < 1e-9 else "MISMATCH:", acc_a, acc_b, flush=True)
print("OK", flush=True)
