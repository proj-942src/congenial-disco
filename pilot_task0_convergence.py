"""
pilot_task0_convergence.py -- Step 1 of the dual-head validation ladder:
train task 0 (mobile, FULL data, not the 120-example pilot subset) with the
joint decode+regression loss to convergence, evaluating the token-decode
click-accuracy every 2 epochs, to find its ceiling before committing to a
full continual-learning rewrite of train.py.

Single domain, no CL machinery -- cheapest possible probe.
"""
import re
import sys

sys.path.insert(0, "/data/home/202412012250/lga_mvp")

import torch

from model_interface import build_model, regression_loss, box_accuracy
from data_interface import (
    _load_v2_domain_items, _split_train_test, _get_processor,
    _ensure_v2_images_extracted, _bbox_to_cxcywh,
)
from PIL import Image

MODEL_PATH = "/data/home/202412012250/models/Qwen2.5-VL-7B-Instruct"
DATA_ROOT = "/data/home/202412012250/data"
LAMBDA_REG = 0.1
TOTAL_EPOCHS = 10
EVAL_EVERY = 2

PROMPT = "Locate the UI element for the instruction and output its bounding box.\nInstruction: {instruction}"
BOX_RE = re.compile(r"<\|box_start\|>\((\d+),(\d+)\),\((\d+),(\d+)\)<\|box_end\|>")


def build_grounding_text(instruction: str, bbox_xywh, W: int, H: int) -> str:
    x, y, w, h = bbox_xywh
    x1, y1, x2, y2 = x, y, x + w, y + h
    qx1, qy1 = round(x1 / W * 1000), round(y1 / H * 1000)
    qx2, qy2 = round(x2 / W * 1000), round(y2 / H * 1000)
    return (
        f"<|object_ref_start|>{instruction}<|object_ref_end|>"
        f"<|box_start|>({qx1},{qy1}),({qx2},{qy2})<|box_end|>"
    )


def parse_box_1000(text: str):
    m = BOX_RE.search(text)
    if not m:
        return None
    qx1, qy1, qx2, qy2 = (int(v) for v in m.groups())
    return qx1 / 1000, qy1 / 1000, qx2 / 1000, qy2 / 1000


def point_in_box_acc(pred_xyxy_norm, target_xywh_px, W, H):
    if pred_xyxy_norm is None:
        return 0.0
    px = (pred_xyxy_norm[0] + pred_xyxy_norm[2]) / 2
    py = (pred_xyxy_norm[1] + pred_xyxy_norm[3]) / 2
    x, y, w, h = target_xywh_px
    x, y, w, h = x / W, y / H, w / W, h / H
    return float(x <= px <= x + w and y <= py <= y + h)


def main():
    print("loading model...", flush=True)
    wrapper = build_model(MODEL_PATH, lora_rank=8, device="cuda")
    for p in wrapper.model.head.parameters():
        p.requires_grad_(True)

    processor = _get_processor(MODEL_PATH)
    images_dir = _ensure_v2_images_extracted(f"{DATA_ROOT}/ScreenSpot-v2")
    items = _load_v2_domain_items(f"{DATA_ROOT}/ScreenSpot-v2", "mobile")
    train_items, test_items = _split_train_test(items)
    print(f"FULL data: train={len(train_items)} test={len(test_items)}", flush=True)

    lora_params = [p for n, p in wrapper.model.named_parameters() if p.requires_grad and "lora_" in n]
    head_params = list(wrapper.model.head.parameters())
    optimizer = torch.optim.AdamW([
        {"params": lora_params, "lr": 2e-5},
        {"params": head_params, "lr": 4e-6},
    ])

    def make_example(item):
        image = Image.open(item["image_path"]).convert("RGB")
        W, H = image.size
        prompt = PROMPT.format(instruction=item["instruction"])
        response_text = build_grounding_text(item["instruction"], item["bbox"], W, H)
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        full_text = prompt_text + response_text + processor.tokenizer.eos_token

        enc_full = processor(text=full_text, images=image, return_tensors="pt")
        enc_prompt = processor(text=prompt_text, images=image, return_tensors="pt")
        prompt_len = enc_prompt["input_ids"].shape[1]

        labels = enc_full["input_ids"].clone()
        labels[:, :prompt_len] = -100

        cx, cy, bw, bh = _bbox_to_cxcywh(item["bbox"], "xywh", W, H)
        target = torch.tensor([[cx, cy, bw, bh]], dtype=torch.float32)

        out = {k: v for k, v in enc_full.items()}
        out["labels"] = labels
        out["target"] = target
        return out

    print(f"building {len(train_items)} train examples...", flush=True)
    train_examples = [make_example(it) for it in train_items]
    print("done building train examples", flush=True)

    def run_eval():
        wrapper.model.eval()
        decode_correct, reg_correct, total = 0, 0, 0
        with torch.no_grad():
            for it in test_items:
                image = Image.open(it["image_path"]).convert("RGB")
                W, H = image.size
                prompt = PROMPT.format(instruction=it["instruction"])
                messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
                prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                enc = processor(text=prompt_text, images=image, return_tensors="pt")
                enc = {k: v.to("cuda") if torch.is_tensor(v) else v for k, v in enc.items()}

                gen_ids = wrapper.model.backbone.generate(
                    input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                    pixel_values=enc["pixel_values"], image_grid_thw=enc.get("image_grid_thw"),
                    max_new_tokens=40, do_sample=False,
                )
                gen_text = processor.tokenizer.decode(gen_ids[0][enc["input_ids"].shape[1]:], skip_special_tokens=False)
                pred_box = parse_box_1000(gen_text)
                decode_correct += point_in_box_acc(pred_box, it["bbox"], W, H)

                out = wrapper.model.backbone(
                    input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                    pixel_values=enc["pixel_values"], image_grid_thw=enc.get("image_grid_thw"),
                    output_hidden_states=True, return_dict=True, use_cache=False,
                )
                last_hidden = out.hidden_states[-1]
                seq_lens = enc["attention_mask"].sum(dim=1) - 1
                pooled = last_hidden[torch.arange(last_hidden.shape[0]), seq_lens]
                pred_reg = wrapper.model.head(pooled).float()
                cx, cy, bw, bh = _bbox_to_cxcywh(it["bbox"], "xywh", W, H)
                target = torch.tensor([[cx, cy, bw, bh]], device="cuda")
                c, n_ = box_accuracy(pred_reg, target)
                reg_correct += c
                total += 1
        wrapper.model.train()
        return decode_correct / total, reg_correct / total, total

    print("training (decode loss + regression loss) to convergence...", flush=True)
    for epoch in range(TOTAL_EPOCHS):
        wrapper.model.train()
        loss_decode_sum, loss_reg_sum, n = 0.0, 0.0, 0
        for ex in train_examples:
            batch = {k: v.to("cuda") if torch.is_tensor(v) else v for k, v in ex.items()}
            optimizer.zero_grad(set_to_none=True)

            out = wrapper.model.backbone(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                pixel_values=batch["pixel_values"],
                image_grid_thw=batch.get("image_grid_thw"),
                labels=batch["labels"],
                output_hidden_states=True,
                return_dict=True,
                use_cache=False,
            )
            l_decode = out.loss
            last_hidden = out.hidden_states[-1]
            seq_lens = batch["attention_mask"].sum(dim=1) - 1
            pooled = last_hidden[torch.arange(last_hidden.shape[0]), seq_lens]
            pred = wrapper.model.head(pooled).float()
            l_reg = regression_loss(pred, batch["target"])

            loss = l_decode + LAMBDA_REG * l_reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params + head_params, max_norm=1.0)
            optimizer.step()

            loss_decode_sum += l_decode.item()
            loss_reg_sum += l_reg.item()
            n += 1
        print(f"  epoch {epoch+1}/{TOTAL_EPOCHS}: avg_decode_loss={loss_decode_sum/n:.4f} "
              f"avg_reg_loss={loss_reg_sum/n:.4f}", flush=True)

        if (epoch + 1) % EVAL_EVERY == 0 or (epoch + 1) == TOTAL_EPOCHS:
            decode_acc, reg_acc, total = run_eval()
            print(f"    [EVAL after epoch {epoch+1}] token-decode acc={decode_acc:.4f} "
                  f"regression-head acc={reg_acc:.4f} (n={total})", flush=True)

    print("CONVERGENCE_PILOT_DONE", flush=True)


if __name__ == "__main__":
    main()
