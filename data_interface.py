"""
data_interface.py — ScreenSpot loading + task-stream construction.

>>> VERIFIED against the actually-downloaded data on the training server
    (2026-07-01) — see notes below. This replaces the earlier best-guess
    version, whose bbox convention and stage-split assumptions did not
    match the real files. <<<

Confirmed bbox conventions (checked by plugging real samples' bbox against
their real image dimensions — an [x1,y1,x2,y2] box with x2<x1 is impossible,
which is how the wrong guess in the previous version was caught):
  - ScreenSpot-v2 per-domain JSON (screenspot_{mobile,desktop,web}_v2.json):
      bbox is PIXEL [x, y, w, h]. Images are in screenspotv2_image.zip.
  - ScreenSpot-Pro (annotations/*.json + images/<app>/*.png):
      bbox is PIXEL [x1, y1, x2, y2] (matches GUI-AiF's own
      screenspotpro_test.py, which also reads it as bbox_xyxy).

Protocol design (see project decision log, 2026-07-01): the GUI-AiF paper
(arXiv 2601.20732) trains on its own external corpora (Widget Captioning for
mobile, ShowUI-web for desktop/web, ShowUI-web+OmniACT for the resolution
sequence) and only ever *evaluates* on ScreenSpot-v1/v2/Pro. Downloading and
wiring up those training corpora is out of scope for this single-GPU,
supervised-only MVP. Instead:

  - domain-in-flux: stage order Mobile -> Desktop -> Web (matches the
    paper's Table 1 / Sec 4.1 "M.->D.->W.", NOT "Mobile->Web->Desktop" as an
    earlier draft of the guide assumed), using ScreenSpot-v2's own
    screenspot_{mobile,desktop,web}_v2.json directly. Since these files are
    themselves a test-only benchmark (no train split shipped), each stage's
    items are split 80/20 into train/test with a fixed seed.
  - resolution-in-flux: stage 1 ("normal") = ScreenSpot-v2 desktop+web
    combined; stage 2 ("high") = ScreenSpot-Pro (all 6 categories). Same
    80/20 train/test split per stage.

This is a deliberate MVP simplification, not a literal reproduction of
GUI-AiF's training pipeline -- E0's "match paper numbers within 2%" check
therefore compares against the paper's SFT-sequential baseline (SeeClick
row in Table 2) as a sanity reference point, not an exact target.
"""

import json
import os
import random
import re
import zipfile
from typing import Dict, List

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

LOSS_TARGET_KEY = "target"

_BOX_RE = re.compile(r"<\|box_start\|>\((\d+),(\d+)\),\((\d+),(\d+)\)<\|box_end\|>")


def build_grounding_text(instruction: str, bbox_xywh, W: int, H: int) -> str:
    """Qwen2-VL/2.5-VL native grounding format: coords on a 0-1000 integer scale.
    Used as the decode-loss label text for the dual-head (decode + regression)
    training scheme -- see model_interface.py's GroundingModel.forward_decode."""
    x, y, w, h = bbox_xywh
    x1, y1, x2, y2 = x, y, x + w, y + h
    qx1, qy1 = round(x1 / W * 1000), round(y1 / H * 1000)
    qx2, qy2 = round(x2 / W * 1000), round(y2 / H * 1000)
    return (
        f"<|object_ref_start|>{instruction}<|object_ref_end|>"
        f"<|box_start|>({qx1},{qy1}),({qx2},{qy2})<|box_end|>"
    )


def parse_box_1000(text: str):
    m = _BOX_RE.search(text)
    if not m:
        return None
    qx1, qy1, qx2, qy2 = (int(v) for v in m.groups())
    return qx1 / 1000, qy1 / 1000, qx2 / 1000, qy2 / 1000  # normalized [0,1] xyxy


def point_in_box_acc(pred_xyxy_norm, target_xywh_px, W, H) -> float:
    """Standard ScreenSpot-style click accuracy: 1 if the predicted box's
    center lies inside the GT box, else 0. This is the primary forgetting
    metric for the token-decode path; distinct from model_interface.py's
    box_accuracy(), a fixed-radius metric used for the regression-head probe
    that LG-NSP's Jacobian is computed against."""
    if pred_xyxy_norm is None:
        return 0.0
    px = (pred_xyxy_norm[0] + pred_xyxy_norm[2]) / 2
    py = (pred_xyxy_norm[1] + pred_xyxy_norm[3]) / 2
    x, y, w, h = target_xywh_px
    x, y, w, h = x / W, y / H, w / W, h / H
    return float(x <= px <= x + w and y <= py <= y + h)


_PROCESSOR = None  # lazily initialized, shared across datasets to avoid reloading

_V2_DOMAIN_FILES = {
    "mobile": "screenspot_mobile_v2.json",
    "desktop": "screenspot_desktop_v2.json",
    "web": "screenspot_web_v2.json",
}


def _get_processor(model_path: str):
    global _PROCESSOR
    if _PROCESSOR is None:
        from transformers import AutoProcessor
        # Cap resolution: unrestricted Qwen2.5-VL preprocessing turns a
        # 2560x1440 ScreenSpot screenshot into ~6700 patches, which made a
        # single training step take several seconds even at batch_size=1.
        # These are the commonly-used Qwen2-VL/2.5-VL LoRA finetuning
        # defaults (512-768 * 28 * 28 px) that keep grounding elements
        # legible while cutting patch count substantially.
        _PROCESSOR = AutoProcessor.from_pretrained(
            model_path, min_pixels=256 * 28 * 28, max_pixels=512 * 28 * 28
        )
    return _PROCESSOR


def _ensure_v2_images_extracted(screenspot_v2_root: str) -> str:
    """screenspotv2_image.zip -> {screenspot_v2_root}/images/*.png, done once."""
    images_dir = os.path.join(screenspot_v2_root, "images")
    if os.path.isdir(images_dir) and os.listdir(images_dir):
        return images_dir
    zip_path = os.path.join(screenspot_v2_root, "screenspotv2_image.zip")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(screenspot_v2_root)
    extracted = os.path.join(screenspot_v2_root, "screenspotv2_image")
    if os.path.isdir(extracted):
        os.rename(extracted, images_dir)
    return images_dir


def _load_v2_domain_items(screenspot_v2_root: str, domain: str, data_source: str = None) -> List[Dict]:
    images_dir = _ensure_v2_images_extracted(screenspot_v2_root)
    with open(os.path.join(screenspot_v2_root, _V2_DOMAIN_FILES[domain])) as f:
        raw = json.load(f)
    if data_source is not None:
        # ScreenSpot-v2's own per-item "data_source" field (e.g. ios/android/shop
        # under mobile; windows/macos/shop under desktop; gitlab/shop/forum/tool
        # under web) -- used by the domain_fine protocol to build a longer,
        # finer-grained task sequence than the 3-stage domain protocol allows.
        raw = [x for x in raw if x.get("data_source") == data_source]
    return [
        {
            "image_path": os.path.join(images_dir, x["img_filename"]),
            "instruction": x["instruction"],
            "bbox": x["bbox"],
            "bbox_format": "xywh",
        }
        for x in raw
    ]


def _load_pro_items(screenspot_pro_root: str) -> List[Dict]:
    ann_dir = os.path.join(screenspot_pro_root, "annotations")
    images_dir = os.path.join(screenspot_pro_root, "images")
    items = []
    n_missing = 0
    for fname in sorted(os.listdir(ann_dir)):
        if not fname.endswith(".json"):
            continue
        with open(os.path.join(ann_dir, fname)) as f:
            raw = json.load(f)
        for x in raw:
            image_path = os.path.join(images_dir, x["img_filename"])
            # The annotations cover 26 app categories but the mirrored
            # images/ directory we downloaded only has 16 of them -- skip
            # entries whose image never made it down rather than crashing
            # the whole run over a handful of missing app categories.
            if not os.path.isfile(image_path):
                n_missing += 1
                continue
            items.append({
                "image_path": image_path,
                "instruction": x["instruction"],
                "bbox": x["bbox"],
                "bbox_format": "xyxy",
            })
    if n_missing:
        print(f"[data_interface] ScreenSpot-Pro: skipped {n_missing} items with missing images "
              f"(kept {len(items)})", flush=True)
    return items


def _split_train_test(items: List[Dict], test_frac: float = 0.2, seed: int = 0):
    items = list(items)
    random.Random(seed).shuffle(items)
    n_test = max(1, int(len(items) * test_frac))
    return items[n_test:], items[:n_test]


def _bbox_to_cxcywh(bbox, bbox_format: str, W: int, H: int):
    if bbox_format == "xywh":
        x, y, w, h = bbox
        cx, cy, bw, bh = (x + w / 2.0) / W, (y + h / 2.0) / H, w / W, h / H
    elif bbox_format == "xyxy":
        x1, y1, x2, y2 = bbox
        cx, cy, bw, bh = (x1 + x2) / 2.0 / W, (y1 + y2) / 2.0 / H, (x2 - x1) / W, (y2 - y1) / H
    elif bbox_format == "norm_xyxy":
        x1, y1, x2, y2 = bbox
        cx, cy, bw, bh = (x1 + x2) / 2.0, (y1 + y2) / 2.0, (x2 - x1), (y2 - y1)
    else:
        raise ValueError(bbox_format)
    return cx, cy, bw, bh


_PROC_CACHE_DIR = None  # set once by build_task_stream, shared across every dataset this run
_LEAK_GUARD_CHECKED = False  # set True after the first fresh (cache-miss) __getitem__ call passes
                              # the prompt/decode-sequence consistency check below


class ScreenSpotTaskDataset(Dataset):
    def __init__(self, items: List[Dict], model_path: str, prompt_template: str = None):
        self.items = items
        self.model_path = model_path
        self.prompt_template = prompt_template or (
            "Locate the UI element for the instruction and output its bounding box.\n"
            "Instruction: {instruction}"
        )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]

        # Disk cache for the expensive part (PIL decode + Qwen2.5-VL
        # resize/patchify/tokenize via AutoProcessor): the (image_path,
        # instruction, prompt_template) triple, and therefore the processor
        # output, is identical across every method/seed/anchor_k run over
        # the same protocol (the train/test split is seeded independently of
        # --seed -- see _split_train_test's hardcoded seed=0), so this only
        # needs to be computed once, ever, rather than once per launched
        # process.
        # NB: _get_processor() must run before the cache-key hash below --
        # it lazily initializes the module-level _PROCESSOR singleton that
        # the hash reads image_processor.size from; calling it here first
        # (instead of after the cache check, as an earlier version of this
        # method did) avoids an AttributeError on the very first __getitem__
        # call of a fresh process (_PROCESSOR still None at that point).
        processor = _get_processor(self.model_path)

        cache_key = None
        if _PROC_CACHE_DIR is not None:
            import hashlib
            h = hashlib.sha1(
                f"{item['image_path']}|{item['instruction']}|{self.prompt_template}|"
                f"size={processor.image_processor.size}|v3-decode-no-leak".encode()
            ).hexdigest()
            cache_key = os.path.join(_PROC_CACHE_DIR, h + ".pt")
            if os.path.isfile(cache_key):
                return torch.load(cache_key, weights_only=False)

        image = Image.open(item["image_path"]).convert("RGB")
        W, H = image.size
        cx, cy, bw, bh = _bbox_to_cxcywh(item["bbox"], item["bbox_format"], W, H)
        target = torch.tensor([cx, cy, bw, bh], dtype=torch.float32)

        prompt = self.prompt_template.format(instruction=item["instruction"])
        # Qwen2.5-VL needs the vision placeholder tokens
        # (<|vision_start|><|image_pad|><|vision_end|>) actually present in
        # input_ids -- the raw prompt string alone has none, which is what
        # caused "Image features and image tokens do not match, tokens: 0".
        # apply_chat_template inserts them; this mirrors how GUI-AiF's own
        # screenspotpro_test.py builds its prompt.
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        prompt_text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        # PROMPT-ONLY encoding: this is what the regression head pools from
        # (in both the classic single-head path and --dual_head), and it is
        # byte-identical to every previously-reported result's input_ids.
        # It must never include the response text: an earlier version of
        # this method built `input_ids` from prompt+response and only the
        # regression head's own last-token pooling silently started reading
        # the true box coordinates back out of its own input via
        # self-attention (the response tokens were fully visible to any
        # position after them) instead of predicting them -- verified by a
        # direct A/B run, where regression-only domain-protocol final_acc
        # jumped from ~0.14 to ~0.30+ purely from this change, with the
        # training-loss trajectory otherwise unchanged. Keeping this
        # encoding separate from the decode-loss encoding below is the fix.
        enc = processor(text=prompt_text, images=image, return_tensors="pt")
        prompt_len = enc["input_ids"].shape[1]

        # Decode-loss encoding: prompt + native Qwen grounding-format
        # response + eos, used ONLY for --dual_head's L_decode (a full
        # causal-LM forward over the whole sequence). Only the response span
        # is supervised (prompt tokens masked to -100). This is intentionally
        # a SEPARATE field (decode_input_ids/decode_attention_mask), not the
        # main input_ids/attention_mask above -- see model_interface.py's
        # forward_with_decode(), which pools the regression head at position
        # prompt_len-1 within this longer sequence (the last prompt token,
        # which causal attention guarantees has not seen the response that
        # follows it), rather than re-using this encoding for the head.
        response_text = build_grounding_text(item["instruction"], item["bbox"], W, H)
        full_text = prompt_text + response_text + processor.tokenizer.eos_token
        enc_full = processor(text=full_text, images=image, return_tensors="pt")
        labels = enc_full["input_ids"].clone()
        labels[:, :prompt_len] = -100

        # Only squeeze the batch-of-1 dim for per-token fields (input_ids /
        # attention_mask / mm_token_type_ids / labels). pixel_values has no
        # such dim (it's already flattened patches, shape (num_patches, dim)),
        # and image_grid_thw's leading dim is "number of images" (1 here), not
        # a batch dim -- squeezing it away breaks concatenation across a real
        # batch (see _collate: it must stay 2D (1,3) per item so cat gives
        # (batch,3), not a flat (batch*3,) tensor).
        no_squeeze = {"pixel_values", "image_grid_thw"}
        out = {k: (v if k in no_squeeze else v.squeeze(0)) for k, v in enc.items()}
        out["decode_input_ids"] = enc_full["input_ids"].squeeze(0)
        out["decode_attention_mask"] = enc_full["attention_mask"].squeeze(0)
        out["labels"] = labels.squeeze(0)
        out["prompt_len"] = torch.tensor(prompt_len, dtype=torch.long)
        out["target"] = target

        # One-time leak guard, first item only per process: this is exactly
        # the invariant whose silent violation caused the regression-head
        # data-leakage bug (see forward_with_decode's docstring in
        # model_interface.py) -- the prompt-only sequence must be a genuine
        # PREFIX of the decode sequence, and strictly shorter than it (i.e.
        # the response really was appended, not accidentally reused/omitted).
        # If this ever fails, the regression head's --dual_head pooling
        # position (prompt_len-1) would silently stop meaning "last prompt
        # token" and could again point past the answer.
        global _LEAK_GUARD_CHECKED
        if not _LEAK_GUARD_CHECKED:
            _LEAK_GUARD_CHECKED = True
            prompt_ids = out["input_ids"]
            decode_ids = out["decode_input_ids"]
            assert decode_ids.shape[0] > prompt_ids.shape[0], (
                f"decode sequence ({decode_ids.shape[0]} tokens) is not longer than "
                f"the prompt-only sequence ({prompt_ids.shape[0]} tokens) -- the "
                f"grounding response was not appended; --dual_head training would "
                f"see no response to learn or leak."
            )
            assert torch.equal(decode_ids[:prompt_len], prompt_ids), (
                "decode_input_ids[:prompt_len] != input_ids -- the prompt-only and "
                "decode encodings diverged, so prompt_len-1 no longer points at the "
                "genuine last-prompt-token position. Do not silently continue: this "
                "invalidates the no-leak guarantee documented in "
                "model_interface.py's forward_with_decode()."
            )
            print(f"[data_interface] leak guard OK: prompt_len={prompt_len}, "
                  f"decode_len={decode_ids.shape[0]} (response contributes "
                  f"{decode_ids.shape[0] - prompt_len} tokens, prefix matches)", flush=True)

        if cache_key is not None:
            tmp_path = cache_key + f".tmp{os.getpid()}"
            torch.save(out, tmp_path)
            os.replace(tmp_path, cache_key)  # atomic, safe under concurrent worker writes

        return out


class ScreenSpotGenDataset(Dataset):
    """Prompt-only counterpart to ScreenSpotTaskDataset, for --dual_head's
    generate()-based evaluation: no response/labels baked into input_ids
    (the model must generate that itself), and the raw bbox/W/H are carried
    alongside so the caller can score the parsed prediction with
    point_in_box_acc(). Not cached (eval-set sized, generate() dominates the
    per-example cost far more than the encode step this would save)."""

    def __init__(self, items: List[Dict], model_path: str, prompt_template: str = None):
        self.items = items
        self.model_path = model_path
        self.prompt_template = prompt_template or (
            "Locate the UI element for the instruction and output its bounding box.\n"
            "Instruction: {instruction}"
        )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        image = Image.open(item["image_path"]).convert("RGB")
        W, H = image.size
        processor = _get_processor(self.model_path)
        prompt = self.prompt_template.format(instruction=item["instruction"])
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = processor(text=prompt_text, images=image, return_tensors="pt")
        # Unlike ScreenSpotTaskDataset, do NOT squeeze the batch-of-1 dim here:
        # this dataset's DataLoader uses collate_fn=lambda x: x[0] (no
        # restacking), so whatever shape __getitem__ returns is exactly what
        # generate_box()/model.generate() sees -- it needs the native
        # (1, seq_len) / (1, 3) shapes the processor already produces.
        out = dict(enc)
        out["bbox"] = item["bbox"]
        out["W"] = W
        out["H"] = H
        return out


def build_task_stream(
    data_root: str,
    protocol: str,
    model_path: str = "Qwen/Qwen2.5-VL-7B-Instruct",
    batch_size: int = 4,
) -> List[Dict]:
    """
    data_root is expected to contain the two dataset folders as downloaded:
        {data_root}/ScreenSpot-v2/screenspot_{mobile,desktop,web}_v2.json (+ image zip)
        {data_root}/ScreenSpot-Pro/annotations/*.json, images/<app>/*.png

    domain-in-flux stages: mobile -> desktop -> web (ScreenSpot-v2 only)
    resolution-in-flux stages: normal (v2 desktop+web) -> high (ScreenSpot-Pro)
    """
    v2_root = os.path.join(data_root, "ScreenSpot-v2")
    pro_root = os.path.join(data_root, "ScreenSpot-Pro")

    global _PROC_CACHE_DIR
    _PROC_CACHE_DIR = os.path.join(data_root, "_proc_cache")
    os.makedirs(_PROC_CACHE_DIR, exist_ok=True)

    if protocol == "domain":
        stage_items = [
            ("mobile", _load_v2_domain_items(v2_root, "mobile")),
            ("desktop", _load_v2_domain_items(v2_root, "desktop")),
            ("web", _load_v2_domain_items(v2_root, "web")),
        ]
    elif protocol == "domain_fine":
        # 6-stage extension of domain-in-flux, built from ScreenSpot-v2's own
        # data_source sub-category field (see _load_v2_domain_items) rather
        # than pulling in ScreenSpot-Pro (already used by resolution-in-flux).
        # Categories with too few items to support an 80:20 split with a
        # usable eval set (desktop's "shop", n=28; mobile's "shop", n=52)
        # are excluded; the six kept here range from 73 to 238 raw items.
        stage_items = [
            ("mobile-ios", _load_v2_domain_items(v2_root, "mobile", "ios")),
            ("mobile-android", _load_v2_domain_items(v2_root, "mobile", "android")),
            ("desktop-windows", _load_v2_domain_items(v2_root, "desktop", "windows")),
            ("desktop-macos", _load_v2_domain_items(v2_root, "desktop", "macos")),
            ("web-tool", _load_v2_domain_items(v2_root, "web", "tool")),
            ("web-shop", _load_v2_domain_items(v2_root, "web", "shop")),
        ]
    elif protocol == "resolution":
        normal_items = _load_v2_domain_items(v2_root, "desktop") + _load_v2_domain_items(v2_root, "web")
        stage_items = [
            ("normal", normal_items),
            ("high", _load_pro_items(pro_root)),
        ]
    else:
        raise ValueError(protocol)

    task_stream = []
    for name, items in stage_items:
        train_items, test_items = _split_train_test(items)
        train_ds = ScreenSpotTaskDataset(train_items, model_path)
        eval_ds = ScreenSpotTaskDataset(test_items, model_path)

        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, collate_fn=_collate,
            num_workers=4, pin_memory=True, persistent_workers=True,
        )
        eval_loader = DataLoader(
            eval_ds, batch_size=batch_size, shuffle=False, collate_fn=_collate,
            num_workers=4, pin_memory=True, persistent_workers=True,
        )
        # --dual_head's decode-path eval: batch_size=1, no tensor stacking
        # (generate() takes prompt-only single-example inputs; bbox/W/H are
        # carried as plain Python values, not something _collate should
        # try to pad/stack). See ScreenSpotGenDataset and train.py's
        # decode_eval_fn.
        decode_eval_loader = DataLoader(
            ScreenSpotGenDataset(test_items, model_path), batch_size=1, shuffle=False,
            collate_fn=lambda x: x[0], num_workers=2,
        )

        n_anchor = min(300, len(train_ds))
        anchor_pool = [_to_single_example_batch(train_ds[i]) for i in range(n_anchor)]

        task_stream.append({
            "name": name,
            "train_loader": train_loader,
            "eval_loader": eval_loader,
            "decode_eval_loader": decode_eval_loader,
            "anchor_pool": anchor_pool,
        })

    return task_stream


def _collate(batch: List[Dict]) -> Dict:
    """
    Pads variable-length input_ids/attention_mask to the max length in the
    batch. Qwen2.5-VL's pixel_values/image_grid_thw shapes can also vary per
    image resolution — if you hit a collate error here, the simplest fix is
    batch_size=1 (slower but always correct) while you get the pipeline
    working, then optimize collation once everything else runs.
    """
    keys = batch[0].keys()
    out = {}
    for k in keys:
        vals = [b[k] for b in batch]
        if k in ("input_ids", "attention_mask", "mm_token_type_ids", "decode_input_ids", "decode_attention_mask"):
            max_len = max(v.shape[0] for v in vals)
            padded = torch.zeros(len(vals), max_len, dtype=vals[0].dtype)
            for i, v in enumerate(vals):
                padded[i, : v.shape[0]] = v
            out[k] = padded
        elif k == "labels":
            # Pad with -100 (ignore index), NOT 0 -- 0 is a valid token id and
            # padding with it would silently supervise the loss on padding
            # positions of shorter sequences in the batch.
            max_len = max(v.shape[0] for v in vals)
            padded = torch.full((len(vals), max_len), -100, dtype=vals[0].dtype)
            for i, v in enumerate(vals):
                padded[i, : v.shape[0]] = v
            out[k] = padded
        elif k == "target":
            out[k] = torch.stack(vals, dim=0)
        elif k in ("pixel_values", "image_grid_thw"):
            # Qwen2.5-VL emits these as flattened-patch tensors whose first
            # dim (num_patches) varies per image resolution -- concatenate
            # along dim 0 (NOT stack) so the model sees one batch of patches,
            # exactly like the processor would for a single multi-image call.
            out[k] = torch.cat(vals, dim=0)
        else:
            try:
                out[k] = torch.stack(vals, dim=0)
            except RuntimeError:
                out[k] = vals  # leave as a list if shapes genuinely differ
    return out


def _to_single_example_batch(example: Dict) -> Dict:
    # Same no_squeeze set as __getitem__: pixel_values/image_grid_thw are
    # already in their natural "one-image" shape and must NOT get an extra
    # leading dim (that would make cat-based collation in _anchors_to_batch
    # produce wrong shapes down the line, same bug class as the squeeze(0)
    # fix in __getitem__).
    no_unsqueeze = {"pixel_values", "image_grid_thw"}
    return {
        k: (v if k in no_unsqueeze else v.unsqueeze(0)) if torch.is_tensor(v) else [v]
        for k, v in example.items()
    }
