"""
inspect_env.py — run this FIRST on the server, before touching
model_interface.py / data_interface.py.

I (the assistant) don't have access to your actual GUI-AiF clone or your
ScreenSpot data files, so model_interface.py / data_interface.py are filled
in against the MOST COMMON setup (standard Qwen2.5-VL from transformers +
the standard ScreenSpot JSON format used by SeeClick/ScreenSpot-v2/Pro).
Your local copies may differ. Run this, paste me the output, and I'll
correct the two files to match exactly instead of you guessing.

Usage:
    python inspect_env.py --model_path Qwen/Qwen2.5-VL-7B-Instruct --data_sample /path/to/one/screenspot.json
"""

import argparse
import json


def inspect_model(model_path: str):
    print("=" * 70)
    print("MODEL INSPECTION")
    print("=" * 70)
    try:
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(model_path)
        print("model_type:", getattr(cfg, "model_type", "?"))
        print("hidden_size:", getattr(cfg, "hidden_size", getattr(getattr(cfg, "text_config", None), "hidden_size", "?")))
        print("full config class:", type(cfg))
    except Exception as e:
        print("AutoConfig.from_pretrained failed:", repr(e))
        print("-> if this is GUI-AiF's own model class (not a plain HF checkpoint),")
        print("   tell me the import path/class name instead, e.g. `from gui_aif.model import X`")

    try:
        import transformers
        print("\ntransformers version:", transformers.__version__)
        print("has Qwen2_5_VLForConditionalGeneration:",
              hasattr(transformers, "Qwen2_5_VLForConditionalGeneration"))
        print("has Qwen2VLForConditionalGeneration:",
              hasattr(transformers, "Qwen2VLForConditionalGeneration"))
    except Exception as e:
        print("transformers import failed:", repr(e))

    try:
        import peft
        print("peft version:", peft.__version__)
    except Exception as e:
        print("peft import failed:", repr(e))

    try:
        import torch
        print("torch version:", torch.__version__)
        print("cuda available:", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("gpu:", torch.cuda.get_device_name(0))
            print("total memory (GB):", torch.cuda.get_device_properties(0).total_memory / 1e9)
    except Exception as e:
        print("torch import failed:", repr(e))


def inspect_data(data_sample: str):
    print("\n" + "=" * 70)
    print("DATA INSPECTION")
    print("=" * 70)
    try:
        with open(data_sample) as f:
            data = json.load(f)
        if isinstance(data, list):
            print(f"top-level: list of {len(data)} items")
            print("first item keys:", list(data[0].keys()))
            print("first item (truncated):")
            print(json.dumps(data[0], indent=2)[:1500])
        elif isinstance(data, dict):
            print("top-level: dict with keys:", list(data.keys()))
            print(json.dumps(data, indent=2)[:1500])
    except json.JSONDecodeError:
        print("Not a single JSON document — probably JSONL (one JSON object per line). Trying that...")
        with open(data_sample) as f:
            first_line = f.readline()
        item = json.loads(first_line)
        print("first line keys:", list(item.keys()))
        print(json.dumps(item, indent=2)[:1500])
    except Exception as e:
        print("Could not read/parse data_sample:", repr(e))
        print("-> tell me the actual file format (jsonl? parquet? huggingface datasets arrow?)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", type=str, default=None)
    ap.add_argument("--data_sample", type=str, default=None,
                     help="Path to ONE ScreenSpot json/jsonl file (train or test split)")
    args = ap.parse_args()

    if args.model_path:
        inspect_model(args.model_path)
    if args.data_sample:
        inspect_data(args.data_sample)
    if not args.model_path and not args.data_sample:
        print("Pass --model_path and/or --data_sample. See docstring at top of this file.")
