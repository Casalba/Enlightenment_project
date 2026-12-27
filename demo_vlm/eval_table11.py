"""Reproduce Table 11 (Base vs Enlightenment) across VLM models and benchmarks.

Examples:
    # Quick verification on GPU 1: Qwen2-VL-7B on MMBench (300 samples)
    CUDA_VISIBLE_DEVICES=1 python demo_vlm/eval_table11.py \
        --model qwen2-vl-7b --datasets mmbench --num_samples 300

    # Full 5 benchmarks for Qwen2-VL-7B on GPU 1
    CUDA_VISIBLE_DEVICES=1 python demo_vlm/eval_table11.py \
        --model qwen2-vl-7b --datasets mmbench mme ai2d realworldqa mmmu
"""
import argparse
import ast
import base64
import io
import json
import os
import re
import time
from datetime import datetime

import pandas as pd
import torch
from PIL import Image
from transformers import AutoProcessor

MODEL_ALIASES = {
    "qwen2-vl-7b": "Qwen/Qwen2-VL-7B-Instruct",
    "qwen2-vl-2b": "Qwen/Qwen2-VL-2B-Instruct",
    "qwen3-vl-8b": "Qwen/Qwen3-VL-8B-Instruct",
    "mimo-vl-7b": "XiaomiMiMo/MiMo-VL-7B-RL",
}

DEFAULT_TABLE11_SAMPLES = {
    "mmbench": 300,
    "mme": 1187,
    "ai2d": 0,         # 0 = all (3,088)
    "realworldqa": 0,  # 0 = all (765)
    "mmmu": 0,         # 0 = all labeled
}


def load_vlm(model_id: str, device: str):
    """Load VLM in BF16 with eager attention across transformers versions."""
    model_cls = None
    for cls_name in (
        "AutoModelForImageTextToText",
        "AutoModelForVision2Seq",
        "Qwen2VLForConditionalGeneration",
    ):
        try:
            mod = __import__("transformers", fromlist=[cls_name])
            model_cls = getattr(mod, cls_name)
            break
        except AttributeError:
            continue
    if model_cls is None:
        raise RuntimeError("No compatible VLM AutoModel class found in transformers.")

    print(f"[load] Loading {model_id} with {model_cls.__name__} on {device} (bf16, eager) ...")
    model = model_cls.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map=device,
        attn_implementation="eager",
        trust_remote_code=True,
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    return model, processor


def find_decoder_layers(model):
    """Locate transformer decoder layers across Qwen2-VL, Qwen3-VL, and MiMo-VL."""
    candidates = [
        ("model", "language_model", "layers"),
        ("model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
    ]
    for path in candidates:
        obj = model
        ok = True
        for attr in path:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                ok = False
                break
        if ok and hasattr(obj, "__len__") and len(obj) > 0:
            return obj, ".".join(path)
    raise AttributeError("Could not locate decoder layers on model.")


def attach_enlightenment_hooks(model, gamma: float):
    """Scale self_attn and mlp outputs by gamma so x + F(x) -> x + gamma * F(x).

    Mathematically identical to EnlightenmentProjector while remaining compatible
    with Qwen2-VL, Qwen3-VL, and MiMo-VL across transformers versions.
    """
    layers, layer_path = find_decoder_layers(model)
    handles = []

    def scale_hook(_module, _inputs, output):
        if isinstance(output, tuple):
            return (output[0] * gamma,) + output[1:]
        return output * gamma

    for layer in layers:
        if hasattr(layer, "self_attn"):
            handles.append(layer.self_attn.register_forward_hook(scale_hook))
        if hasattr(layer, "mlp"):
            handles.append(layer.mlp.register_forward_hook(scale_hook))

    print(f"[enlightenment] Attached {len(handles)} hooks on {len(layers)} layers ({layer_path}), gamma={gamma}")
    return handles


def remove_hooks(handles):
    for h in handles:
        h.remove()


def decode_b64_image(b64_str: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(str(b64_str)))).convert("RGB")


def build_tsv_image_map(df: pd.DataFrame) -> dict:
    """Resolve VLMEvalKit TSV deduplicated image references (where image col holds another row's index)."""
    img_map = {}
    if "index" in df.columns and "image" in df.columns:
        for idx_val, img_val in zip(df["index"], df["image"]):
            if pd.notna(idx_val) and pd.notna(img_val):
                s_img = str(img_val).strip()
                if len(s_img) > 64:
                    k = (
                        str(int(idx_val))
                        if isinstance(idx_val, (int, float)) and float(idx_val).is_integer()
                        else str(idx_val).strip()
                    )
                    img_map[k] = s_img
    return img_map


def resolve_row_b64(img_val, img_map: dict) -> str:
    s = str(img_val).strip()
    if len(s) <= 64:
        if s in img_map:
            return img_map[s]
        try:
            k = str(int(float(s)))
            if k in img_map:
                return img_map[k]
        except ValueError:
            pass
    return s


def load_tsv_dataset(data_dir: str, filename: str, limit: int):
    path = os.path.join(data_dir, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing {path}. Download it into LMUData first or pass --data_dir."
        )
    df = pd.read_csv(path, sep="\t")
    img_map = build_tsv_image_map(df)
    if limit and limit > 0:
        df = df.head(limit)
    return df, img_map


def load_samples(dataset_name: str, data_dir: str, limit: int, prompt_style: str = "en"):
    """Return list of dicts: {images: [PIL.Image], prompt: str, answer: str, task_type: str}."""
    data_dir = os.path.expanduser(data_dir)
    samples = []
    if dataset_name in ("mmbench", "ai2d", "realworldqa"):
        fname = {
            "mmbench": "MMBench_DEV_EN_V11.tsv",
            "ai2d": "AI2D_TEST.tsv",
            "realworldqa": "RealWorldQA.tsv",
        }[dataset_name]
        df, img_map = load_tsv_dataset(data_dir, fname, limit)
        for _, row in df.iterrows():
            q = str(row.get("question", ""))
            hint = str(row.get("hint", "")) if pd.notna(row.get("hint")) else ""
            choices = []
            for ch in ["A", "B", "C", "D"]:
                v = row.get(ch, "")
                if pd.notna(v) and str(v).strip():
                    choices.append(f"{ch}. {v}")
            if choices:
                body = f"{q}\n{hint}\n" + "\n".join(choices) if hint else f"{q}\n" + "\n".join(choices)
                if prompt_style == "official":
                    prompt = f"{body}\n请直接回答选项字母（A/B/C/D）："
                else:
                    prompt = f"{body}\nAnswer with the option's letter from the given choices directly."
                task_type = "mcq"
            else:
                prompt = f"{q}\nAnswer concisely."
                task_type = "free"
            samples.append({
                "images": [decode_b64_image(resolve_row_b64(row["image"], img_map))],
                "prompt": prompt,
                "answer": str(row.get("answer", "")).strip(),
                "task_type": task_type,
            })

    elif dataset_name == "mme":
        df, img_map = load_tsv_dataset(data_dir, "MME.tsv", limit)
        for _, row in df.iterrows():
            q = str(row.get("question", ""))
            samples.append({
                "images": [decode_b64_image(resolve_row_b64(row["image"], img_map))],
                "prompt": q,
                "answer": str(row.get("answer", "")).strip().lower(),
                "task_type": "yesno",
            })

    elif dataset_name == "mmmu":
        from datasets import load_dataset

        ds_dict = load_dataset("MMMU/MMMU", "Architecture_and_Engineering")
        rows = []
        for split in ("dev", "validation", "test"):
            if split in ds_dict:
                for item in ds_dict[split]:
                    ans = str(item.get("answer", "")).strip()
                    if ans and ans != "?":
                        rows.append(item)
        if limit and limit > 0:
            rows = rows[:limit]
        for item in rows:
            imgs = []
            for k in [f"image_{i}" for i in range(1, 8)]:
                im = item.get(k)
                if im is not None:
                    imgs.append(im.convert("RGB") if hasattr(im, "convert") else im)
            raw_opts = item.get("options", "[]")
            opts = ast.literal_eval(raw_opts) if isinstance(raw_opts, str) else list(raw_opts)
            letters = [chr(ord("A") + i) for i in range(len(opts))]
            choices_str = "\n".join(f"{l}. {o}" for l, o in zip(letters, opts))
            if prompt_style == "official":
                prompt = f"{item['question']}\n{choices_str}\n请直接回答选项字母："
            else:
                prompt = f"{item['question']}\n{choices_str}\nAnswer with the option's letter directly."
            samples.append({
                "images": imgs,
                "prompt": prompt,
                "answer": str(item["answer"]).strip().upper(),
                "task_type": "mcq",
            })
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    return samples


def extract_prediction(
    resp: str,
    task_type: str,
    is_reasoning_model: bool,
    parse_style: str = "regex",
) -> str:
    text = resp.strip()
    if is_reasoning_model and "</think>" in text:
        text = text.split("</think>")[-1].strip()

    if task_type == "mcq":
        if parse_style == "official" and not is_reasoning_model:
            up = text.upper()
            for ch in ("A", "B", "C", "D"):
                if ch in up:
                    return ch
            return ""
        matches = re.findall(r"\b([A-J])\b", text.upper())
        if not matches:
            matches = re.findall(r"([A-D])", text.upper())
        if not matches:
            return ""
        return matches[-1] if is_reasoning_model else matches[0]

    if task_type == "yesno":
        low = text.lower()
        if "yes" in low and "no" not in low:
            return "yes"
        if "no" in low and "yes" not in low:
            return "no"
        m = re.search(r"\b(yes|no)\b", low)
        return m.group(1) if m else low

    return text.lower()


def is_correct(pred: str, gold: str, task_type: str) -> bool:
    if task_type == "mcq":
        return pred.upper() == gold.upper()
    if task_type == "yesno":
        return pred.lower() == gold.lower()
    g = gold.strip().lower()
    p = pred.strip().lower()
    return p == g or g in p


def evaluate_once(
    model,
    processor,
    samples,
    dataset_name: str,
    is_reasoning_model: bool,
    label: str,
    parse_style: str = "regex",
):
    t0 = time.time()
    correct = 0
    alt_style = "official" if parse_style == "regex" else "regex"
    alt_correct = 0
    total = len(samples)
    records = []

    for idx, s in enumerate(samples, 1):
        content = [{"type": "image", "image": im} for im in s["images"]]
        content.append({"type": "text", "text": s["prompt"]})
        messages = [{"role": "user", "content": content}]

        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(
            text=text,
            images=s["images"] if s["images"] else None,
            return_tensors="pt",
        ).to(model.device)

        if is_reasoning_model:
            max_new = 64 if s["task_type"] == "free" else 256
        else:
            max_new = 20 if dataset_name == "realworldqa" else 10

        with torch.no_grad():
            out_ids = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)

        gen_ids = out_ids[:, inputs["input_ids"].shape[1]:]
        resp = processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
        pred = extract_prediction(resp, s["task_type"], is_reasoning_model, parse_style=parse_style)
        ok = is_correct(pred, s["answer"], s["task_type"])
        if ok:
            correct += 1

        alt_pred = extract_prediction(resp, s["task_type"], is_reasoning_model, parse_style=alt_style)
        if is_correct(alt_pred, s["answer"], s["task_type"]):
            alt_correct += 1

        records.append({
            "idx": idx,
            "gold": s["answer"],
            "pred": pred,
            "ok": ok,
            "resp": resp.strip(),
        })

        if idx % 20 == 0 or idx == total:
            elapsed = time.time() - t0
            speed = idx / max(elapsed, 1e-6)
            eta = (total - idx) / max(speed, 1e-6)
            print(
                f"  [{label} | {dataset_name}] {idx}/{total} "
                f"acc={correct/idx*100:.2f}% ({speed:.2f} it/s, ETA {eta:.0f}s)",
                flush=True,
            )

    acc = correct / max(total, 1) * 100.0
    alt_acc = alt_correct / max(total, 1) * 100.0
    return {
        "correct": correct,
        "total": total,
        "acc": round(acc, 2),
        f"acc_{alt_style}": round(alt_acc, 2),
        "sec": round(time.time() - t0, 1),
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description="Reproduce Table 11 (Base vs Enlightenment)")
    parser.add_argument("--model", default="qwen2-vl-7b", help="Alias (qwen2-vl-7b|qwen3-vl-8b|mimo-vl-7b) or HF/local path")
    parser.add_argument("--datasets", nargs="+", default=["mmbench"], choices=list(DEFAULT_TABLE11_SAMPLES.keys()))
    parser.add_argument("--data_dir", default=os.environ.get("LMUData", os.path.expanduser("~/LMUData")))
    parser.add_argument("--num_samples", type=int, default=-1, help="-1 uses Table 11 defaults; 0 uses all samples")
    parser.add_argument("--gamma", type=float, default=0.5, help="Enlightenment residual scaling factor")
    parser.add_argument("--prompt_style", choices=["en", "official"], default="en", help="Prompt template style ('official' matches demo_vlm/run.py)")
    parser.add_argument("--parse_style", choices=["auto", "regex", "official"], default="auto", help="Answer extraction style ('auto' follows prompt_style)")
    parser.add_argument("--show_diffs", type=int, default=15, help="Print up to N samples where Base and Enl predictions differ")
    parser.add_argument("--device", default="cuda:0", help="Target device (use CUDA_VISIBLE_DEVICES=1 with cuda:0)")
    parser.add_argument("--out_dir", default="results")
    args = parser.parse_args()

    parse_style = ("official" if args.prompt_style == "official" else "regex") if args.parse_style == "auto" else args.parse_style
    model_id = MODEL_ALIASES.get(args.model.lower(), args.model)
    is_reasoning = "mimo" in model_id.lower()

    model, processor = load_vlm(model_id, args.device)
    summary = {
        "model": model_id,
        "gamma": args.gamma,
        "prompt_style": args.prompt_style,
        "parse_style": parse_style,
        "timestamp": datetime.now().isoformat(),
        "datasets": {},
    }

    for ds_name in args.datasets:
        limit = DEFAULT_TABLE11_SAMPLES[ds_name] if args.num_samples < 0 else args.num_samples
        print(f"\n=== Dataset: {ds_name} (limit={limit or 'all'}, prompt={args.prompt_style}, parse={parse_style}) ===")
        samples = load_samples(ds_name, args.data_dir, limit, prompt_style=args.prompt_style)
        print(f"[data] Loaded {len(samples)} samples.")

        base_res = evaluate_once(
            model, processor, samples, ds_name, is_reasoning, label="Base", parse_style=parse_style
        )

        handles = attach_enlightenment_hooks(model, gamma=args.gamma)
        try:
            enl_res = evaluate_once(
                model, processor, samples, ds_name, is_reasoning, label=f"Enl(g={args.gamma})", parse_style=parse_style
            )
        finally:
            remove_hooks(handles)

        base_recs = base_res.pop("records")
        enl_recs = enl_res.pop("records")
        diffs = []
        flip_w2r = 0
        flip_r2w = 0
        for b, e in zip(base_recs, enl_recs):
            if b["pred"] != e["pred"] or b["ok"] != e["ok"]:
                if (not b["ok"]) and e["ok"]:
                    flip_w2r += 1
                    tag = "W->R"
                elif b["ok"] and (not e["ok"]):
                    flip_r2w += 1
                    tag = "R->W"
                else:
                    tag = "W->W"
                diffs.append({
                    "idx": b["idx"],
                    "tag": tag,
                    "gold": b["gold"],
                    "base_pred": b["pred"],
                    "enl_pred": e["pred"],
                    "base_resp": b["resp"],
                    "enl_resp": e["resp"],
                })

        print(f"  [Diff | {ds_name}] total_diff={len(diffs)} | W->R={flip_w2r} | R->W={flip_r2w}")
        for d in diffs[: args.show_diffs]:
            print(
                f"    #{d['idx']:>4d} [{d['tag']}] gold={d['gold']} | "
                f"base={d['base_pred']} ({d['base_resp']!r}) -> enl={d['enl_pred']} ({d['enl_resp']!r})"
            )

        delta = round(enl_res["acc"] - base_res["acc"], 2)
        alt_style = "official" if parse_style == "regex" else "regex"
        alt_key = f"acc_{alt_style}"
        print(
            f"  [Alt parse={alt_style} | {ds_name}] "
            f"Base={base_res[alt_key]:.2f}% -> Enl={enl_res[alt_key]:.2f}% "
            f"(Delta={enl_res[alt_key] - base_res[alt_key]:+.2f})"
        )
        summary["datasets"][ds_name] = {
            "base": base_res,
            "enlightenment": enl_res,
            "delta": delta,
            "flip_w2r": flip_w2r,
            "flip_r2w": flip_r2w,
            "diffs": diffs,
        }

    print("\n================ Table 11 Summary ================")
    print(f"Model: {model_id} | gamma={args.gamma} | prompt={args.prompt_style} | parse={parse_style}")
    print(f"{'Dataset':<14} {'Samples':>8} {'Base (%)':>10} {'Enl (%)':>10} {'Delta':>8}")
    for ds_name, r in summary["datasets"].items():
        print(
            f"{ds_name:<14} {r['base']['total']:>8d} "
            f"{r['base']['acc']:>10.2f} {r['enlightenment']['acc']:>10.2f} {r['delta']:>+8.2f}"
        )

    os.makedirs(args.out_dir, exist_ok=True)
    safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_id)
    out_path = os.path.join(args.out_dir, f"table11_{safe_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
