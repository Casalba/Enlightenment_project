"""Plan A: Modality-Aware Residual Damping for VLMs (Base vs Original Enl vs Modality-Aware).

Separates visual tokens from text tokens (and Prefill from Decode) when applying
Enlightenment residual damping:
    x <- x + eta_vis    * F(x)   for visual tokens during prefill
    x <- x + eta_text   * F(x)   for text tokens during prefill
    x <- x + eta_decode * F(x)   for generated tokens during decode

Simultaneously reports clean `regex` accuracy (primary) and `official` substring
accuracy (matching demo_vlm/run.py), plus MMBench L2-category and Table-12
per-category breakdowns.

Examples:
    # Quick smoke test (300 MMBench samples)
    CUDA_VISIBLE_DEVICES=0 python demo_vlm/eval_plan_a.py \\
        --model qwen2-vl-7b --datasets mmbench --mmbench_samples 300

    # Full Table 12 (1292 MMBench samples) + RealWorldQA (all 765 samples)
    CUDA_VISIBLE_DEVICES=0 python demo_vlm/eval_plan_a.py \\
        --model qwen2-vl-7b --datasets mmbench realworldqa --mmbench_samples 1292
"""
import argparse
import base64
import io
import json
import os
import re
import time
from collections import defaultdict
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

DEFAULT_CONFIGS = [
    ("base", 1.0, 1.0, 1.0),
    ("orig_enl", 0.5, 0.5, 0.5),
    ("vis0.5_txt1.0", 0.5, 1.0, 1.0),
    ("vis0.5_txt0.8", 0.5, 0.8, 1.0),
    ("prefill0.5_dec1.0", 0.5, 0.5, 1.0),
]

TABLE12_GAINERS = [
    "image_emotion",
    "attribute_recognition",
    "image_style",
    "social_relation",
    "celebrity_recognition",
]

TABLE12_LOSERS = [
    "function_reasoning",
    "attribute_comparison",
    "future_prediction",
    "nature_relation",
]


def parse_configs(cfg_strs):
    if not cfg_strs:
        return list(DEFAULT_CONFIGS)
    parsed = []
    for s in cfg_strs:
        parts = s.split(":")
        if len(parts) != 4:
            raise ValueError(
                f"Invalid --configs entry '{s}'. Expected format 'name:eta_vis:eta_text:eta_decode'."
            )
        parsed.append((parts[0], float(parts[1]), float(parts[2]), float(parts[3])))
    return parsed


def load_vlm(model_id: str, device: str):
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
    try:
        model = model_cls.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map=device,
            attn_implementation="eager",
            trust_remote_code=True,
        )
    except TypeError:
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


def detect_visual_token_ids(model, processor):
    ids = set()
    for attr in ("image_token_id", "video_token_id", "vision_token_id"):
        val = getattr(model.config, attr, None)
        if isinstance(val, int) and val >= 0:
            ids.add(val)
    tok = getattr(processor, "tokenizer", None)
    if tok is not None:
        for special in ("<|image_pad|>", "<|video_pad|>", "<image>"):
            tid = tok.convert_tokens_to_ids(special)
            if isinstance(tid, int) and tid >= 0 and tid != getattr(tok, "unk_token_id", -1):
                ids.add(tid)
    return sorted(ids)


class ModalityEnlightenmentController:
    """Manages modality- and phase-aware residual damping hooks on decoder layers."""

    def __init__(self, model, visual_token_ids):
        self.model = model
        self.layers, self.layer_path = find_decoder_layers(model)
        self.visual_token_ids = visual_token_ids
        self.eta_vis = 1.0
        self.eta_text = 1.0
        self.eta_decode = 1.0
        self.vis_mask = None       # [B, seq_len, 1] bool
        self.prefill_len = -1
        self._scale_cache = {}     # (device, dtype) -> [B, seq_len, 1]
        self.handles = []

    def set_etas(self, eta_vis: float, eta_text: float, eta_decode: float):
        self.eta_vis = float(eta_vis)
        self.eta_text = float(eta_text)
        self.eta_decode = float(eta_decode)
        self._scale_cache.clear()

    def set_input_ids(self, input_ids: torch.Tensor):
        mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for tid in self.visual_token_ids:
            mask |= (input_ids == tid)
        self.vis_mask = mask.unsqueeze(-1)  # [B, seq_len, 1]
        self.prefill_len = int(input_ids.shape[1])
        self._scale_cache.clear()
        return int(mask.sum().item()), int(input_ids.numel())

    def _get_prefill_scale(self, device, dtype):
        key = (device, dtype)
        scale = self._scale_cache.get(key)
        if scale is None:
            m = self.vis_mask.to(device=device)
            ev = torch.tensor(self.eta_vis, device=device, dtype=dtype)
            et = torch.tensor(self.eta_text, device=device, dtype=dtype)
            scale = torch.where(m, ev, et)
            self._scale_cache[key] = scale
        return scale

    def attach(self):
        self.remove()
        if self.eta_vis == 1.0 and self.eta_text == 1.0 and self.eta_decode == 1.0:
            return 0

        def scale_hook(_module, _inputs, output):
            is_tup = isinstance(output, tuple)
            h = output[0] if is_tup else output

            if self.vis_mask is not None and h.dim() == 3 and h.shape[1] == self.prefill_len:
                if self.eta_vis == self.eta_text:
                    if self.eta_vis == 1.0:
                        return output
                    h_scaled = h * self.eta_vis
                else:
                    scale = self._get_prefill_scale(h.device, h.dtype)
                    h_scaled = h * scale
            else:
                if self.eta_decode == 1.0:
                    return output
                h_scaled = h * self.eta_decode

            return (h_scaled,) + output[1:] if is_tup else h_scaled

        for layer in self.layers:
            if hasattr(layer, "self_attn"):
                self.handles.append(layer.self_attn.register_forward_hook(scale_hook))
            if hasattr(layer, "mlp"):
                self.handles.append(layer.mlp.register_forward_hook(scale_hook))
        return len(self.handles)

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def decode_b64_image(b64_str: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(str(b64_str)))).convert("RGB")


def build_tsv_image_map(df: pd.DataFrame) -> dict:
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


def load_samples(
    dataset_name: str,
    data_dir: str,
    limit: int,
    prompt_style: str = "en",
    mmbench_unique: bool = False,
):
    data_dir = os.path.expanduser(data_dir)
    fname_map = {
        "mmbench": "MMBench_DEV_EN_V11.tsv",
        "realworldqa": "RealWorldQA.tsv",
        "ai2d": "AI2D_TEST.tsv",
        "mme": "MME.tsv",
    }
    if dataset_name not in fname_map:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    path = os.path.join(data_dir, fname_map[dataset_name])
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {path}. Set LMUData or pass --data_dir.")

    df = pd.read_csv(path, sep="\t")
    img_map = build_tsv_image_map(df)
    if dataset_name == "mmbench" and mmbench_unique and "index" in df.columns:
        df = df[df["index"] < 1_000_000]
    if limit and limit > 0:
        df = df.head(limit)

    samples = []
    for _, row in df.iterrows():
        q = str(row.get("question", ""))
        cat = str(row.get("category", "")).strip() if pd.notna(row.get("category")) else ""
        l2 = str(row.get("l2-category", "")).strip() if pd.notna(row.get("l2-category")) else ""

        if dataset_name == "mme":
            samples.append({
                "images": [decode_b64_image(resolve_row_b64(row["image"], img_map))],
                "prompt": q,
                "answer": str(row.get("answer", "")).strip().lower(),
                "task_type": "yesno",
                "category": cat,
                "l2_category": l2,
            })
            continue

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
            "category": cat,
            "l2_category": l2,
        })
    return samples


def extract_prediction(resp: str, task_type: str, is_reasoning: bool, parse_style: str) -> str:
    text = resp.strip()
    if is_reasoning and "</think>" in text:
        text = text.split("</think>")[-1].strip()

    if task_type == "mcq":
        if parse_style == "official" and not is_reasoning:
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
        return matches[-1] if is_reasoning else matches[0]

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


def evaluate_config(
    model,
    processor,
    controller: ModalityEnlightenmentController,
    samples,
    dataset_name: str,
    is_reasoning: bool,
    cfg_name: str,
    eta_vis: float,
    eta_text: float,
    eta_decode: float,
    log_every: int = 50,
):
    controller.set_etas(eta_vis, eta_text, eta_decode)
    n_hooks = controller.attach()
    print(
        f"\n[run] {dataset_name} | {cfg_name} "
        f"(vis={eta_vis}, text={eta_text}, decode={eta_decode}, hooks={n_hooks})",
        flush=True,
    )

    t0 = time.time()
    correct_regex = 0
    correct_official = 0
    cat_stats = defaultdict(lambda: [0, 0, 0])  # [regex_ok, official_ok, total]
    l2_stats = defaultdict(lambda: [0, 0, 0])
    total = len(samples)

    try:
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

            n_vis, n_tot = controller.set_input_ids(inputs["input_ids"])
            if idx == 1:
                print(
                    f"  [vis_mask] sample #1: total_tokens={n_tot}, "
                    f"vis_tokens={n_vis}, text_tokens={n_tot - n_vis}",
                    flush=True,
                )

            if is_reasoning:
                max_new = 64 if s["task_type"] == "free" else 256
            else:
                max_new = 20 if dataset_name == "realworldqa" else 10

            with torch.no_grad():
                out_ids = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)

            gen_ids = out_ids[:, inputs["input_ids"].shape[1]:]
            resp = processor.batch_decode(gen_ids, skip_special_tokens=True)[0]

            pred_rx = extract_prediction(resp, s["task_type"], is_reasoning, "regex")
            pred_of = extract_prediction(resp, s["task_type"], is_reasoning, "official")
            ok_rx = is_correct(pred_rx, s["answer"], s["task_type"])
            ok_of = is_correct(pred_of, s["answer"], s["task_type"])

            if ok_rx:
                correct_regex += 1
            if ok_of:
                correct_official += 1

            if s["category"]:
                st = cat_stats[s["category"]]
                st[0] += int(ok_rx)
                st[1] += int(ok_of)
                st[2] += 1
            if s["l2_category"]:
                st = l2_stats[s["l2_category"]]
                st[0] += int(ok_rx)
                st[1] += int(ok_of)
                st[2] += 1

            if idx % log_every == 0 or idx == total:
                elapsed = time.time() - t0
                speed = idx / max(elapsed, 1e-6)
                eta = (total - idx) / max(speed, 1e-6)
                print(
                    f"  [{cfg_name} | {dataset_name}] {idx}/{total} "
                    f"regex={correct_regex/idx*100:.2f}% official={correct_official/idx*100:.2f}% "
                    f"({speed:.2f} it/s, ETA {eta:.0f}s)",
                    flush=True,
                )
    finally:
        controller.remove()

    def finalize(stats_dict):
        out = {}
        for k, (rx, of, tot) in sorted(stats_dict.items()):
            out[k] = {
                "total": tot,
                "acc_regex": round(rx / max(tot, 1) * 100.0, 2),
                "acc_official": round(of / max(tot, 1) * 100.0, 2),
            }
        return out

    return {
        "eta_vis": eta_vis,
        "eta_text": eta_text,
        "eta_decode": eta_decode,
        "total": total,
        "correct_regex": correct_regex,
        "acc_regex": round(correct_regex / max(total, 1) * 100.0, 2),
        "correct_official": correct_official,
        "acc_official": round(correct_official / max(total, 1) * 100.0, 2),
        "sec": round(time.time() - t0, 1),
        "by_l2": finalize(l2_stats),
        "by_category": finalize(cat_stats),
    }


def print_mmbench_tables(cfg_names, results_by_cfg, metric_key="acc_regex"):
    label = "REGEX (clean)" if metric_key == "acc_regex" else "OFFICIAL (demo_vlm)"
    base_name = cfg_names[0]

    print(f"\n--- MMBench L2-Category Breakdown [{label}] ---")
    l2_keys = sorted(results_by_cfg[base_name]["by_l2"].keys())
    header = f"{'L2-Category':<36} {'N':>4} " + " ".join(f"{c:>15}" for c in cfg_names)
    print(header)
    print("-" * len(header))
    for k in l2_keys:
        n = results_by_cfg[base_name]["by_l2"][k]["total"]
        base_v = results_by_cfg[base_name]["by_l2"][k][metric_key]
        cols = []
        for i, c in enumerate(cfg_names):
            v = results_by_cfg[c]["by_l2"][k][metric_key]
            cols.append(f"{v:>15.2f}" if i == 0 else f"{v:>7.2f}({v-base_v:+6.2f})")
        print(f"{k:<36} {n:>4d} " + " ".join(cols))

    print(f"\n--- Table 12 Key Categories [{label}] ---")
    cat_dict = results_by_cfg[base_name]["by_category"]
    for group_name, cat_list in [("Top Gainers (Paper)", TABLE12_GAINERS), ("Top Losers (Paper)", TABLE12_LOSERS)]:
        present = [c for c in cat_list if c in cat_dict]
        if not present:
            continue
        print(f"  [{group_name}]")
        for k in present:
            n = cat_dict[k]["total"]
            base_v = cat_dict[k][metric_key]
            cols = []
            for i, c in enumerate(cfg_names):
                v = results_by_cfg[c]["by_category"][k][metric_key]
                cols.append(f"{v:>15.2f}" if i == 0 else f"{v:>7.2f}({v-base_v:+6.2f})")
            print(f"  {k:<34} {n:>4d} " + " ".join(cols))


def main():
    parser = argparse.ArgumentParser(description="Plan A: Modality-Aware Residual Damping Evaluation")
    parser.add_argument("--model", default="qwen2-vl-7b", help="Alias or HF/local model path")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["mmbench", "realworldqa"],
        choices=["mmbench", "realworldqa", "ai2d", "mme"],
    )
    parser.add_argument("--data_dir", default=os.environ.get("LMUData", os.path.expanduser("~/LMUData")))
    parser.add_argument("--mmbench_samples", type=int, default=1292, help="MMBench sample limit (Table 12 uses 1292; 0=all)")
    parser.add_argument("--mmbench_unique", action="store_true", help="Filter MMBench to unique questions (index < 1,000,000)")
    parser.add_argument("--num_samples", type=int, default=0, help="Sample limit for non-MMBench datasets (0=all)")
    parser.add_argument("--prompt_style", choices=["en", "official"], default="en", help="Prompt template style")
    parser.add_argument(
        "--configs",
        nargs="+",
        default=None,
        help="Optional custom configs 'name:eta_vis:eta_text:eta_decode' (default runs 5 Plan A configs)",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out_dir", default="results")
    args = parser.parse_args()

    configs = parse_configs(args.configs)
    cfg_names = [c[0] for c in configs]
    model_id = MODEL_ALIASES.get(args.model.lower(), args.model)
    is_reasoning = "mimo" in model_id.lower()

    model, processor = load_vlm(model_id, args.device)
    vis_ids = detect_visual_token_ids(model, processor)
    print(f"[init] Detected visual token IDs: {vis_ids}")
    if not vis_ids:
        raise RuntimeError("Failed to detect visual token IDs on model/processor.")

    controller = ModalityEnlightenmentController(model, vis_ids)
    print(f"[init] Decoder layers: {len(controller.layers)} ({controller.layer_path})")

    summary = {
        "model": model_id,
        "prompt_style": args.prompt_style,
        "visual_token_ids": vis_ids,
        "configs": [
            {"name": n, "eta_vis": ev, "eta_text": et, "eta_decode": ed}
            for n, ev, et, ed in configs
        ],
        "timestamp": datetime.now().isoformat(),
        "datasets": {},
    }

    for ds_name in args.datasets:
        limit = args.mmbench_samples if ds_name == "mmbench" else args.num_samples
        print(f"\n================ Dataset: {ds_name} (limit={limit or 'all'}, prompt={args.prompt_style}) ================")
        samples = load_samples(
            ds_name,
            args.data_dir,
            limit=limit,
            prompt_style=args.prompt_style,
            mmbench_unique=args.mmbench_unique,
        )
        print(f"[data] Loaded {len(samples)} samples.")

        ds_results = {}
        for cfg_name, ev, et, ed in configs:
            ds_results[cfg_name] = evaluate_config(
                model,
                processor,
                controller,
                samples,
                ds_name,
                is_reasoning,
                cfg_name,
                ev,
                et,
                ed,
            )

        summary["datasets"][ds_name] = ds_results

        base_rx = ds_results[cfg_names[0]]["acc_regex"]
        base_of = ds_results[cfg_names[0]]["acc_official"]
        print(f"\n=== Summary: {ds_name} (N={len(samples)}) ===")
        print(f"{'Config':<20} {'vis/txt/dec':<14} {'Regex (%)':>10} {'Delta':>8} {'Official (%)':>13} {'Delta':>8}")
        for cfg_name, ev, et, ed in configs:
            r = ds_results[cfg_name]
            print(
                f"{cfg_name:<20} {f'{ev}/{et}/{ed}':<14} "
                f"{r['acc_regex']:>10.2f} {r['acc_regex'] - base_rx:>+8.2f} "
                f"{r['acc_official']:>13.2f} {r['acc_official'] - base_of:>+8.2f}"
            )

        if ds_name == "mmbench" and ds_results[cfg_names[0]]["by_l2"]:
            print_mmbench_tables(cfg_names, ds_results, metric_key="acc_regex")
            if args.prompt_style == "official":
                print_mmbench_tables(cfg_names, ds_results, metric_key="acc_official")

    os.makedirs(args.out_dir, exist_ok=True)
    safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_id)
    out_path = os.path.join(args.out_dir, f"plan_a_{safe_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nSaved Plan A results to {out_path}")


if __name__ == "__main__":
    main()
