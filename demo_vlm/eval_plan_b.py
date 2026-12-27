"""Plan B (Layer-wise & Online Norm-Adaptive Residual Damping) + Plan A+B Combo Evaluation.

Tests whether shallow-to-deep damping schedules (Plan B1), mid-layer gating (Table 14),
light uniform damping, or online norm-ratio adaptive damping (Plan B2) — with or without
Plan A visual-only prefill masking — can beat Base on clean regex metrics across benchmarks.

Example (runs ~22 min on RTX PRO 6000 for 9 configs x 3 benchmarks):
    CUDA_VISIBLE_DEVICES=0 python demo_vlm/eval_plan_b.py \
        --model qwen2-vl-7b --datasets mmbench mme ai2d \
        --num_samples 300 --mme_samples 500 --ai2d_samples 500
"""
import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from datetime import datetime

import torch

# Reuse data loading, prompt building, and clean regex/official parsing from eval_plan_a.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_plan_a import (
    MODEL_ALIASES,
    TABLE12_CATEGORIES,
    detect_visual_token_ids,
    extract_prediction,
    finalize,
    find_decoder_layers,
    is_correct,
    load_samples,
    load_vlm,
)


DEFAULT_CONFIGS = [
    # (name, mode, params)
    ("base", "none", {}),
    ("orig_enl_0.5", "uniform", {"eta": 0.5, "vis_only": False, "prefill_only": False}),
    ("light_0.85_pf", "uniform", {"eta": 0.85, "vis_only": False, "prefill_only": True}),
    ("mid_L10_19_0.5", "range", {"eta": 0.5, "start_frac": 10 / 28, "end_frac": 20 / 28, "vis_only": False, "prefill_only": True}),
    ("b1_lin_0.95_0.50", "linear", {"eta_start": 0.95, "eta_end": 0.50, "vis_only": False, "prefill_only": True}),
    ("ab1_vis_lin_0.95_0.50", "linear", {"eta_start": 0.95, "eta_end": 0.50, "vis_only": True, "prefill_only": True}),
    ("ab1_vis_cos_1.00_0.60", "cosine", {"eta_start": 1.00, "eta_end": 0.60, "vis_only": True, "prefill_only": True}),
    ("b2_norm_lam0.3", "norm", {"lam": 0.30, "eta_min": 0.40, "vis_only": False, "prefill_only": True}),
    ("ab2_vis_norm_lam0.5", "norm", {"lam": 0.50, "eta_min": 0.40, "vis_only": True, "prefill_only": True}),
]


class AdaptiveEnlightenmentController:
    """Supports static per-layer schedules (Plan B1) and online norm-ratio damping (Plan B2),
    optionally restricted to visual tokens (Plan A) and/or Prefill phase."""

    def __init__(self, model, visual_token_ids):
        self.model = model
        self.layers, self.layer_path = find_decoder_layers(model)
        self.num_layers = len(self.layers)
        self.visual_token_ids = visual_token_ids
        self.vis_mask = None       # [B, seq_len, 1] bool
        self.prefill_len = -1
        self.handles = []
        self.mode = "none"
        self.params = {}
        self.layer_etas = [1.0] * self.num_layers
        self._norm_eta_sum = [0.0] * self.num_layers
        self._norm_eta_cnt = [0] * self.num_layers

    def set_config(self, mode: str, params: dict):
        self.mode = mode
        self.params = dict(params)
        self.layer_etas = self._compute_layer_etas()
        self._norm_eta_sum = [0.0] * self.num_layers
        self._norm_eta_cnt = [0] * self.num_layers

    def _compute_layer_etas(self):
        n = self.num_layers
        if self.mode == "none":
            return [1.0] * n
        if self.mode == "uniform":
            return [float(self.params["eta"])] * n
        if self.mode == "range":
            s = int(round(self.params["start_frac"] * n))
            e = int(round(self.params["end_frac"] * n))
            eta = float(self.params["eta"])
            return [eta if s <= i < e else 1.0 for i in range(n)]
        if self.mode == "linear":
            es = float(self.params["eta_start"])
            ee = float(self.params["eta_end"])
            return [es + (ee - es) * (i / max(n - 1, 1)) for i in range(n)]
        if self.mode == "cosine":
            es = float(self.params["eta_start"])
            ee = float(self.params["eta_end"])
            return [ee + 0.5 * (es - ee) * (1.0 + math.cos(math.pi * i / max(n - 1, 1))) for i in range(n)]
        if self.mode == "norm":
            return [1.0] * n  # computed dynamically
        raise ValueError(f"Unknown mode: {self.mode}")

    def set_input_ids(self, input_ids: torch.Tensor):
        mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for tid in self.visual_token_ids:
            mask |= (input_ids == tid)
        self.vis_mask = mask.unsqueeze(-1)  # [B, seq_len, 1]
        self.prefill_len = int(input_ids.shape[1])
        return int(mask.sum().item()), int(input_ids.numel())

    def get_mean_norm_etas(self):
        if self.mode != "norm":
            return [round(e, 4) for e in self.layer_etas]
        return [
            round(self._norm_eta_sum[i] / max(self._norm_eta_cnt[i], 1), 4)
            for i in range(self.num_layers)
        ]

    def attach(self):
        self.remove()
        if self.mode == "none":
            return 0

        vis_only = bool(self.params.get("vis_only", False))
        prefill_only = bool(self.params.get("prefill_only", True))

        if self.mode != "norm":
            for layer_idx, layer in enumerate(self.layers):
                eta = self.layer_etas[layer_idx]
                if eta == 1.0:
                    continue

                def make_static_hook(eta_val):
                    def hook(_module, _inputs, output):
                        is_tup = isinstance(output, tuple)
                        h = output[0] if is_tup else output
                        is_prefill = (
                            self.vis_mask is not None
                            and h.dim() == 3
                            and h.shape[1] == self.prefill_len
                        )
                        if prefill_only and not is_prefill:
                            return output
                        if vis_only:
                            if not is_prefill:
                                return output
                            m = self.vis_mask.to(device=h.device)
                            scale = torch.where(
                                m,
                                torch.tensor(eta_val, device=h.device, dtype=h.dtype),
                                torch.tensor(1.0, device=h.device, dtype=h.dtype),
                            )
                            h_scaled = h * scale
                        else:
                            h_scaled = h * eta_val
                        return (h_scaled,) + output[1:] if is_tup else h_scaled
                    return hook

                hk = make_static_hook(eta)
                if hasattr(layer, "self_attn"):
                    self.handles.append(layer.self_attn.register_forward_hook(hk))
                if hasattr(layer, "mlp"):
                    self.handles.append(layer.mlp.register_forward_hook(hk))
            return len(self.handles)

        # Online norm-ratio adaptive mode (Plan B2): eta = clamp(1 / (1 + lam * ||F||_2 / ||x||_2), eta_min, 1.0)
        lam = float(self.params.get("lam", 0.3))
        eta_min = float(self.params.get("eta_min", 0.4))

        for layer_idx, layer in enumerate(self.layers):
            state = {"x": None}

            def make_pre_hook(st):
                def pre_hook(_module, args, kwargs):
                    x = args[0] if len(args) > 0 else kwargs.get("hidden_states")
                    st["x"] = x
                return pre_hook

            def make_sublayer_hook(st, idx, is_attn):
                def hook(_module, _inputs, output):
                    is_tup = isinstance(output, tuple)
                    h = output[0] if is_tup else output
                    is_prefill = (
                        self.vis_mask is not None
                        and h.dim() == 3
                        and h.shape[1] == self.prefill_len
                    )
                    if prefill_only and not is_prefill:
                        return output
                    x = st["x"]
                    if x is None or x.shape != h.shape:
                        return output

                    # Compute per-token L2 norm ratio in float32 for numerical stability
                    x_norm = x.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    f_norm = h.float().norm(dim=-1, keepdim=True)
                    ratio = f_norm / x_norm
                    eta = (1.0 / (1.0 + lam * ratio)).clamp(min=eta_min, max=1.0).to(dtype=h.dtype)

                    if vis_only:
                        if not is_prefill:
                            return output
                        m = self.vis_mask.to(device=h.device)
                        eta = torch.where(m, eta, torch.ones_like(eta))

                    h_scaled = h * eta
                    if is_attn:
                        # Update residual state for the upcoming MLP sublayer
                        st["x"] = x + h_scaled
                    else:
                        st["x"] = None

                    if is_prefill:
                        if vis_only:
                            m = self.vis_mask.to(device=h.device)
                            if m.any():
                                self._norm_eta_sum[idx] += float(eta[m].float().mean().item())
                                self._norm_eta_cnt[idx] += 1
                        else:
                            self._norm_eta_sum[idx] += float(eta.float().mean().item())
                            self._norm_eta_cnt[idx] += 1

                    return (h_scaled,) + output[1:] if is_tup else h_scaled
                return hook

            self.handles.append(layer.register_forward_pre_hook(make_pre_hook(state), with_kwargs=True))
            if hasattr(layer, "self_attn"):
                self.handles.append(layer.self_attn.register_forward_hook(make_sublayer_hook(state, layer_idx, True)))
            if hasattr(layer, "mlp"):
                self.handles.append(layer.mlp.register_forward_hook(make_sublayer_hook(state, layer_idx, False)))
        return len(self.handles)

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def evaluate_config(
    model,
    processor,
    controller: AdaptiveEnlightenmentController,
    samples,
    dataset_name: str,
    is_reasoning: bool,
    cfg_name: str,
    mode: str,
    params: dict,
    log_every: int = 100,
):
    controller.set_config(mode, params)
    n_hooks = controller.attach()
    print(f"\n[run] {dataset_name} | {cfg_name} (mode={mode}, params={params}, hooks={n_hooks})", flush=True)

    t0 = time.time()
    correct_regex = 0
    correct_official = 0
    cat_stats = defaultdict(lambda: [0, 0, 0])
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

            controller.set_input_ids(inputs["input_ids"])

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

            correct_regex += int(ok_rx)
            correct_official += int(ok_of)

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
        mean_etas = controller.get_mean_norm_etas()
        controller.remove()

    sec = round(time.time() - t0, 1)
    return {
        "mode": mode,
        "params": params,
        "correct_regex": correct_regex,
        "correct_official": correct_official,
        "total": total,
        "acc_regex": round(correct_regex / max(total, 1) * 100.0, 2),
        "acc_official": round(correct_official / max(total, 1) * 100.0, 2),
        "sec": sec,
        "mean_layer_etas": mean_etas,
        "l2_categories": finalize(l2_stats),
        "categories": finalize(cat_stats),
    }


def main():
    parser = argparse.ArgumentParser(description="Plan B (Layer-wise & Online Norm-Adaptive) Evaluation")
    parser.add_argument("--model", type=str, default="qwen2-vl-7b")
    parser.add_argument("--datasets", nargs="+", default=["mmbench", "mme", "ai2d"])
    parser.add_argument("--num_samples", type=int, default=300, help="Default sample cap (0=all)")
    parser.add_argument("--mme_samples", type=int, default=500, help="Override cap for MME")
    parser.add_argument("--ai2d_samples", type=int, default=500, help="Override cap for AI2D")
    parser.add_argument("--prompt_style", choices=["en", "official"], default="en")
    parser.add_argument("--only", nargs="*", default=None, help="Optional subset of config names to run")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--lmu_data", type=str, default=os.environ.get("LMUData", os.path.expanduser("~/LMUData")))
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    model_id = MODEL_ALIASES.get(args.model.lower(), args.model)
    is_reasoning = "mimo" in model_id.lower()
    configs = [c for c in DEFAULT_CONFIGS if args.only is None or c[0] in args.only]

    model, processor = load_vlm(model_id, args.device)
    vis_ids = detect_visual_token_ids(model, processor)
    controller = AdaptiveEnlightenmentController(model, vis_ids)
    print(f"[plan_b] Model={model_id} | layers={controller.num_layers} ({controller.layer_path}) | vis_ids={vis_ids}")

    results = {
        "model": model_id,
        "prompt_style": args.prompt_style,
        "timestamp": datetime.now().isoformat(),
        "datasets": {},
    }

    for ds in args.datasets:
        ds_low = ds.lower()
        n_cap = args.num_samples
        if ds_low == "mme" and args.mme_samples is not None:
            n_cap = args.mme_samples
        elif ds_low == "ai2d" and args.ai2d_samples is not None:
            n_cap = args.ai2d_samples

        samples = load_samples(ds_low, args.lmu_data, n_cap, args.prompt_style)
        ds_res = {}
        for cfg_name, mode, params in configs:
            ds_res[cfg_name] = evaluate_config(
                model, processor, controller, samples, ds_low, is_reasoning, cfg_name, mode, params
            )
        results["datasets"][ds_low] = ds_res

    # Compact summary table
    print("\n" + "=" * 96)
    print(f"PLAN B SUMMARY | {model_id} | prompt={args.prompt_style} | metric=Clean Regex (%)")
    print("=" * 96)
    ds_list = [d.lower() for d in args.datasets]
    header = f"{'Config':<24}" + "".join(f"{d.upper():>16}" for d in ds_list) + f"{'AVG':>12}"
    print(header)
    print("-" * len(header))

    base_scores = {d: results["datasets"][d].get("base", {}).get("acc_regex", 0.0) for d in ds_list}
    for cfg_name, _, _ in configs:
        row = f"{cfg_name:<24}"
        vals = []
        for d in ds_list:
            v = results["datasets"][d][cfg_name]["acc_regex"]
            vals.append(v)
            dv = v - base_scores[d]
            tag = f"{v:.2f}({dv:+.2f})" if cfg_name != "base" else f"{v:.2f}"
            row += f"{tag:>16}"
        avg_v = sum(vals) / max(len(vals), 1)
        row += f"{avg_v:>11.2f}%"
        print(row)

    out_path = args.output or os.path.join(
        "demo_vlm",
        f"plan_b_{args.model.replace('/', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
    )
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()
