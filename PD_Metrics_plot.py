# -*- coding: utf-8 -*-
"""
Sweep sampling steps and plot "quality vs steps" curves
(similar to PD paper FID-vs-steps figure), for speech enhancement.

Supports two evaluation modes:
  (A) With clean reference (recommended): use VERSA metrics (PESQ/STOI/SI-SDR/etc.)
  (B) No clean reference: "teacher-reference" proxy metric (STFT-mag MSE)

Assumes enhancement.py supports:
  --test_dir, --enhanced_dir, --ckpt, --sampler_type, --N, --device, --t_eps, --snr, --corrector, --corrector_steps
"""

import os
import sys
import json
import math
import shutil
import tempfile
import argparse
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torchaudio
import matplotlib.pyplot as plt



# -----------------------
# Audio helpers
# -----------------------
def load_wave(path: str, target_sr: int = 16000) -> Tuple[torch.Tensor, int]:
    wav, sr = torchaudio.load(path)  # (C, T)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
        sr = target_sr
    return wav, sr


def mag_stft(wav: torch.Tensor, n_fft=512, hop_length=160, win_length=400) -> torch.Tensor:
    x = wav.squeeze(0)
    spec = torch.stft(
        x,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=torch.hann_window(win_length),
        return_complex=True,
    )
    return spec.abs().clamp_min(1e-8)


def stft_mag_mse(a: torch.Tensor, b: torch.Tensor) -> float:
    A = mag_stft(a)
    B = mag_stft(b)
    F = min(A.shape[0], B.shape[0])
    T = min(A.shape[1], B.shape[1])
    return float(((A[:F, :T] - B[:F, :T]) ** 2).mean().item())


# -----------------------
# Enhancement runner
# -----------------------
def run_enhancement_dir(
    test_dir: str,
    ckpt: str,
    N: int,
    device: str,
    enhanced_dir: str,
    sampler_type: str,
    corrector: str = "none",
    corrector_steps: int = 0,
    snr: float = 0.5,
    t_eps: float = 0.03,
    enhancement_py: str = "enhancement.py",
) -> None:
    test_dir = os.path.abspath(test_dir)
    ckpt = os.path.abspath(ckpt)
    enhanced_dir = os.path.abspath(enhanced_dir)
    enhancement_py = os.path.abspath(enhancement_py)

    if not os.path.isdir(test_dir):
        raise FileNotFoundError(f"test_dir not found: {test_dir}")
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    if not os.path.isfile(enhancement_py):
        raise FileNotFoundError(f"enhancement.py not found: {enhancement_py}")

    os.makedirs(enhanced_dir, exist_ok=True)

    cmd = [
        sys.executable,
        enhancement_py,
        "--test_dir", test_dir,
        "--enhanced_dir", enhanced_dir,
        "--ckpt", ckpt,
        "--sampler_type", sampler_type,
        "--corrector", corrector,
        "--corrector_steps", str(corrector_steps),
        "--snr", str(snr),
        "--N", str(N),
        "--device", device,
        "--t_eps", str(t_eps),
    ]

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("\n=== enhancement.py STDOUT ===\n", res.stdout)
        print("\n=== enhancement.py STDERR ===\n", res.stderr)
        raise RuntimeError(f"enhancement.py failed (exit {res.returncode}).")


# -----------------------
# VERSA runner (CLI)
# -----------------------
def run_versa_scorer(versa_root: str, score_config: str, gt_dir: str, pred_dir: str, out_prefix: str, io_mode: str = "dir") -> str:
    versa_root = os.path.abspath(versa_root)
    scorer_py = os.path.join(versa_root, "versa", "bin", "scorer.py")

    if not os.path.isfile(scorer_py):
        # Some checkouts have "bin/scorer.py" at repo root
        scorer_py = os.path.join(versa_root, "bin", "scorer.py")

    if not os.path.isfile(scorer_py):
        raise FileNotFoundError(f"Could not find scorer.py under: {versa_root}")

    score_config = os.path.abspath(score_config)
    gt_dir = os.path.abspath(gt_dir)
    pred_dir = os.path.abspath(pred_dir)
    out_prefix = os.path.abspath(out_prefix)
    os.makedirs(os.path.dirname(out_prefix), exist_ok=True)

    cmd = [
        sys.executable, scorer_py,
        "--score_config", score_config,
        "--gt", gt_dir,
        "--pred", pred_dir,
        "--output_file", out_prefix,
        "--io", io_mode,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("\n=== VERSA scorer STDOUT ===\n", res.stdout)
        print("\n=== VERSA scorer STDERR ===\n", res.stderr)
        raise RuntimeError(f"VERSA scorer failed (exit {res.returncode}).")

    return out_prefix


import os
import json
from pathlib import Path
import pandas as pd

def parse_versa_results(prefix: str) -> dict:
    """
    Robust parser for VERSA outputs.
    Handles:
      - JSON Lines (multiple JSON objects per file)
      - single JSON dict
      - CSV outputs
    Returns:
      {"pesq": float, "stoi": float}
    """
    out_dir = os.path.dirname(prefix)
    base = os.path.basename(prefix)

    files = sorted(Path(out_dir).glob(base + "*"))
    if not files:
        raise FileNotFoundError(f"No VERSA outputs found for prefix: {prefix}")

    # -------------------------
    # 1) JSON / JSONL parsing
    # -------------------------
    records = []

    for p in files:
        if p.suffix.lower() == ".json":
            text = p.read_text(errors="ignore").strip()

            # Try JSONL (one JSON per line)
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    records.append(obj)
                except json.JSONDecodeError:
                    pass  # ignore non-JSON lines

            # If nothing parsed line-by-line, try full JSON
            if not records:
                try:
                    obj = json.loads(text)
                    if isinstance(obj, list):
                        records.extend(obj)
                    elif isinstance(obj, dict):
                        records.append(obj)
                except json.JSONDecodeError:
                    pass

    if records:
        # Flatten numeric metrics
        values = {}
        for r in records:
            if not isinstance(r, dict):
                continue
            for k, v in r.items():
                if isinstance(v, (int, float)):
                    values.setdefault(k.lower(), []).append(float(v))

        out = {}
        for want in ["pesq", "stoi"]:
            for k, vals in values.items():
                if want in k and vals:
                    out[want] = float(sum(vals) / len(vals))
                    break

        if out:
            return out

    # -------------------------
    # 2) CSV fallback
    # -------------------------
    for p in files:
        if p.suffix.lower() == ".csv":
            df = pd.read_csv(p)
            out = {}
            for want in ["pesq", "stoi"]:
                cols = [c for c in df.columns if want in c.lower()]
                if cols:
                    out[want] = float(df[cols[0]].mean())
            if out:
                return out

    # -------------------------
    # Failure diagnostics
    # -------------------------
    raise RuntimeError(
        "Could not parse VERSA metrics.\n"
        "Files found:\n" + "\n".join(str(p) for p in files)
    )

# -----------------------
# Files helper
# ----------------------
def make_subset_dir(src_dir: str, filenames: list, tmp_root: str) -> str:
    subset_dir = os.path.join(tmp_root, "subset")
    os.makedirs(subset_dir, exist_ok=True)
    for fn in filenames:
        src = os.path.join(src_dir, fn)
        dst = os.path.join(subset_dir, fn)
        if not os.path.exists(dst):
            os.symlink(os.path.abspath(src), dst)
    return subset_dir


# -----------------------
# Sweep + plot
# -----------------------
def list_wavs(d: str) -> List[str]:
    return sorted([str(p) for p in Path(d).glob("*.wav")])


def ensure_matching_filenames(noisy_dir: str, clean_dir: str) -> List[str]:
    noisy = {Path(p).name for p in list_wavs(noisy_dir)}
    clean = {Path(p).name for p in list_wavs(clean_dir)}
    common = sorted(list(noisy.intersection(clean)))
    if not common:
        raise RuntimeError("No matching filenames between noisy_dir and clean_dir.")
    return common


def compute_teacher_reference_proxy(
    reference_dir: str,
    pred_dir: str,
    filenames: List[str],
    target_sr: int = 16000,
) -> float:
    """
    Returns mean STFT-mag MSE between pred and reference across files.
    Lower is better (distance).
    """
    mses = []
    for fn in filenames:
        ref_path = os.path.join(reference_dir, fn)
        prd_path = os.path.join(pred_dir, fn)
        if not (os.path.isfile(ref_path) and os.path.isfile(prd_path)):
            continue
        ref_wav, _ = load_wave(ref_path, target_sr=target_sr)
        prd_wav, _ = load_wave(prd_path, target_sr=target_sr)
        mses.append(stft_mag_mse(ref_wav, prd_wav))
    if not mses:
        raise RuntimeError("No comparable files found for teacher-reference proxy metric.")
    return float(np.mean(mses))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noisy_dir", required=True, help="Directory of noisy .wav files")
    ap.add_argument("--clean_dir", default=None, help="Directory of clean .wav files (optional)")
    ap.add_argument("--teacher_ckpt", required=True)
    ap.add_argument("--student_ckpt", required=True)
    ap.add_argument("--steps", default="1,2,4,8,16,32,64", help="Comma-separated step counts")
    ap.add_argument("--N_ref", type=int, default=128, help="Reference steps for teacher (only used if clean_dir is None)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--t_eps", type=float, default=0.03)
    ap.add_argument("--snr", type=float, default=0.5)
    ap.add_argument("--corrector", default="none")
    ap.add_argument("--corrector_steps", type=int, default=0)
    ap.add_argument("--out_root", default="sweep_out")
    ap.add_argument("--enhancement_py", default="enhancement.py")
    ap.add_argument("--eval_batch_size", type=int, default=None,
                help="If set, evaluate on a random subset of this many files")
    ap.add_argument("--eval_seed", type=int, default=0,
                help="Random seed for evaluation subset")


    # VERSA options (only required if clean_dir provided)
    ap.add_argument("--versa_root", default=None, help="Path to cloned versa repo (optional)")
    ap.add_argument("--versa_config", default=None, help="Path to VERSA score yaml (e.g., versa/egs/speech.yaml)")

    args = ap.parse_args()

    steps = [int(x) for x in args.steps.split(",") if x.strip()]
    out_root = os.path.abspath(args.out_root)
    os.makedirs(out_root, exist_ok=True)

    # Determine eval set filenames
    import random

    if args.clean_dir:
        filenames = ensure_matching_filenames(args.noisy_dir, args.clean_dir)
    else:
        filenames = [Path(p).name for p in list_wavs(args.noisy_dir)]

        if not filenames:
            raise RuntimeError("No .wav files found in noisy_dir.")

    # ---- random batch selection ----
    if args.eval_batch_size is not None:
        if args.eval_batch_size > len(filenames):
            raise ValueError(
                f"Requested eval_batch_size={args.eval_batch_size}, "
                f"but only {len(filenames)} files available."
            )
        random.seed(args.eval_seed)
        filenames = random.sample(filenames, args.eval_batch_size)
        print(f"[INFO] Evaluating on random subset of {len(filenames)} files")
    # Where we store enhanced outputs
    def cond_dir(label: str, N: int) -> str:
        return os.path.join(out_root, "enhanced", label, f"N={N}")

    tmp_eval_root = tempfile.mkdtemp(prefix="eval_subset_")
    eval_noisy_dir = make_subset_dir(args.noisy_dir, filenames, tmp_eval_root)

    if args.clean_dir:
        eval_clean_dir = make_subset_dir(args.clean_dir, filenames, tmp_eval_root)
    else:
        eval_clean_dir = None

    # Curves to compute (label -> (ckpt, sampler_type))
    curves = {
        "Distilled": (args.student_ckpt, "pd"),
        "DDIM":      (args.teacher_ckpt, "pd"),
        "Stochastic":(args.teacher_ckpt, "pc"),
    }

    # If clean is not provided, generate teacher reference once (teacher + pc + N_ref)
    ref_dir = None
    if args.clean_dir is None:
        ref_dir = cond_dir("TeacherReference_pc", args.N_ref)
        if not os.path.isdir(ref_dir) or len(list(Path(ref_dir).glob("*.wav"))) == 0:
            print(f"[REF] Generating teacher reference: pc, N_ref={args.N_ref}",flush=True)
            run_enhancement_dir(
                test_dir=eval_noisy_dir,
                ckpt=args.teacher_ckpt,
                N=args.N_ref,
                device=args.device,
                enhanced_dir=ref_dir,
                sampler_type="pc",
                corrector=args.corrector,
                corrector_steps=args.corrector_steps,
                snr=args.snr,
                t_eps=args.t_eps,
                enhancement_py=args.enhancement_py,
            )

    # Results:
    # If clean_dir: store multiple metrics per curve+N
    # Else: store proxy distance per curve+N
    results: Dict[str, Dict[int, Dict[str, float]]] = {k: {} for k in curves.keys()}

    for N in steps:
        for label, (ckpt, sampler) in curves.items():
            out_dir = cond_dir(f"{label}_{sampler}", N)
            if not os.path.isdir(out_dir) or len(list(Path(out_dir).glob("*.wav"))) == 0:
                print(f"[RUN] {label} | sampler={sampler} | N={N}",flush=True)
                run_enhancement_dir(
                    test_dir=eval_noisy_dir,
                    ckpt=ckpt,
                    N=N,
                    device=args.device,
                    enhanced_dir=out_dir,
                    sampler_type=sampler,
                    corrector=args.corrector,
                    corrector_steps=args.corrector_steps,
                    snr=args.snr,
                    t_eps=args.t_eps,
                    enhancement_py=args.enhancement_py,
                )

            if args.clean_dir:
                if not args.versa_root or not args.versa_config:
                    raise RuntimeError("With --clean_dir, you must also set --versa_root and --versa_config.")
                prefix = os.path.join(out_root, "versa_results", f"{label}_{sampler}_N={N}", "result.json")
                out_prefix = run_versa_scorer(
                    versa_root=args.versa_root,
                    score_config=args.versa_config,
                    gt_dir=eval_clean_dir,
                    pred_dir=out_dir,
                    out_prefix=prefix,
                    io_mode="dir",
                )
                metrics = parse_versa_results(out_prefix)
                results[label][N] = metrics
            else:
                # teacher-reference proxy (lower is better)
                proxy = compute_teacher_reference_proxy(ref_dir, out_dir, filenames)
                results[label][N] = {"stftmag_mse_vs_teacherref": proxy}

    # Save raw results
    with open(os.path.join(out_root, "sweep_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Plot: mimic paper style => multi-panel
    # If clean_dir: choose 4 commonly desired metrics (edit these keys to match your VERSA config outputs)
    if args.clean_dir:
        # Adjust keys after you see sweep_results.json
        metric_panels = [
            ("pesq", "PESQ (↑)"),
            ("stoi", "STOI (↑)"),
        ]

        fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
        axes = np.array(axes).ravel()

        for ax, (mkey, title) in zip(axes, metric_panels):
            for label in curves.keys():
                xs, ys = [], []
                for N in steps:
                    md = results[label].get(N, {})
                    v = None
                    # direct key
                    if mkey in md:
                        v = md[mkey]
                    else:
                        # substring fallback
                        for k, val in md.items():
                            if mkey in k.lower():
                                v = val
                                break
                    if v is None:
                        continue
                    xs.append(N); ys.append(v)
                if xs:
                    ax.plot(xs, ys, marker="x", label=label)

            ax.set_title(title)
            ax.set_xlabel("sampling steps")
            ax.grid(True, alpha=0.25)

        axes[0].set_ylabel("score")
        axes[0].legend(loc="best")

        fig_path = os.path.join(out_root, "pesq_stoi_vs_steps.png")
        plt.savefig(fig_path, dpi=150)
        plt.close(fig)
        print(f"[SAVED] {fig_path}")

    else:
        # single-panel proxy plot
        plt.figure(figsize=(7, 5))
        for label in curves.keys():
            xs = []
            ys = []
            for N in steps:
                v = results[label][N]["stftmag_mse_vs_teacherref"]
                xs.append(N)
                ys.append(v)
            plt.plot(xs, ys, marker="x", label=label)
        plt.xlabel("sampling steps")
        plt.ylabel("STFT-mag MSE vs teacher reference (↓)")
        plt.grid(True, alpha=0.25)
        plt.legend(loc="best")
        fig_path = os.path.join(out_root, "teacher_fidelity_vs_steps.png")
        plt.tight_layout()
        plt.savefig(fig_path, dpi=150)
        plt.close()
        print(f"[SAVED] {fig_path}")


if __name__ == "__main__":
    main()
