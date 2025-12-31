from __future__ import annotations
"""
Created on Wed Sep 17 16:59:54 2025

@author: Julia
"""


import faulthandler, sys 
faulthandler.enable(file=sys.stderr, all_threads=True) # crash log enabler

import os
import math
import argparse
from dataclasses import dataclass
from typing import Tuple
import gc
import copy


os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:128"

import torch
import pytorch_lightning as pl
torch.autograd.set_detect_anomaly(True)
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchaudio
from torch.utils.data import Dataset, DataLoader

# Import SGMSE bits
from sgmse.model import ScoreModel
from sgmse.util.other import pad_spec

#####################################
# Debug memory
#####################################
import contextlib, time

def _fmt_bytes(b):
    for unit in ['B','KB','MB','GB','TB']:
        if b < 1024: return f"{b:.1f}{unit}"
        b /= 1024
    return f"{b:.1f}PB"

@contextlib.contextmanager
def cuda_mem(label: str, sync: bool = True):
    if not torch.cuda.is_available():
        yield
        return
    if sync: torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    a0 = torch.cuda.memory_allocated()
    r0 = torch.cuda.memory_reserved()
    t0 = time.time()
    try:
        yield
    finally:
        if sync: torch.cuda.synchronize()
        a1 = torch.cuda.memory_allocated()
        r1 = torch.cuda.memory_reserved()
        peak = torch.cuda.max_memory_allocated()
        dt = time.time() - t0
        print(f"[MEM] {label:>20s} | alloc Δ {_fmt_bytes(a1-a0)} | reserve Δ {_fmt_bytes(r1-r0)} | peak {_fmt_bytes(peak)} | {dt*1000:.1f} ms")

# -------------------------
# Small utils / schedules
# -------------------------
@dataclass
class DistillConfig:
    N_teacher: int = 30           # teacher reverse steps
    N_student: int = 4            # target student steps for this stage
    snr: float = 0.5              # PC-ALD SNR (VB-DEMAND default)
    corrector_steps: int = 1
    t_eps: float = 0.03           # Last time step that we stop at
    # optimization
    lr: float = 2e-4              # Think of gradient decent step size
    weight_decay: float = 0.0     # Regulization perameter


def linspace_timegrid(n: int, t_eps: float) -> torch.Tensor:
    """Uniform time grid from 1.0 down to t_eps (exclusive of 0)."""
    # High -> low like diffusion reverse time
    return torch.linspace(1.0, t_eps, steps=n + 1)


# -------------------------
# Teacher sampler wrapper
# -------------------------
class TeacherWrapper(nn.Module):
    def __init__(self, ckpt: str, device: str = "cpu", t_eps: float = 0.03,
                 snr: float = 0.5, corrector_steps: int = 1):
        super().__init__()
        self.model: ScoreModel = ScoreModel.load_from_checkpoint(ckpt, map_location=device)
        self.model.eval()
        self.model.t_eps = t_eps
        self.device = torch.device(device)
        self.snr = snr
        self.corrector_steps = corrector_steps
        for p in self.model.parameters():
            p.requires_grad_(False)

    # ------- new utilities -------
    def load_state_dict_into_model(self, state_dict: dict, strict: bool = False):
        """Replace teacher weights in-place (e.g., promote student->teacher)."""
        self.model.load_state_dict(state_dict, strict=strict)
        self.model.to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def get_state_dict(self) -> dict:
        """Fetch a plain state dict (for promoting or saving)."""
        return self.model.state_dict()

    def save_teacher(self, path: str):
        torch.save({"teacher_state": self.get_state_dict()}, path)

    def promote_from_student(self, student: "StudentModel", use_ema: bool = True):
        """Copy student's (EMA) weights into this teacher (frozen)."""
        if use_ema and hasattr(student, "ema") and (student.ema is not None):
            sd = student.ema.state_dict()
        else:
            sd = student.net.state_dict()
        self.load_state_dict_into_model(sd, strict=False)

# -------------------------
# Student model (same arch)
# -------------------------
class StudentModel(nn.Module):
    def __init__(self, ckpt_path: str, device: str = "cpu", use_ema: bool = True, ema_decay: float = 0.999):
        super().__init__()
        # Clone architecture; init from teacher weights (optionally).
        # Create a fully independent copy by loading the same checkpoint again
        self.device = torch.device(device)
        self.net: ScoreModel = ScoreModel.load_from_checkpoint(ckpt_path, map_location=device)
        for p in self.net.parameters():
            p.requires_grad_(True)

        # optional EMA copy of student
        self.ema = copy.deepcopy(self.net).to(self.device).eval() if use_ema else None
        self.ema_decay = ema_decay

    def forward(self, *args, **kwargs):
        return self.net(*args, **kwargs)

    # ------- new utilities -------
    @torch.no_grad()
    def update_ema(self):
        if self.ema is None: return
        d = self.ema_decay
        for p_ema, p in zip(self.ema.parameters(), self.net.parameters()):
            p_ema.data.mul_(d).add_((1.0 - d) * p.data)

    def state_dict(self, *args, **kwargs):
        return self.net.state_dict(*args, **kwargs)

    def ema_state_dict(self):
        return None if self.ema is None else self.ema.state_dict()

    def save_student(self, path: str, optimizer: torch.optim.Optimizer | None = None):
        ckpt = {
            "student_state": self.state_dict(),
            "cfg": getattr(self, "cfg", None)
        }
        if optimizer is not None:
            ckpt["optimizer_state"] = optimizer.state_dict()
        if self.ema is not None:
            ckpt["student_ema_state"] = self.ema_state_dict()
        torch.save(ckpt, path)

    def reinit_from_teacher(self, teacher: TeacherWrapper):
        """Hard-reset student weights from current teacher (next PD stage)."""
        self.net.load_state_dict(teacher.get_state_dict(), strict=False)
        #self.net.to(self.device).train()
        for p in self.net.parameters():
            p.requires_grad_(True)
        if self.ema is not None:
            # reset EMA to new student weights
            self.ema.load_state_dict(self.net.state_dict(), strict=True)
            self.ema.eval()


# -------------------------
# Dummy dataset for dry-run
# -------------------------
class DummySpeechEnhancementDataset(Dataset):
    def __init__(self, n: int = 10, T: int = 16000):
        super().__init__()
        self.n = n
        self.T = T

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        # Fake mono waveform and its noisy conditioning; shapes: (1, T)
        clean = torch.randn(1, self.T)
        noise = 0.3 * torch.randn(1, self.T)
        noisy = (clean + noise).clamp(-1, 1)
        return noisy, clean
    
# -------------------------
# VoiceBankDemand data set for actual training
# -------------------------
class VoiceBankDemandPairedDataset(Dataset):
    def __init__(self, noisy_dir, clean_dir, target_sr=16000, max_seconds=8):
        super().__init__()
        self.noisy_dir = noisy_dir
        self.clean_dir = clean_dir
        self.target_sr = target_sr
        self.max_seconds = float(max_seconds) if max_seconds is not None else None

        # Map basename -> fullpath for clean files
        clean_map = {}
        for root, _, filenames in os.walk(clean_dir):
            for fname in filenames:
                if fname.lower().endswith(".wav"):
                    clean_map[fname] = os.path.join(root, fname)

        pairs = []
        skipped = 0
        missing = 0

        for root, _, filenames in os.walk(noisy_dir):
            for fname in filenames:
                if not fname.lower().endswith(".wav"):
                    continue
                noisy_path = os.path.join(root, fname)
                clean_path = clean_map.get(fname, None)
                if clean_path is None:
                    missing += 1
                    continue

                # duration filter based on noisy (fast path)
                if self.max_seconds is not None:
                    duration = None
                    try:
                        info = torchaudio.info(noisy_path)
                        frames = getattr(info, "num_frames", None) or getattr(info, "frames", None)
                        sr = getattr(info, "sample_rate", None) or getattr(info, "samplerate", None)
                        if frames is not None and sr is not None:
                            duration = frames / float(sr)
                    except Exception:
                        duration = None

                    if duration is None:
                        wav, sr = torchaudio.load(noisy_path)
                        duration = wav.shape[-1] / float(sr)

                    if duration > self.max_seconds:
                        skipped += 1
                        continue

                pairs.append((noisy_path, clean_path))

        pairs.sort(key=lambda x: os.path.basename(x[0]))
        self.pairs = pairs

        print(f"[INFO] Paired files: {len(self.pairs)} "
              f"(missing clean: {missing}, skipped long: {skipped})")

    def __len__(self):
        return len(self.pairs)

    def _load(self, path):
        wav, sr = torchaudio.load(path)  # (C,T)
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sr != self.target_sr:
            wav = torchaudio.functional.resample(wav, sr, self.target_sr)
        return wav  # (1,T)

    def __getitem__(self, idx):
        noisy_path, clean_path = self.pairs[idx]
        noisy = self._load(noisy_path)
        clean = self._load(clean_path)
        return noisy, clean
    
def collate_pad(batch):
    """
    Pads all waveforms in the batch to the length of the longest sample.

    Args:
        batch: list of tuples (noisy, clean_placeholder)
    Returns:
        noisy_batch: Tensor (B, 1, max_len)
        clean_batch: Tensor (B, 1, max_len) <- not used in distillation
    """
    noisy_list, clean_list = zip(*batch)

    # Find max length in this batch
    max_len = max(x.shape[-1] for x in noisy_list)

    # Pad noisy and clean tensors to max_len
    noisy_padded = [F.pad(x, (0, max_len - x.shape[-1])) for x in noisy_list]
    clean_padded = [F.pad(x, (0, max_len - x.shape[-1])) for x in clean_list]

    # Stack into batch tensors
    noisy_batch = torch.stack(noisy_padded, dim=0)
    clean_batch = torch.stack(clean_padded, dim=0)

    return noisy_batch, clean_batch



def stft_and_condition(model: ScoreModel, y: torch.Tensor, pad_mode: str = "reflection"):
    """
    Mono input only.
    Ensures STFT output has shape (B, 1, F, T) before being passed on.
    Returns:
        Y: (B, 1, F, T)  # complex-valued (still complex dtype)
        T_orig: original time length
    """
    # --- Ensure input shape (B, T) ---
    if y.ndim == 3:
        # mono channel
        y = y[:, 0, :]
    elif y.ndim != 2:
        raise ValueError(f"Expected (B,T) or (B,1,T), got {tuple(y.shape)}")

    T_orig = y.size(-1)

    # --- STFT ---
    Y = model._stft(y)  # often returns (B, F, T) complex

    # --- Force channel dimension (B,1,F,T) ---
    if Y.ndim == 3:
        Y = Y.unsqueeze(1)
    elif Y.ndim == 4 and Y.shape[1] != 1:
        raise ValueError(f"Expected single channel after STFT, got shape {tuple(Y.shape)}")

    # --- Forward transform (can include normalization/scaling) ---
    Y = model._forward_transform(Y)

    # --- Pad spectrogram (preserves (B,1,F,T)) ---
    Y = pad_spec(Y, mode=pad_mode)

    return Y, T_orig


class GradualSampler:
    def __init__(self, model, sde, snr=0.5, corrector_steps=1):
        """
        model: the student ScoreModel (trainable)
        sde: the SDE object (OUVESDE or SBVESDE)
        snr: signal-to-noise ratio for ALD corrector
        corrector_steps: how many corrector iterations per predictor step
        """
        self.model = model
        self.sde = sde
        self.snr = snr
        self.corrector_steps = corrector_steps

    def score(self, x, t, cond):
        """
        Runs the student's score network at time t, conditioned on Y.
        """
        return self.model._net(x, t, cond)

    def predictor_step(self, x, t, t_next, cond):
        """
        Reverse diffusion predictor step (Euler–Maruyama discretization).
        """
        # Get drift and diffusion from SDE
        drift, diffusion = self.sde.reverse(x, t, self.score(x, t, cond))
        dt = t_next - t
        # Euler–Maruyama update
        x_next = x + drift * dt + diffusion * torch.sqrt(-dt) * torch.randn_like(x)
        return x_next

    def corrector_step(self, x, t, cond):
        """
        Annealed Langevin Dynamics (ALD) step for refinement.
        """
        for _ in range(self.corrector_steps):
            grad = self.score(x, t, cond)
            noise = torch.randn_like(x)
            step_size = self.snr * torch.mean(noise.pow(2)) / torch.mean(grad.pow(2))
            x = x + step_size * grad + torch.sqrt(2 * step_size) * noise
        return x

    def forward(self, Y, N):
        """
        Runs the entire reverse diffusion process using N steps.
        """
        device = Y.device
        shape = (Y.shape[0], Y.shape[1], Y.shape[2], Y.shape[3])  # match STFT shape
        t = torch.ones(Y.shape[0], device=device)  # start at t=1
        x = torch.randn(shape, device=device)      # initial noise

        time_steps = torch.linspace(1.0, self.sde.t_eps, N + 1, device=device)
        for i in range(N):
            t = time_steps[i]
            t_next = time_steps[i + 1]

            # Predictor
            x = self.predictor_step(x, t, t_next, Y)

            # Corrector
            x = self.corrector_step(x, t_next, Y)

        return x


# -------------------------
# Distillation trainer loop
# -------------------------

class Distiller:
    def __init__(self, teacher_ckpt: str, device: str = "cpu", cfg=None):
        """
        Progressive Distillation trainer:
          - Teacher: frozen score model
          - Student: trainable score model (same arch)
          - Loss: PD Eq. (43) target in centered latent, score-param MSE
        """
        assert cfg is not None, "Pass a DistillConfig instance as cfg"
        self.device = torch.device(device)
        self.cfg = cfg

        # Teacher (frozen) and Student (trainable)
        self.teacher = TeacherWrapper(
            teacher_ckpt, device=device,
            t_eps=cfg.t_eps, snr=cfg.snr, corrector_steps=cfg.corrector_steps
        )
        self.student = StudentModel(teacher_ckpt, device=device).to(self.device)
        self.student.train()

        self.optim = optim.Adam(
            self.student.net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
        self.pad_mode = "reflection" if self.teacher.model.backbone in ("ncsnpp_v2", "ncsnpp_48k") else "zero_pad"

        # Time grids are INCLUSIVE (length = N+1): indices 0..N
        self.t_teacher = linspace_timegrid(cfg.N_teacher, cfg.t_eps).to(self.device)   # [N_T+1]
        self.t_student = linspace_timegrid(cfg.N_student, cfg.t_eps).to(self.device)   # [N_S+1]

        # PD requires teacher to have 2 sub-steps per student step
        assert self.cfg.N_teacher == 2 * self.cfg.N_student, \
            f"N_teacher ({self.cfg.N_teacher}) must equal 2 * N_student ({self.cfg.N_student})"

        # SDE / schedule params (pull from model if present; else fallback to cfg/defaults)
        self.sde = getattr(self.student.net, "sde", None)
        self.gamma = getattr(self.sde, "gamma", getattr(cfg, "gamma", 1.0))
        self.sigma_min = getattr(self.sde, "sigma_min", getattr(cfg, "sigma_min", 0.01))
        self.sigma_max = getattr(self.sde, "sigma_max", getattr(cfg, "sigma_max", 1.0))

        # Store data for ploting:
        self.metrics = {"iter": [], "train_loss": [], "eval_fixed": []}
    # ---------------------
    # Small broadcasting util
    # ---------------------
    @staticmethod
    def _expand_like(t_scalar: torch.Tensor, like: torch.Tensor):
        """Expand a (B,) time tensor to broadcast over 'like' (B, C, …)."""
        return t_scalar.view(-1, *([1] * (like.ndim - 1)))
    
    def _to_ri(self, x: torch.Tensor) -> torch.Tensor:
        """
        Ensure tensor is real-valued with 2 channels [Re, Im] on dim=1.
        - If complex (B,1,F,T) -> (B,2,F,T) via cat([real, imag], dim=1).
        - If real (B,2,F,T) -> return as float.
        - If real (B,1,F,T) -> raise (ambiguous); fix upstream to provide complex or RI-2ch.
        """
        if torch.is_complex(x):
            return torch.cat([x.real, x.imag], dim=1).float()
        if x.dtype.is_floating_point:
            if x.dim() >= 4 and x.shape[1] == 2:
                return x.float()
            if x.dim() >= 4 and x.shape[1] == 1:
                raise RuntimeError(
                    "Found real tensor with 1 channel where 2 (Re,Im) expected. "
                    "Ensure STFT/teacher/student use complex or two real channels."
                )
        return x.float()
    
    def _ri_to_complex(self, x_ri: torch.Tensor) -> torch.Tensor:
        """(B,2,F,T) -> (B,1,F,T) complex."""
        assert x_ri.dim() >= 4 and x_ri.shape[1] == 2, f"RI expected, got {tuple(x_ri.shape)}"
        return torch.complex(x_ri[:, :1, ...], x_ri[:, 1:2, ...])
    
    def _complex_to_ri(self, z: torch.Tensor) -> torch.Tensor:
        """(B,1,F,T) complex -> (B,2,F,T) real."""
        assert torch.is_complex(z), "complex tensor expected"
        return torch.cat([z.real, z.imag], dim=1).float()
    def safe_stft_and_condition(self, noisy_cpu):
        """
        Run STFT on CPU safely. If cuFFT or Torch STFT fails,
        return None to signal 'skip this batch'.
        """
        try:
            # STFT on CPU only (avoids GPU cuFFT instability)
            Y, cond = stft_and_condition(self.teacher.model, noisy_cpu, self.pad_mode)
            return Y, cond

        except Exception as e:
            print(f"[WARNING] STFT failed on this batch: {e}")
            return None, None
    
    def _assert_match_real2(self, a: torch.Tensor, b: torch.Tensor, name_a="a", name_b="b"):
        """Assert both are real floats and same shape."""
        if torch.is_complex(a) or torch.is_complex(b):
            raise RuntimeError(f"{name_a}/{name_b} must be real (float), got complex.")
        if a.shape != b.shape:
            raise RuntimeError(f"Shape mismatch: {name_a} {tuple(a.shape)} vs {name_b} {tuple(b.shape)}")
    # ---------------------
    # Ploting of metrics
    # ---------------------
    def plot_metrics(self, save_png: str = "pd_training.png", save_csv: str = "pd_training.csv"):
        import matplotlib.pyplot as plt
        import csv

        iters = self.metrics["iter"]
        train = self.metrics["train_loss"]
        evals = self.metrics["eval_fixed"]

        # ------------------------------
        # 1) Original CSV: iter / train / eval_fixed
        # ------------------------------
        with open(save_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["iter", "train_loss", "eval_fixed"])
            for i, tr, ev in zip(iters, train, evals):
                w.writerow([i, tr, "" if ev is None else ev])

        # ------------------------------
        # 2) Main loss plot (x = simple index so it looks nice)
        # ------------------------------
        if len(iters) > 0:
            x_idx = list(range(len(iters)))  # 0,1,2,...

            plt.figure()
            plt.plot(x_idx, train, label="train_loss")

            eval_x = [k for k, ev in enumerate(evals) if ev is not None]
            eval_y = [ev for ev in evals if ev is not None]
            if eval_x:
                plt.plot(eval_x, eval_y, label="eval_fixed")

            plt.xlabel("logging step (index)")
            plt.ylabel("loss")
            plt.legend()
            plt.yscale("log")
            plt.tight_layout()
            plt.savefig(save_png, dpi=150)
            plt.close()
            print(f"[saved] plot -> {save_png}, csv -> {save_csv}")
        else:
            print("[plot_metrics] No iters logged, skipping main loss plot.")

        # ------------------------------
        # 3) Per-timestep rel_err
        #    - dense CSV (iteration × steps)
        #    - compressed plot (unique x for each update)
        # ------------------------------
        raw = getattr(self, "rel_err_matrix", None)
        if raw and len(raw) > 0:
            num_iters = len(raw)
            num_ts = len(raw[0])

            # ----- 3a) Build a DENSE copy for CSV (backfill + forward-fill) -----
            mat = [row[:] for row in raw]  # shallow copy of rows

            for t in range(num_ts):
                # find first non-None
                first_val = None
                first_row = None
                for it in range(num_iters):
                    v = mat[it][t]
                    if v is not None:
                        first_val = v
                        first_row = it
                        break

                if first_val is None:
                    # this timestep was never logged; leave as Nones
                    continue

                # Backfill up to the top
                for it in range(0, first_row):
                    mat[it][t] = first_val

                # Forward-fill downwards
                last_val = first_val
                for it in range(first_row, num_iters):
                    if mat[it][t] is None:
                        mat[it][t] = last_val
                    else:
                        last_val = mat[it][t]

            # Write dense CSV: iteration, rel_err_i0, ..., rel_err_i{N-1}
            rel_csv = save_csv.replace(".csv", "_rel_err_dense.csv")
            with open(rel_csv, "w", newline="") as f:
                w = csv.writer(f)
                header = ["iteration"] + [f"rel_err_i{t}" for t in range(num_ts)]
                w.writerow(header)
                for it in range(num_iters):
                    row_vals = [it] + mat[it]
                    w.writerow(row_vals)

            # ----- 3b) Plot with UNIQUE x per step (no repetition) -----
            # For each timestep t, take only the non-None entries from the *raw* matrix
            # and index them by local update index: x_t = 0,1,...,len(values_t)-1
            rel_png = save_png.replace(".png", "_rel_err_steps.png")
            plt.figure()

            for t in range(num_ts):
                ys_t = [raw[it][t] for it in range(num_iters) if raw[it][t] is not None]
                if not ys_t:
                    continue  # this timestep never updated
                xs_t = list(range(len(ys_t)))  # local update index for timestep t
                plt.plot(xs_t, ys_t, label=f"i={t}")

            plt.yscale("log")
            plt.xlabel("update index per timestep (≈ n_iter / n_steps)")
            plt.ylabel("relative error (student vs PD target)")
            plt.legend(ncol=2, fontsize=7)
            plt.tight_layout()
            plt.savefig(rel_png, dpi=150)
            plt.close()
            print(f"[saved] per-timestep rel_err plot (compressed x) -> {rel_png}, csv -> {rel_csv}")
        else:
            print("[plot_metrics] No rel_err_matrix found, skipping per-timestep rel_err plot.")

    # ---------------------
    # SGMSE schedules
    # ---------------------
    def alpha_t(self, t: torch.Tensor):
        # t in [0,1]
        return torch.exp(-self.gamma * t)

    def b_t(self, y: torch.Tensor, t: torch.Tensor):
        # b_t(y) = (1 - alpha_t) * y
        return self._expand_like(1.0 - self.alpha_t(t), y) * y

    def sigma_t(self, t: torch.Tensor):
        """
        Forward marginal std at time t.
        Prefer model's marginal_prob_std if available; else use closed-form VE+OU result.
        """
        if (self.sde is not None) and hasattr(self.sde, "marginal_prob_std"):
            std = self.sde.marginal_prob_std(t)
            return self._expand_like(std, self._dummy_like_for_expand(std))
        # Closed-form:
        r = math.log(self.sigma_max / self.sigma_min)
        t_flat = t.view(-1)
        term = torch.exp(2 * r * t_flat) - torch.exp(-2 * self.gamma * t_flat)
        sig2 = (self.sigma_min ** 2) * r * term / (self.gamma + r)
        sig = sig2.clamp_min(1e-20).sqrt()
        
        return sig.view_as(t)
    
    def teacher_score(self, x_ri: torch.Tensor, y_ri: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Input/Output for Distiller: RI (B,2,F,T) real.
        Inside: convert to complex for the teacher, then back to RI.
        """
        m = self.teacher.model
        x_ri = self._to_ri(x_ri.to(self.device))
        y_ri = self._to_ri(y_ri.to(self.device))
        t    = t.to(self.device)
    
        x_c = self._ri_to_complex(x_ri)  # (B,1,F,T) complex
        y_c = self._ri_to_complex(y_ri)  # (B,1,F,T) complex
        with torch.no_grad():
            out = m(x_c, y_c, t)         # teacher expects complex inputs
        s_ri = self._complex_to_ri(out)   # back to (B,2,F,T) real
    
        if s_ri.shape != x_ri.shape:
            raise RuntimeError(f"Teacher score shape {tuple(s_ri.shape)} != x shape {tuple(x_ri.shape)}")
        return s_ri
    
    def student_score(self, x_ri: torch.Tensor, y_ri: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Same contract as teacher_score: RI in/out; complex inside for the model.
        """
        x_ri = self._to_ri(x_ri.to(self.device))
        y_ri = self._to_ri(y_ri.to(self.device))
        t    = t.to(self.device)
    
        x_c = self._ri_to_complex(x_ri)
        y_c = self._ri_to_complex(y_ri)
        out = self.student.net(x_c, y_c, t)      # student has same backbone API
        s_ri = self._complex_to_ri(out)
    
        if s_ri.shape != x_ri.shape:
            raise RuntimeError(f"Student score shape {tuple(s_ri.shape)} != x shape {tuple(x_ri.shape)}")
        return s_ri

    def _dummy_like_for_expand(self, t_scalar: torch.Tensor):
        # helper for marginal_prob_std(): we only need shape (B,), broadcast happens later with real tensors
        return t_scalar

    def implied_clean(self, x_t: torch.Tensor, y: torch.Tensor, t: torch.Tensor, score: torch.Tensor):
        """
        \hat x_clean = (x_t - b_t(y) + sigma_t^2 * s_theta(x_t,y,t)) / alpha_t
        """
        a = self.alpha_t(t)
        b = self.b_t(y, t)
        sig = self._expand_like(self.sigma_t(t), x_t)
        aE = self._expand_like(a, x_t)
        return (x_t - b + (sig ** 2) * score) / (aE + 1e-12)

    def ddim_step_centered(self, x_t: torch.Tensor, y: torch.Tensor,
                           t: torch.Tensor, s: torch.Tensor,
                           score_t: torch.Tensor):
        """
        Inputs:
          x_t: state at time t (B, …)
          y:   conditioning (B, …)
          t:   (B,) current time
          s:   (B,) next time (prime or double-prime)
          score_t: teacher score s_theta(x_t, y, t)
        Returns:
          x_s (state at s), and (u_t, u_s, xhat_clean)
        """
        a_t = self.alpha_t(t); a_s = self.alpha_t(s)
        b_t = self.b_t(y, t);  b_s = self.b_t(y, s)
        sig_t = self._expand_like(self.sigma_t(t), x_t)
        sig_s = self._expand_like(self.sigma_t(s), x_t)
        aT = self._expand_like(a_t, x_t)
        aS = self._expand_like(a_s, x_t)

        # implied clean from teacher score at time t
        xhat = self.implied_clean(x_t, y, t, score_t)

        # centered latents
        u_t = x_t - b_t
        u_s = aS * xhat + (sig_s / (sig_t + 1e-12)) * (u_t - aT * xhat) #u_t' or u_t'' formula

        x_s = u_s + b_s
        return x_s, (u_t, u_s, xhat)
    
    
    # ---------------------
    # Debuging functions:
    # ---------------------
    
    def _make_fixed_batch(self, loader, B_eval: int = 2):
        """Grab a small, fixed batch and build its conditioning once."""
        self._fixed = {}
        self._fixed['B'] = B_eval
    
        # pull one batch from the loader
        noisy, _ = next(iter(loader))
        noisy = noisy[:B_eval].to(self.device)
    
        # same conditioning path as training
        Y, _ = stft_and_condition(self.teacher.model, noisy, self.pad_mode)
        self._fixed['Y'] = Y.to(self.device)  # keep on device for speed
    
    def eval_stage_mse(self, loader, N_teacher: int, N_student: int,
                   n_batches: int = 1, seed: int = 123):
        """
        Compute PD-style validation metrics at the end of a stage:

            MSE_2v1 = E[ || x_teacher(N_T) - x_teacher(N_S) ||^2 ]
            MSE_2vS = E[ || x_teacher(N_T) - x_student(N_S) ||^2 ]

        where:
        - teacher uses DDIM/PD sampler with N_T and N_S steps
        - student uses DDIM/PD sampler with N_S steps

        We average over `n_batches` batches from `loader`.
        """
        device = self.device

        # ---------------------------------------
        # 0. Debug: teacher vs student.net at entry
        # ---------------------------------------
        print("\n[DEBUG EVAL_STAGE_MSE ENTRY] teacher vs student.net:")
        p_T = next(self.teacher.model.parameters())
        p_S = next(self.student.net.parameters())
        print("  teacher norm:     ", p_T.detach().norm().item())
        print("  student.net norm: ", p_S.detach().norm().item())
        print("  max |teacher - student.net|:",
            (p_T - p_S).abs().max().item())

        teacher_model = self.teacher.model   # Lightning ScoreModel
        student_model = self.student.net     # underlying ScoreModel backbone

        mse_2v1_total = 0.0
        mse_2vS_total = 0.0
        count = 0

        # ---------------------------------------
        # 1. Save RNG and training flags
        # ---------------------------------------
        cpu_state = torch.random.get_rng_state()
        cuda_state = (torch.cuda.get_rng_state_all()
                    if torch.cuda.is_available() else None)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        was_training_teacher = getattr(teacher_model, "training", False)
        was_training_student = getattr(student_model, "training", False)
        teacher_model.eval()
        student_model.eval()

        data_iter = iter(loader)

        # ---------------------------------------
        # 2. Loop over a few batches
        # ---------------------------------------
        with torch.no_grad():
            for _ in range(n_batches):
                try:
                    noisy, _ = next(data_iter)
                except StopIteration:
                    break

                noisy = noisy.to(device)

                # Same conditioning as training / enhancement
                Y_c, _ = stft_and_condition(teacher_model, noisy, self.pad_mode)
                Y_c = Y_c.to(device)

                B = Y_c.shape[0]
                if B == 0:
                    continue

                # Fix per-batch RNG so all samplers see same initial x_T noise
                batch_state = torch.random.get_rng_state()

                # ---------- Teacher full (N_teacher) ----------
                torch.random.set_rng_state(batch_state)
                sampler_T_full = teacher_model.get_pd_sampler(
                    y=Y_c, N=N_teacher, eps=self.cfg.t_eps, denoise=True
                )
                x_T_full, _ = sampler_T_full()

                # ---------- Teacher short (N_student) ----------
                torch.random.set_rng_state(batch_state)
                sampler_T_short = teacher_model.get_pd_sampler(
                    y=Y_c, N=N_student, eps=self.cfg.t_eps, denoise=True
                )
                x_T_short, _ = sampler_T_short()

                # ---------- Student short (N_student) ----------
                torch.random.set_rng_state(batch_state)
                sampler_S_short = student_model.get_pd_sampler(
                    y=Y_c, N=N_student, eps=self.cfg.t_eps, denoise=True
                )
                x_S_short, _ = sampler_S_short()

                # MSE in complex STFT domain
                diff_2v1 = x_T_full - x_T_short
                diff_2vS = x_T_full - x_S_short

                mse_2v1 = (diff_2v1.real**2 + diff_2v1.imag**2).mean().item()
                mse_2vS = (diff_2vS.real**2 + diff_2vS.imag**2).mean().item()

                mse_2v1_total += mse_2v1
                mse_2vS_total += mse_2vS
                count += 1

        # ---------------------------------------
        # 3. Restore training flags and RNG
        # ---------------------------------------
        try:
            teacher_model.train(bool(was_training_teacher))
        except TypeError:
            pass

        try:
            student_model.train(bool(was_training_student))
        except TypeError:
            pass

        torch.random.set_rng_state(cpu_state)
        if torch.cuda.is_available() and cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)

        if count == 0:
            print("[PD VAL] no batches used in eval_stage_mse")
            return float("nan"), float("nan")

        mse_2v1_avg = mse_2v1_total / count
        mse_2vS_avg = mse_2vS_total / count

        print(f"[PD VAL] N_T={N_teacher}, N_S={N_student} -> "
            f"MSE_2v1 (teacher full vs teacher short) = {mse_2v1_avg:.6e}, "
            f"MSE_2vS (teacher full vs student short) = {mse_2vS_avg:.6e}")

        return mse_2v1_avg, mse_2vS_avg

    @torch.no_grad()
    def eval_fixed(self, seed: int = 0, i_value: int = 0) -> float:
        "Deterministic-ish eval: fixed Y, fixed timestep, fixed RNG seed."
        assert hasattr(self, "_fixed") and 'Y' in self._fixed, "Call _make_fixed_batch(loader) first."
        Y = self._fixed['Y']
    
        # Fix randomness so x_T noise is repeatable
        cpu_state = torch.random.get_rng_state()
        cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    
        # Use fixed timestep index for all items
        B = Y.shape[0]
        i_override = torch.full((B,), i_value, device=self.device, dtype=torch.long)
    
        # IMPORTANT: we want eval loss without updating student
        self.student.eval()
        loss = self.distill_step_loss_PD(Y, i_override=i_override).detach().item()
        self.student.train()

        # Cleanup: drop GPU tensors and flush allocator
        del Y, i_override
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

        # restore RNG states
        torch.random.set_rng_state(cpu_state)
        if torch.cuda.is_available():
            torch.cuda.set_rng_state_all(cuda_state)
    
        return loss

    # =========================
    # 2) Distiller: paper-faithful PD step loss (2 teacher steps)
    #    - uses CLEAN as x0 and NOISY as conditioning y
    #    - uses forward noising to sample x_t directly (no rollout from prior)
    # =========================

    def distill_step_loss_PD(
        self,
        Y: torch.Tensor,                 # noisy conditioning STFT
        X_clean: torch.Tensor,           # clean STFT (paired)
        i_vec: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict | None]:

        device = self.device
        Y = self._to_ri(Y.to(device, non_blocking=True))
        X0 = self._to_ri(X_clean.to(device, non_blocking=True))
        B = Y.shape[0]

        debug_teacher_self = False
        debug_log_rel_err  = True

        i = i_vec.to(device).long().view(B)  # (B,)
        # in your training you keep i constant across the batch, good.

        # -------------------------------
        # TEACHER & TARGET (no graph)
        # -------------------------------
        with torch.no_grad():
            t_teacher = self.t_teacher.to(device).float()
            t_i  = t_teacher[2 * i]           # (B,)
            t_p  = t_teacher[2 * i + 1]
            t_pp = t_teacher[2 * i + 2]

            # ----------------------------------------------------------
            # MINIMAL CHANGE:
            # Instead of sampling x_T and jumping T->t_i,
            # directly construct x_{t_i} from CLEAN using forward marginal.
            # ----------------------------------------------------------
            # In your centered form b_0(y)=0, so u0 = x0.
            u0 = X0
            eps = torch.randn_like(u0)

            a_i   = self._expand_like(self.alpha_t(t_i), u0)
            sig_i = self._expand_like(self.sigma_t(t_i), u0)

            u_ti = a_i * u0 + sig_i * eps
            x_ti = u_ti + self.b_t(Y, t_i)

            # ----------------------------------------------------------
            # Everything below stays as you already had it:
            # two teacher DDIM steps: t_i -> t_p -> t_pp
            # ----------------------------------------------------------
            s_ti  = self.teacher_score(x_ti, Y, t_i)
            x_tp, (_u_ti_1, _u_tp, _xhat_ti) = self.ddim_step_centered(x_ti, Y, t_i, t_p, s_ti)

            s_tp  = self.teacher_score(x_tp, Y, t_p)
            x_tpp, (_u_tp2, _u_tpp, _xhat_tp) = self.ddim_step_centered(x_tp, Y, t_p, t_pp, s_tp)

        # ---- build PD target (your Eq. 43) ----
        with torch.no_grad():
            a_pp    = self.alpha_t(t_pp)
            sig_pp  = self.sigma_t(t_pp)
            sig_i_s = self.sigma_t(t_i)

            u_ti   = x_ti  - self.b_t(Y, t_i)
            u_tpp  = x_tpp - self.b_t(Y, t_pp)

            ratio  = self._expand_like(sig_pp / (sig_i_s + 1e-12), u_ti)
            num    = u_tpp - ratio * u_ti
            den    = self._expand_like(
                a_pp - (sig_pp / (sig_i_s + 1e-12)) * self.alpha_t(t_i),
                u_ti,
            )
            x_tilde = num / (den + 1e-12)

            z_target = (u_ti - self._expand_like(self.alpha_t(t_i), u_ti) * x_tilde) / (
                self._expand_like(sig_i_s, u_ti) + 1e-12
            )
            score_target = - z_target / (self._expand_like(sig_i_s, u_ti) + 1e-12)

            # Cast back to fp32 for student
            x_ti = x_ti.to(torch.float32)
            score_target = self._to_ri(score_target.to(torch.float32))

            # free
            del x_tpp, x_tilde, z_target, u_tpp, u_ti, ratio, num, den

        # -------------------------------
        # STUDENT (grad)
        # -------------------------------
        if not debug_teacher_self:
            s_pred = self.student_score(x_ti.detach(), Y, t_i)
        else:
            with torch.no_grad():
                s_pred = self.teacher_score(x_ti, Y, t_i)

        score_target = score_target.float()
        self._assert_match_real2(s_pred, score_target, "s_pred", "score_target")

        loss = F.mse_loss(s_pred, score_target)

        debug_info = None
        if debug_log_rel_err or debug_teacher_self:
            with torch.no_grad():
                s_teacher = self.teacher_score(x_ti, Y, t_i)
                teacher_mse = F.mse_loss(s_teacher, score_target)
                mse  = float(loss.detach())
                norm = float((score_target ** 2).mean() + 1e-8)
                rel_err = mse / norm
                rel_err_teacher = float(teacher_mse.detach()) / norm

                timestep_idx = int(i[0].item())
                debug_info = dict(
                    rel_err=rel_err,
                    rel_err_teacher=rel_err_teacher,
                    timestep_idx=timestep_idx,
                    batch_size=int(Y.shape[0]),
                )

        del s_pred, score_target, x_ti, Y, X0
        return loss, debug_info

    # ---------------------
    # Training loop
    # ---------------------
    def train_loop(self, loader, iters: int = 100, log_every: int = 5,save_data: bool = True, only_first_stage: bool = False):
        self.student.train()
        # build a fixed eval batch once
        self._make_fixed_batch(loader, B_eval=2)

        data_iter = iter(loader)
        epoch = 0
    
        #for it, (noisy, _clean_unused) in enumerate(loader, 1):
        for it in range(1,iters+1):
            # get next batch; when exhausted, start new epoch
            try:
                noisy, _ = next(data_iter)
            except StopIteration:
                epoch += 1
                # if using distributedSampler, you should adcance its epoch:
                if hasattr(loader,"sampler") and hasattr(loader.sampler, "set_epoch"):
                    loader.sampler.set_epoch(epoch)
                data_iter = iter(loader)
                noisy, _ = next(data_iter)

            noisy = noisy.to(self.device)
            Y, _ = stft_and_condition(self.teacher.model, noisy, self.pad_mode)
            Y = Y.to(self.device)

            #Microbaches to lower memory cost:
            accum = 4 # splits batch into 2 microbatches
            Y_chunks = torch.chunk(Y, chunks = accum, dim = 0)
            self.optim.zero_grad(set_to_none=True)
            total = 0.0
            probs = getattr(self, "_pd_timestep_probs", None)
            if probs is not None:
                probs = probs.to(self.device)
                i_idx = torch.multinomial(probs, num_samples=1).item()
            else:
                i_idx = torch.randint(0, self.cfg.N_student, (1,), device=self.device).item()

            for Y_mb in Y_chunks:
                B_mb = Y_mb.shape[0]
                i_vec = torch.full((B_mb,), i_idx, device=self.device, dtype=torch.long)
                loss_mb, _ = self.distill_step_loss_PD(Y_mb, i_vec=i_vec)
                total_print += loss_mb
                
                #Debug print for loss
                #print(f"[it {it}/{iters}] pd_loss={loss_mb.item():.6f}")
                total_print += float(loss_mb.detach())
                if it == 1 and Y_mb.shape[0] > 0:
                    # only print once to avoid spam
                    total_grad = 0.0
                    for p in self.student.parameters():
                        if p.grad is not None:
                            total_grad += p.grad.detach().abs().mean().item()
                    print("[DEBUG] mean |grad| over student params:", total_grad)
                del Y_mb
            total.backward()
            
            # optional: grad clipping for stability while debugging
            #torch.nn.utils.clip_grad_norm_(self.student.parameters(), 1.0)
            

    
            self.optim.step()
            if hasattr(self.student, "update_ema"):
                self.student.update_ema()
    
            # Store data for ploting:
            if save_data:
                self.metrics["iter"].append(it)
                self.metrics["train_loss"].append(total)
    
            # deterministic eval (stable) every few steps
            if it % log_every == 0:
                eval_loss = self.eval_fixed(seed=123, i_value=self.cfg.N_student // 2)  # fixed time step 0
                some_param = next(self.student.net.parameters())
                print("[DEBUG] first student.net param norm:", some_param.detach().norm().item())

                print(f"    [eval fixed] iteration ={it} i={self.cfg.N_student // 2}, seed=123 -> loss={eval_loss:.15f}", flush=True)
                if save_data:  
                    self.metrics["eval_fixed"].append(eval_loss)
                torch.cuda.empty_cache()
            else:
                if save_data:  
                    self.metrics["eval_fixed"].append(None)

            #Debug prints:
            if it == iters:
                print("\n[DEBUG FINAL TRAIN] comparing teacher vs student.net right after training:")
                p_T = next(self.teacher.model.parameters())
                p_S = next(self.student.net.parameters())
                print("  teacher norm:", p_T.detach().norm().item())
                print("  student.net norm:", p_S.detach().norm().item())
                print("  max |teacher - student.net|:", (p_T - p_S).abs().max().item())

            if it >= iters:
                break
    # =========================
    # 3) Distiller: modify run_progressive_distillation to use paired (noisy, clean)
    #    and call distill_step_loss_PD_paper(Y_noisy, X_clean, i_vec)
    # =========================
    def run_progressive_distillation(
        self,
        loader,
        stages,
        iters_per_stage: int,
        checkpoint_path: str,
        save_data: bool = True,
        lr: float = 1e-4,
        weight_decay: float = 0.0,
        only_first_stage: bool = False,
    ):
        """
        Minimal-change progressive distillation loop:
        - Expects loader to yield (noisy_waveform, clean_waveform)
        - Keeps your existing timestep sampling scheme (SNR+1 probs) unchanged
        - ONLY change vs your original loop:
            * compute STFT for BOTH noisy (conditioning) and clean (data)
            * call distill_step_loss_PD(Y_noisy_mb, X_clean_mb, i_vec)
            where distill_step_loss_PD was minimally updated to build x_{t_i} from clean via forward marginal.
        """

        os.makedirs(checkpoint_path, exist_ok=True)

        for k, (N_T, N_S) in enumerate(stages, start=1):
            print(f"\n=== Stage {k}: {N_T} -> {N_S} ===")

            # Update time grids on the distiller
            self.cfg.N_teacher = N_T
            self.cfg.N_student = N_S
            print("[CFG] N_teacher =", self.cfg.N_teacher, "N_student =", self.cfg.N_student)

            self.t_teacher = linspace_timegrid(N_T, self.cfg.t_eps).to(self.device)
            self.t_student = linspace_timegrid(N_S, self.cfg.t_eps).to(self.device)

            # PD requires teacher to have 2 sub-steps per student step
            assert self.cfg.N_teacher == 2 * self.cfg.N_student, \
                f"N_teacher ({self.cfg.N_teacher}) must equal 2 * N_student ({self.cfg.N_student})"

            # (Re)initialize student FROM CURRENT TEACHER
            self.student.reinit_from_teacher(self.teacher)

            # fresh optimizer per stage
            self.optim = torch.optim.Adam(
                self.student.net.parameters(), lr=lr, weight_decay=weight_decay
            )

            # --------- SNR+1 timestep sampling weights (student grid) ----------
            # (KEEP AS YOU HAD IT)
            with torch.no_grad():
                device = self.device
                K = self.cfg.N_student  # e.g. 16
                t_s_nodes = self.t_student.to(device).float()  # shape (K+1,)
                assert t_s_nodes.shape[0] == K + 1, \
                    f"Expected t_student to have K+1={K+1} nodes, got {t_s_nodes.shape[0]}"

                # one weight per *step* => first K nodes
                t_s = t_s_nodes[:-1]  # shape (K,)

                alpha = self.alpha_t(t_s)                      # (K,)
                sigma = self.sigma_t(t_s)                      # (K,)
                snr   = (alpha ** 2) / (sigma ** 2 + 1e-12)    # (K,)
                w     = 1.0 + snr                              # SNR+1 (no truncation)

                probs = (w / w.sum()).detach().cpu()           # (K,)

            self._pd_timestep_probs = probs  # used when sampling i
            print("pd_timestep_probs :", self._pd_timestep_probs)

            # linear LR schedule: lr -> 0 over this stage
            self.scheduler = torch.optim.lr_scheduler.LinearLR(
                self.optim,
                start_factor=1.0,
                end_factor=0.0,
                total_iters=iters_per_stage,
            )

            # ----------------------------------------------------
            # ONE-BATCH OVERFIT TEST / TRAIN LOOP (as in your code)
            # ----------------------------------------------------
            accum = 8  # microbatch split
            print("=== ONE-BATCH OVERFIT TEST ===", flush=True)
            from datetime import datetime
            print(f"Begin training time = {datetime.now().strftime('%H:%M:%S')}")
            start = time.time()

            self.student.train()
            data_iter = iter(loader)
            epoch = 0

            # ensure student starts identical to teacher at this stage
            self.student.reinit_from_teacher(self.teacher)

            # lazy init of matrix for timestep curves
            self.rel_err_matrix = []

            for it in range(iters_per_stage):
                self.optim.zero_grad(set_to_none=True)

                # get next batch; when exhausted, start new epoch
                try:
                    noisy, clean = next(data_iter)   # <-- PAIRED now
                except StopIteration:
                    epoch += 1
                    if hasattr(loader, "sampler") and hasattr(loader.sampler, "set_epoch"):
                        loader.sampler.set_epoch(epoch)
                    data_iter = iter(loader)
                    noisy, clean = next(data_iter)

                # ---- STFT on CPU, with skip-on-error ----
                noisy_cpu = noisy.to("cpu")
                clean_cpu = clean.to("cpu")

                Y, _  = self.safe_stft_and_condition(noisy_cpu)  # conditioning from NOISY
                Xc, _ = self.safe_stft_and_condition(clean_cpu)  # data sample from CLEAN

                if (Y is None) or (Xc is None):
                    print(f"[INFO] Skipping batch at iter {it} due to STFT failure.")
                    continue

                Y  = Y.to(self.device)
                Xc = Xc.to(self.device)

                # Microbatches to lower memory cost:
                try:
                    Y_chunks  = torch.chunk(Y,  chunks=accum, dim=0)
                    Xc_chunks = torch.chunk(Xc, chunks=accum, dim=0)
                except Exception as e:
                    print(f"[INFO] Skipping batch at iter {it} due to chunking failure: {e}")
                    continue

                # ----- SAMPLE SINGLE TIMESTEP INDEX i_idx FOR THIS UPDATE -----
                probs = getattr(self, "_pd_timestep_probs", None)
                if probs is None:
                    print("probs is none")
                    i_idx = torch.randint(0, self.cfg.N_student, (1,), device=self.device).item()
                else:
                    probs = probs.to(self.device)
                    assert probs.shape[0] == self.cfg.N_student
                    i_idx = torch.multinomial(probs, num_samples=1).item()

                total_print = 0.0
                rel_err_sum = 0.0
                rel_teacher_sum = 0.0
                n_mb = 0

                for Y_mb, X_mb in zip(Y_chunks, Xc_chunks):
                    B_mb = Y_mb.shape[0]
                    i_vec = torch.full(
                        (B_mb,),
                        i_idx,
                        device=self.device,
                        dtype=torch.long,
                    )

                    # IMPORTANT: distill_step_loss_PD must now accept (Y_mb, X_mb, i_vec)
                    loss_mb, debug_info = self.distill_step_loss_PD(Y_mb, X_mb, i_vec=i_vec)

                    # keep your original accumulation behavior
                    (loss_mb / accum).backward()
                    total_print += float(loss_mb.detach())

                    if debug_info is not None:
                        rel_err_sum     += debug_info["rel_err"]
                        rel_teacher_sum += debug_info["rel_err_teacher"]
                        n_mb += 1

                    del Y_mb, X_mb

                self.optim.step()
                self.scheduler.step()   # advance LR schedule

                # aggregate rel-err for this UPDATE
                if n_mb > 0:
                    avg_rel_err = rel_err_sum / n_mb
                    avg_rel_teacher = rel_teacher_sum / n_mb
                else:
                    avg_rel_err = 0.0
                    avg_rel_teacher = 0.0

                # store into dense matrix row [None,...,value_at_i,...]
                rel_err_row = [None] * self.cfg.N_student
                rel_err_row[i_idx] = avg_rel_err
                self.rel_err_matrix.append(rel_err_row)

                current_lr = self.optim.param_groups[0]["lr"]
                print(
                    f"[Debug] it={it}, i={i_idx}, "
                    f"rel_teacher={avg_rel_teacher:.3e}, rel_student={avg_rel_err:.3e}, "
                    f"lr={current_lr:.3e}",
                    flush=True,
                )

                if it % 20 == 0:
                    print(f"[ONE-BATCH] it={it} total_loss={total_print:.6e}", flush=True)

                if it == 20:
                    first_iter_time = (time.time() - start) / 20
                    est_total = (first_iter_time * iters_per_stage) / 3600
                    print(f"Estimated total time for stage {k}: {est_total:.2f} hours")

                # metrics for plotting (keep your existing semantics)
                if save_data:
                    self.metrics["iter"].append(it)
                    self.metrics["train_loss"].append(avg_rel_err)
                    self.metrics["eval_fixed"].append(None)

                # housekeeping
                del Y, Xc, noisy, clean, noisy_cpu, clean_cpu
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()

            # ----------------------------------------------------
            # Save checkpoints after this stage
            # ----------------------------------------------------
            pt_path = os.path.join(checkpoint_path, f"student_stage{k}_{N_T}to{N_S}.pt")
            self.student.save_student(pt_path, optimizer=self.optim)

            sd = self.student.ema_state_dict() or self.student.state_dict()
            sd_cpu = {kk: vv.detach().cpu() for kk, vv in sd.items()}

            ckpt_dict = {
                "state_dict": sd_cpu,
                "pytorch-lightning_version": pl.__version__,
                "hyper_parameters": getattr(self.student.net, "hparams", None),
                "epoch": 0,
                "global_step": 0,
            }

            ckpt_path = os.path.join(checkpoint_path, f"student_stage{k}_{N_T}to{N_S}.ckpt")
            torch.save(ckpt_dict, ckpt_path)
            print(f"[CKPT] saved Lightning checkpoint -> {ckpt_path}")
            print(f"[PT]   saved student bundle      -> {pt_path}")

            print("\n[INFO] Done training, plotting metrics!")
            if save_data:
                self.plot_metrics(
                    save_png=f"pd_training {N_T} -> {N_S}.png",
                    save_csv=f"pd_training {N_T} -> {N_S}.csv",
                )

            # ----------------------------------------------------
            # PD validation: teacher vs student (your existing function)
            # ----------------------------------------------------
            try:
                mse_2v1, mse_2vS = self.eval_stage_mse(
                    loader,
                    N_teacher=N_T,
                    N_student=N_S,
                    n_batches=accum,
                    seed=123,
                )

                print(
                    f"[STAGE {k} VALIDATION] "
                    f"MSE_2v1={mse_2v1:.6e}, MSE_2vS={mse_2vS:.6e}"
                )
            except Exception as e:
                print(f"[WARN] eval_stage_mse failed: {e}")

            # Promote student -> teacher for next stage (EMA if available)
            self.teacher.promote_from_student(self.student, use_ema=True)

            if only_first_stage:
                break



# -------------------------
# Main (dry-run)
# -------------------------
# =========================
# 1) MAIN: add clean/noisy dirs
# =========================
if __name__ == "__main__":

    p = argparse.ArgumentParser()
    p.add_argument("--teacher_ckpt", type=str, required=True,
                   help="Path to the pretrained teacher checkpoint (.ckpt file).")
    p.add_argument("--device", type=str, default="cpu",
                   help="Device to run on: 'cpu' or 'cuda'.")
    p.add_argument("--batch_size", type=int, default=2,
                   help="Mini-batch size for training.")
    p.add_argument("--iters", type=int, default=10,
                   help="Number of training iterations to run PER STAGE.")
    p.add_argument("--snr", type=float, default=0.5,
                   help="SNR for ALD corrector.")
    p.add_argument("--t_eps", type=float, default=0.03,
                   help="Smallest time step (epsilon) for diffusion process.")
    p.add_argument("--noisy_dir", type=str, required=True,
                   help="Path to folder containing NOISY VoiceBank-DEMAND .wav files.")
    p.add_argument("--clean_dir", type=str, required=True,
                   help="Path to folder containing CLEAN VoiceBank-DEMAND .wav files.")
    p.add_argument("--save_data", action="store_true",
                   help="If set, saves plots/csv for PD training.")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--max_seconds", type=float, default=8.0)
    p.add_argument("--checkpoint_path", type=str, default="Checkpoints")
    p.add_argument("--only_first_stage", action="store_true",
                   help="If set, run only the first stage in `stages` and stop.")

    args = p.parse_args()

    # Configure distillation settings (N_* will be overwritten per stage)
    cfg = DistillConfig(
        N_teacher=32,        # placeholder; overwritten in run_progressive_distillation
        N_student=16,        # placeholder; overwritten in run_progressive_distillation
        snr=args.snr,
        t_eps=args.t_eps
    )

    # Initialize distiller
    distiller = Distiller(teacher_ckpt=args.teacher_ckpt, device=args.device, cfg=cfg)

    # Dataset: paired noisy/clean
    print(f"[INFO] Loading paired dataset\n  noisy: {args.noisy_dir}\n  clean: {args.clean_dir}")
    ds = VoiceBankDemandPairedDataset(
        noisy_dir=args.noisy_dir,
        clean_dir=args.clean_dir,
        target_sr=16000,
        max_seconds=args.max_seconds,
    )
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_pad,
        num_workers=args.num_workers,
        pin_memory=(args.device.startswith("cuda")),
        drop_last=True,  # recommended for stable microbatch splitting
    )

    stages = [(32,16),(16,8),(8,4),(4,2),(2,1)]
    distiller.run_progressive_distillation(
        loader=dl,
        stages=stages,
        iters_per_stage=args.iters,
        checkpoint_path=args.checkpoint_path,
        save_data=args.save_data,
        only_first_stage=args.only_first_stage,
    )

    print("\n[INFO] Scaffold run complete. Next steps:\n"
          "1) Implement multi-stage halving (e.g., 30→15→8→4→2→1) with checkpoints.\n"
          "2) Save distilled model\n"
          "3) Test model performance\n")