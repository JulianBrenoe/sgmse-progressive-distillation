# Adapted from https://github.com/yang-song/score_sde_pytorch/blob/1618ddea340f3e4a2ed7852a0694a809775cf8d0/sampling.py
"""Various sampling methods."""
from scipy import integrate
import math
import torch

from .predictors import Predictor, PredictorRegistry, ReverseDiffusionPredictor
from .correctors import Corrector, CorrectorRegistry


__all__ = [
    'PredictorRegistry', 'CorrectorRegistry', 'Predictor', 'Corrector',
    'get_sampler'
]

def linspace_timegrid(n: int, t_eps: float) -> torch.Tensor:
    """Uniform time grid from 1.0 down to t_eps (exclusive of 0)."""
    # High -> low like diffusion reverse time
    return torch.linspace(1.0, t_eps, steps=n)


def to_flattened_numpy(x):
    """Flatten a torch tensor `x` and convert it to numpy."""
    return x.detach().cpu().numpy().reshape((-1,))


def from_flattened_numpy(x, shape):
    """Form a torch tensor with the given `shape` from a flattened numpy array `x`."""
    return torch.from_numpy(x.reshape(shape))


def get_pc_sampler(
    predictor_name, corrector_name, sde, score_fn, y,
    denoise=True, eps=3e-2, snr=0.1, corrector_steps=1, probability_flow: bool = False,
    intermediate=False, **kwargs
):
    """Create a Predictor-Corrector (PC) sampler.

    Args:
        predictor_name: The name of a registered `sampling.Predictor`.
        corrector_name: The name of a registered `sampling.Corrector`.
        sde: An `sdes.SDE` object representing the forward SDE.
        score_fn: A function (typically learned model) that predicts the score.
        y: A `torch.Tensor`, representing the (non-white-)noisy starting point(s) to condition the prior on.
        denoise: If `True`, add one-step denoising to the final samples.
        eps: A `float` number. The reverse-time SDE and ODE are integrated to `epsilon` to avoid numerical issues.
        snr: The SNR to use for the corrector. 0.1 by default, and ignored for `NoneCorrector`.
        N: The number of reverse sampling steps. If `None`, uses the SDE's `N` property by default.

    Returns:
        A sampling function that returns samples and the number of function evaluations during sampling.
    """
    predictor_cls = PredictorRegistry.get_by_name(predictor_name)
    corrector_cls = CorrectorRegistry.get_by_name(corrector_name)
    predictor = predictor_cls(sde, score_fn, probability_flow=probability_flow)
    corrector = corrector_cls(sde, score_fn, snr=snr, n_steps=corrector_steps)

    def pc_sampler():
        """The PC sampler function."""
        with torch.no_grad():
            #if init_x is not None:
            #    xt = init_x.to(y.device)
            #else:
            xt = sde.prior_sampling(y.shape, y).to(y.device)
            timesteps = torch.linspace(sde.T, eps, sde.N, device=y.device)
            for i in range(sde.N):
                t = timesteps[i]
                if i != len(timesteps) - 1:
                    stepsize = t - timesteps[i+1]
                else:
                    stepsize = timesteps[-1] # from eps to 0
                vec_t = torch.ones(y.shape[0], device=y.device) * t
                xt, xt_mean = corrector.update_fn(xt, y, vec_t)
                xt, xt_mean = predictor.update_fn(xt, y, vec_t, stepsize)
            x_result = xt_mean if denoise else xt
            ns = sde.N * (corrector.n_steps + 1)
            return x_result, ns
    
    return pc_sampler

# ... keep your existing stuff ...

def get_pd_sampler(sde, score_fn, y, N=None, eps=3e-2, denoise=True, **kwargs):
    """
    Deterministic DDIM / Progressive-Distillation-style sampler.

    Args:
        sde:      SDE object (e.g. OUVESDE) with attributes T, N, etc.
        score_fn: callable (x, y, t) -> score.
        y:        conditioning tensor, same as in PC sampler (B, C, F, T).
        N:        number of reverse steps (if None, use sde.N).
        eps:      minimum time t_eps (same as in training).
        denoise:  if True, apply one last implied_clean step to get x_0.

    Returns:
        pd_sampler() -> (x, nfe)
    """
    device = y.device
    if N is None:
        N = getattr(sde, "N", 30)
    N_effective = N

    # Optionally let the SDE "know" about this N, like in PC sampler
    try:
        sde = sde.copy()
        sde.N = N_effective
    except Exception:
        pass

    # --- helpers: these MUST match what you used in Distiller ---

    # Pull schedule params from the SDE where possible
    gamma = getattr(sde, "gamma", 1.0)
    sigma_min = getattr(sde, "sigma_min", 0.01)
    sigma_max = getattr(sde, "sigma_max", 1.0)

    def _expand_like(t_scalar: torch.Tensor, like: torch.Tensor):
        return t_scalar.view(-1, *([1] * (like.ndim - 1)))

    def alpha_t(t: torch.Tensor):
        # t in [0, 1] (same convention as SGMSE)
        return torch.exp(-gamma * t)

    def sigma_t(t: torch.Tensor):
        # Prefer SDE's own marginal_prob_std if available
        if hasattr(sde, "marginal_prob_std"):
            std = sde.marginal_prob_std(t)
            return std
        # Fallback: VE+OU closed form (same as in your Distiller)
        r = math.log(sigma_max / sigma_min)
        t_flat = t.view(-1)
        term = torch.exp(2 * r * t_flat) - torch.exp(-2 * gamma * t_flat)
        sig2 = (sigma_min ** 2) * r * term / (gamma + r)
        sig = sig2.clamp_min(1e-20).sqrt()
        return sig.view_as(t)

    def b_t(y_: torch.Tensor, t: torch.Tensor):
        return _expand_like(1.0 - alpha_t(t), y_) * y_

    def implied_clean(x_t: torch.Tensor, y_: torch.Tensor,
                      t: torch.Tensor, score: torch.Tensor):
        a = alpha_t(t)
        b = b_t(y_, t)
        sig = _expand_like(sigma_t(t), x_t)
        aE = _expand_like(a, x_t)
        return (x_t - b + (sig ** 2) * score) / (aE + 1e-12)

    def ddim_step_centered(x_t: torch.Tensor, y_: torch.Tensor,
                           t: torch.Tensor, s: torch.Tensor,
                           score_t: torch.Tensor):
        a_t = alpha_t(t)
        a_s = alpha_t(s)
        b_t_val = b_t(y_, t)
        b_s_val = b_t(y_, s)
        sig_t = _expand_like(sigma_t(t), x_t)
        sig_s = _expand_like(sigma_t(s), x_t)
        aT = _expand_like(a_t, x_t)
        aS = _expand_like(a_s, x_t)

        xhat = implied_clean(x_t, y_, t, score_t)

        u_t = x_t - b_t_val
        u_s = aS * xhat + (sig_s / (sig_t + 1e-12)) * (u_t - aT * xhat)
        x_s = u_s + b_s_val
        return x_s

    # --- actual sampler ---
    def pd_sampler():
        with torch.no_grad():
            B = y.shape[0]

            # Time grid: same direction & endpoints as PC sampler:
            # torch.linspace(sde.T, eps, N_effective, ...)
            # This gives N_effective points from T down to eps.
            t_grid = torch.linspace(sde.T, eps, N_effective+1, device=device)

            # x_T from the *same prior* as in PC sampler
            x = sde.prior_sampling(y.shape, y).to(device)

            # Roll back T -> eps using DDIM steps over N_effective-1 intervals
            for i in range(N_effective):
                t = t_grid[i]          # current time (starts at T)
                s_ = t_grid[i + 1]     # next time (moves toward eps)
                vec_t = torch.full((B,), t, device=device)
                vec_s = torch.full((B,), s_, device=device)

                score_t = score_fn(x, y, vec_t)
                x = ddim_step_centered(x, y, vec_t, vec_s, score_t)

            nfe = N_effective - 1

            # Optional: project to x_0 using implied_clean at t = eps
            if denoise:
                t_eps_vec = torch.full((B,), eps, device=device)
                score_eps = score_fn(x, y, t_eps_vec)
                x = implied_clean(x, y, t_eps_vec, score_eps)
                nfe += 1

            return x, nfe

    return pd_sampler



def get_ode_sampler(
    sde, score_fn, y, inverse_scaler=None,
    denoise=True, rtol=1e-5, atol=1e-5,
    method='RK45', eps=3e-2, device=None, **kwargs
):
    """Probability flow ODE sampler with the black-box ODE solver.

    Notes:
      - `device` arg is kept for API compatibility but is ignored in favor of `y.device`.
      - All tensors are moved to the same device as `y` (CPU on your machine).
    """
    # Build the predictor and reverse SDE once
    predictor = ReverseDiffusionPredictor(sde, score_fn, probability_flow=False)
    rsde = sde.reverse(score_fn, probability_flow=True)

    def denoise_update_fn(x):
        vec_eps = torch.ones(x.shape[0], device=x.device) * eps
        _, x = predictor.update_fn(x, y, vec_eps)
        return x

    def drift_fn(x, y, t):
        """Drift function of the probability flow ODE."""
        return rsde.sde(x, y, t)[0]

    def ode_sampler(z=None, **_kwargs):
        """The probability flow ODE sampler with black-box ODE solver."""
        with torch.no_grad():
            # Always follow the input's device
            local_device = y.device

            # Sample the initial state from the prior, on the correct device
            x0 = sde.prior_sampling(y.shape, y).to(local_device)

            def ode_func(t, x_flat):
                # x_flat is a numpy array (from solve_ivp); restore torch tensor on local_device
                x_t = from_flattened_numpy(x_flat, y.shape).to(local_device).type(torch.complex64)
                vec_t = torch.ones(y.shape[0], device=x_t.device) * t
                drift = drift_fn(x_t, y, vec_t)
                return to_flattened_numpy(drift)

            # Solve the ODE from T down to eps
            sol = integrate.solve_ivp(
                ode_func, (sde.T, eps), to_flattened_numpy(x0),
                rtol=rtol, atol=atol, method=method, **kwargs
            )
            nfe = sol.nfev

            # Take the final state and bring it back to torch on the correct device
            x = torch.from_numpy(sol.y[:, -1]).reshape(y.shape).to(local_device).type(torch.complex64)

            # Optional denoising step (one predictor step without noise)
            if denoise:
                x = denoise_update_fn(x)

            if inverse_scaler is not None:
                x = inverse_scaler(x)

            return x, nfe

    return ode_sampler

def get_sb_sampler(sde, model, y, eps=1e-4, n_steps=50, sampler_type="ode", **kwargs):
    # adapted from https://github.com/NVIDIA/NeMo/blob/78357ae99ff2cf9f179f53fbcb02c88a5a67defb/nemo/collections/audio/parts/submodules/schroedinger_bridge.py#L382
    def sde_sampler():
        """The SB-SDE sampler function."""
        with torch.no_grad():
            xt = y[:, [0], :, :] # special case for storm_2ch
            time_steps = torch.linspace(sde.T, eps, sde.N + 1, device=y.device)

            # Initial values
            time_prev = time_steps[0] * torch.ones(xt.shape[0], device=xt.device)
            sigma_prev, sigma_T, sigma_bar_prev, alpha_prev, alpha_T, alpha_bar_prev = sde._sigmas_alphas(time_prev)

            for t in time_steps[1:]:
                # Prepare time steps for the whole batch
                time = t * torch.ones(xt.shape[0], device=xt.device)

                # Get noise schedule for current time
                sigma_t, sigma_T, sigma_bart, alpha_t, alpha_T, alpha_bart = sde._sigmas_alphas(time)

                # Run DNN
                current_estimate = model(xt, y, time)

                # Calculate scaling for the first-order discretization from the paper
                weight_prev = alpha_t * sigma_t**2 / (alpha_prev * sigma_prev**2 + sde.eps)
                tmp = 1 - sigma_t**2 / (sigma_prev**2 + sde.eps)
                weight_estimate = alpha_t * tmp
                weight_z = alpha_t * sigma_t * torch.sqrt(tmp)

                # View as [B, C, D, T]
                weight_prev = weight_prev[:, None, None, None]
                weight_estimate = weight_estimate[:, None, None, None]
                weight_z = weight_z[:, None, None, None]

                # Random sample
                z_norm = torch.randn_like(xt)
                
                if t == time_steps[-1]:
                    weight_z = 0.0

                # Update state: weighted sum of previous state, current estimate and noise
                xt = weight_prev * xt + weight_estimate * current_estimate + weight_z * z_norm

                # Save previous values
                time_prev = time
                alpha_prev = alpha_t
                sigma_prev = sigma_t
                sigma_bar_prev = sigma_bart

            return xt, n_steps

    def ode_sampler():
        """The SB-ODE sampler function."""
        with torch.no_grad():
            xt = y
            time_steps = torch.linspace(sde.T, eps, sde.N + 1, device=y.device)

            # Initial values
            time_prev = time_steps[0] * torch.ones(xt.shape[0], device=xt.device)
            sigma_prev, sigma_T, sigma_bar_prev, alpha_prev, alpha_T, alpha_bar_prev = sde._sigmas_alphas(time_prev)

            for t in time_steps[1:]:
                # Prepare time steps for the whole batch
                time = t * torch.ones(xt.shape[0], device=xt.device)

                # Get noise schedule for current time
                sigma_t, sigma_T, sigma_bart, alpha_t, alpha_T, alpha_bart = sde._sigmas_alphas(time)

                # Run DNN
                current_estimate = model(xt, y, time)

                # Calculate scaling for the first-order discretization from the paper
                weight_prev = alpha_t * sigma_t * sigma_bart / (alpha_prev * sigma_prev * sigma_bar_prev + sde.eps)
                weight_estimate = (
                    alpha_t
                    / (sigma_T**2 + sde.eps)
                    * (sigma_bart**2 - sigma_bar_prev * sigma_t * sigma_bart / (sigma_prev + sde.eps))
                )
                weight_prior_mean = (
                    alpha_t
                    / (alpha_T * sigma_T**2 + sde.eps)
                    * (sigma_t**2 - sigma_prev * sigma_t * sigma_bart / (sigma_bar_prev + sde.eps))
                )

                # View as [B, C, D, T]
                weight_prev = weight_prev[:, None, None, None]
                weight_estimate = weight_estimate[:, None, None, None]
                weight_prior_mean = weight_prior_mean[:, None, None, None]

                # Update state: weighted sum of previous state, current estimate and prior
                xt = weight_prev * xt + weight_estimate * current_estimate + weight_prior_mean * y

                # Save previous values
                time_prev = time
                alpha_prev = alpha_t
                sigma_prev = sigma_t
                sigma_bar_prev = sigma_bart

            return xt, n_steps
    
    if sampler_type == "sde":
        return sde_sampler
    elif sampler_type == "ode":
        return ode_sampler
    else:
        raise ValueError("Invalid type. Choose 'ode' or 'sde'.")
