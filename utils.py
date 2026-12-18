import torch
import torch.nn.functional as F


def get_detail_component_variance_kernel(gaussian_filter):
    """
    Return the kernel for computing the noise variance of detail componnent.
    """
    g = gaussian_filter.seq[1].weight.detach()  # shape: (1, 1, 11, 11)

    h = torch.zeros_like(g)
    kh, kw = g.shape[-2:]
    h[:, :, kh // 2, kw // 2] = 1.0

    h = h - g
    h2 = h ** 2
    return h2

def estimate_detail_noise_variance(
    samplesLR,
    expotime,
    gaussian_filter,
    a,
    c,
    signal_for_noise="observation",
    base=None,
    eps=1e-12,
):
    """
    Estimate noise variance in the detail component.

    samplesLR:
        B,T,H,W, noisy LR before exposure normalization: bar{y}.

    expotime:
        B,T or B,T,1,1.

    signal_for_noise:
        used for estimate the noise. In theory, we should use clean signal (or reconstruction), while we begin with degradation or base component.
        "observation": use samplesLR = bar{y}
        "base": use precomputed base = G(samplesLR / expotime)
    """
    device = samplesLR.device

    if expotime.ndim == 2:
        expotime = expotime[:, :, None, None]
    expotime = expotime.to(device)

    if signal_for_noise in ("observation", "obs"):
        # Var(bar n) = a * bar y + c
        var_bar = a * torch.clamp(samplesLR, min=0.0) + c

        # y = bar y / e, so Var(n/e) = Var(n) / e^2
        var_norm = var_bar / (expotime ** 2)

    elif signal_for_noise == "base":
        if base is None:
            raise ValueError("base must be provided when signal_for_noise='base'.")

        # base ≈ x, where x = bar y / e is exposure-normalized clean signal
        # Var(n/e) = (a * e * x + c) / e^2 = a*x/e + c/e^2
        var_norm = a * torch.clamp(base, min=0.0) / expotime + c / (expotime ** 2)

    else:
        raise ValueError(f"Unknown signal_for_noise: {signal_for_noise}")

    h2 = get_detail_component_variance_kernel(gaussian_filter).to(device)

    B, T, H, W = var_norm.shape
    var_norm_flat = var_norm.reshape(B * T, 1, H, W)

    var_norm_pad = F.pad(var_norm_flat, (5, 5, 5, 5), mode="reflect")
    var_detail = F.conv2d(var_norm_pad, h2)
    var_detail = var_detail.reshape(B, T, H, W)

    return torch.clamp(var_detail, min=eps)


def estimate_detail_noise_variance_from_xproxy(
    x_proxy,
    expotime,
    gaussian_filter,
    a,
    c,
    eps=1e-12,
):
    """
    Estimate detail-component observation noise variance using a clean-image proxy.

    x_proxy:
        B,1,H,W. Proxy for exposure-normalized clean image x.

    expotime:
        B,1 or B,1,1,1.

    Returns:
        obs_var_detail: B,1,H,W
    """
    device = x_proxy.device

    if expotime.ndim == 2:
        expotime = expotime[:, :, None, None]
    expotime = expotime.to(device)

    # Since x_proxy approximates x, and the noise model is
    # Var(n) = a * (e x) + c,
    # after exposure normalization:
    # Var(n/e) = a*x/e + c/e^2.
    var_norm = (
        a * torch.clamp(x_proxy, min=0.0) / expotime
        + c / (expotime ** 2)
    )

    h2 = get_detail_component_variance_kernel(gaussian_filter).to(device)

    B, T, H, W = var_norm.shape
    var_norm_flat = var_norm.reshape(B * T, 1, H, W)

    var_norm_pad = F.pad(var_norm_flat, (5, 5, 5, 5), mode="reflect")
    obs_var_detail = F.conv2d(var_norm_pad, h2)

    obs_var_detail = obs_var_detail.reshape(B, T, H, W)

    return torch.clamp(obs_var_detail, min=eps)