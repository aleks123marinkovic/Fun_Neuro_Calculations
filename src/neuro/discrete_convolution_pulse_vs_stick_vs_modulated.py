"""
Discrete convolution of the canonical hemodynamic response function (HRF)
with a selectable input stimulus: a delta impulse, a boxcar pulse, or an
exponential decay.

Designed to be imported into a notebook:

    from hrf_convolution import convolve_hrf

    convolve_hrf("delta")
    convolve_hrf("pulse", onset=3, pulse_width=4, amplitude=1.5)
    convolve_hrf("exp",   onset=2, decay_tau=5, amplitude=2.0)

Every call returns a dict with the raw arrays (t, stim, hrf, conv) so you can
do your own plotting or analysis on top of it.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gamma


def hemodynamic_response(t, peak_delay=6.0, undershoot_delay=16.0,
                         peak_disp=1.0, undershoot_disp=1.0,
                         peak_undershoot_ratio=6.0):
    """
    Canonical SPM-style double-gamma HRF, sampled at times t (seconds, t >= 0).

    Parameters
    ----------
    peak_delay, undershoot_delay : float
        Shape of the positive lobe and the negative undershoot lobe.
    peak_disp, undershoot_disp : float
        Dispersion (width) of each lobe.
    peak_undershoot_ratio : float
        How much smaller the undershoot is relative to the peak.
    """
    peak = gamma.pdf(t, a=peak_delay / peak_disp, scale=peak_disp)
    undershoot = gamma.pdf(t, a=undershoot_delay / undershoot_disp, scale=undershoot_disp)
    return peak - undershoot / peak_undershoot_ratio


def _build_stimulus(name, t, dt, amplitude, onset, pulse_width, decay_tau):
    """Return (stimulus_array, label, is_impulse) for the requested input."""
    stim = np.zeros_like(t)
    name = name.lower()

    if name == "delta":
        # Area-normalized impulse: the single sample carries height
        # amplitude/dt so that its integral equals `amplitude`. This makes the
        # convolution sampling-rate invariant, so the output is exactly
        # amplitude * HRF regardless of tr.
        idx = int(round(onset / dt))
        if 0 <= idx < len(stim):
            stim[idx] = amplitude / dt
        label = f"delta  (onset={onset}s, area={amplitude})"
        return stim, label, True

    if name == "pulse":
        mask = (t >= onset) & (t < onset + pulse_width)
        stim[mask] = amplitude
        label = f"pulse  (onset={onset}s, width={pulse_width}s, amp={amplitude})"
        return stim, label, False

    if name in ("exp", "exponential"):
        mask = t >= onset
        stim[mask] = amplitude * np.exp(-(t[mask] - onset) / decay_tau)
        label = f"exp decay  (onset={onset}s, tau={decay_tau}s, amp={amplitude})"
        return stim, label, False

    raise ValueError(
        f"Unknown stimulus {name!r}. Choose 'delta', 'pulse', or 'exp'."
    )


def convolve_hrf(stimulus="delta", tr=0.1, duration=30.0, hrf_length=32.0,
                 amplitude=1.0, onset=2.0, pulse_width=2.0, decay_tau=3.0,
                 hrf_kwargs=None, plot=True, ax=None):
    """
    Convolve a chosen input stimulus with the canonical HRF.

    Parameters
    ----------
    stimulus : {'delta', 'pulse', 'exp'}
        Which input function to convolve.
    tr : float
        Sampling interval in seconds (acts as the discretization step dt).
    duration : float
        Total length of the time axis in seconds.
    hrf_length : float
        Length of the HRF kernel in seconds.
    amplitude : float
        Height (delta uses this as total area, pulse/exp as peak height).
    onset : float
        Start time of the stimulus in seconds.
    pulse_width : float
        Width of the boxcar pulse in seconds (pulse only).
    decay_tau : float
        Time constant of the exponential decay in seconds (exp only).
    hrf_kwargs : dict, optional
        Extra keyword args forwarded to hemodynamic_response (e.g.
        {'peak_delay': 5, 'peak_undershoot_ratio': 4}).
    plot : bool
        If True, draw stimulus, HRF kernel, and convolved response.
    ax : array of 3 matplotlib axes, optional
        Draw onto these instead of creating a new figure.

    Returns
    -------
    dict with keys: 't', 'stim', 'hrf_t', 'hrf', 'conv', 'label'.
    """
    dt = tr
    hrf_kwargs = hrf_kwargs or {}

    t = np.arange(0.0, duration, dt)
    hrf_t = np.arange(0.0, hrf_length, dt)
    hrf = hemodynamic_response(hrf_t, **hrf_kwargs)

    stim, label, is_impulse = _build_stimulus(
        stimulus, t, dt, amplitude, onset, pulse_width, decay_tau
    )

    # Discrete approximation to the continuous convolution: multiply by dt so
    # the result approximates the integral rather than a raw sample sum, which
    # keeps the output magnitude independent of the sampling rate.
    conv = np.convolve(stim, hrf)[: len(t)] * dt

    result = {
        "t": t, "stim": stim, "hrf_t": hrf_t,
        "hrf": hrf, "conv": conv, "label": label,
    }

    if not plot:
        return result

    if ax is None:
        _, ax = plt.subplots(3, 1, figsize=(9, 7), constrained_layout=True)

    # Top: the input stimulus.
    if is_impulse:
        # Draw the impulse as a stem at display height `amplitude` (it is an
        # area-normalized spike, so its true sample value is amplitude/dt).
        ax[0].stem([onset], [amplitude], basefmt=" ", linefmt="C0-", markerfmt="C0o")
        ax[0].set_ylim(0, amplitude * 1.3)
    else:
        ax[0].plot(t, stim, color="C0")
        ax[0].fill_between(t, stim, color="C0", alpha=0.25)
    ax[0].set_title(f"Input stimulus:  {label}")
    ax[0].set_ylabel("amplitude")

    # Middle: the HRF kernel.
    ax[1].plot(hrf_t, hrf, color="C1")
    ax[1].axhline(0, color="0.6", lw=0.8)
    ax[1].set_title("Hemodynamic response function (kernel)")
    ax[1].set_ylabel("response")

    # Bottom: the convolved BOLD response.
    ax[2].plot(t, conv, color="C2")
    ax[2].axhline(0, color="0.6", lw=0.8)
    ax[2].set_title("Convolved BOLD response  (stimulus * HRF)")
    ax[2].set_ylabel("response")
    ax[2].set_xlabel("time (s)")

    for a in ax:
        a.grid(True, alpha=0.3)

    return result


if __name__ == "__main__":
    # Quick demonstration of all three inputs.
    for kind in ("delta", "pulse", "exp"):
        convolve_hrf(kind)
    plt.show()