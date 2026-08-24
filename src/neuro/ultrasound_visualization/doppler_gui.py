"""
doppler_gui.py
==============

Standalone interactive GUI for the ultrasound Doppler vessel simulator.

Run it with:

    python doppler_gui.py

It opens a Matplotlib window with four live panels (B-mode + color Doppler,
B-mode + power Doppler, the Doppler spectrum at the brightest sample volume, and
the cardiac velocity / vessel-radius waveforms) plus sliders and a Play button
that animates the contracting and expanding vessel through the cardiac cycle.

All maps are estimated from a simulated IQ datacube in doppler_sim.py, so the
color and power Doppler images respond correctly to aliasing, wall filtering,
Doppler angle, ensemble length and so on.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from matplotlib.gridspec import GridSpec

import doppler_sim as ds


# ---------------------------------------------------------------------------
# Application state
# ---------------------------------------------------------------------------
class App:
    def __init__(self):
        self.phase = 0.15
        self.threshold_db = -22.0   # display floor for color / power overlays
        self.playing = False
        self._build_params()
        self._build_figure()
        self.recompute()
        self.render()

    # ---- simulation params from current slider values ---------------------
    def _build_params(self):
        self.p = ds.SimParams(
            f0=getattr(self, "_f0", 5.0e6),
            prf=getattr(self, "_prf", 5.0e3),
            n_ensemble=getattr(self, "_nens", 16),
            doppler_angle_deg=getattr(self, "_angle", 60.0),
            peak_velocity=getattr(self, "_vpeak", 0.55),
            heart_rate=getattr(self, "_hr", 72.0),
            wall_motion=getattr(self, "_wallmot", 0.6e-3),
            wall_filter_order=getattr(self, "_wforder", 2),
        )
        self.sc = ds.build_scatterers(self.p)
        self.ext = ds.extent_cm(self.p)

    # ---- figure / widgets -------------------------------------------------
    def _build_figure(self):
        self.fig = plt.figure(figsize=(13.5, 9.2))
        try:
            self.fig.canvas.manager.set_window_title(
                "Pulsatile vessel: color and power Doppler simulator")
        except Exception:
            pass
        gs = GridSpec(2, 2, figure=self.fig,
                      left=0.06, right=0.97, top=0.95, bottom=0.42,
                      hspace=0.30, wspace=0.22)
        self.ax_color = self.fig.add_subplot(gs[0, 0])
        self.ax_power = self.fig.add_subplot(gs[0, 1])
        self.ax_spec = self.fig.add_subplot(gs[1, 0])
        self.ax_wave = self.fig.add_subplot(gs[1, 1])

        # auxiliary axes (colorbars, twin axes) recreated each render
        self._aux_axes = []

        self._build_sliders()

    def _build_sliders(self):
        # two columns of sliders across the bottom
        axc = "0.92"
        def s(x, y, w, h):
            a = self.fig.add_axes([x, y, w, h]); a.set_facecolor(axc); return a

        col1, col2 = 0.09, 0.58
        w = 0.32
        ys = np.linspace(0.32, 0.05, 5)

        self.sl_phase = Slider(s(col1, ys[0], w, 0.02), "cardiac phase",
                               0.0, 1.0, valinit=self.phase)
        self.sl_hr = Slider(s(col1, ys[1], w, 0.02), "heart rate (bpm)",
                            40, 140, valinit=72, valstep=1)
        self.sl_vpeak = Slider(s(col1, ys[2], w, 0.02), "peak velocity (cm/s)",
                               5, 120, valinit=55, valstep=1)
        self.sl_angle = Slider(s(col1, ys[3], w, 0.02), "Doppler angle (deg)",
                               20, 80, valinit=60, valstep=1)
        self.sl_wallmot = Slider(s(col1, ys[4], w, 0.02), "wall motion (mm)",
                                 0.0, 1.5, valinit=0.6)

        self.sl_prf = Slider(s(col2, ys[0], w, 0.02), "PRF (kHz)",
                             1.0, 10.0, valinit=5.0)
        self.sl_f0 = Slider(s(col2, ys[1], w, 0.02), "frequency (MHz)",
                            2.0, 10.0, valinit=5.0)
        self.sl_nens = Slider(s(col2, ys[2], w, 0.02), "ensemble length",
                              6, 32, valinit=16, valstep=1)
        self.sl_wf = Slider(s(col2, ys[3], w, 0.02), "wall filter order",
                            0, 4, valinit=2, valstep=1)
        self.sl_thr = Slider(s(col2, ys[4], w, 0.02), "display floor (dB)",
                             -40, -5, valinit=-22, valstep=1)

        # buttons
        self.ax_play = self.fig.add_axes([0.09, 0.005, 0.10, 0.03])
        self.btn_play = Button(self.ax_play, "Play")
        self.ax_reset = self.fig.add_axes([0.21, 0.005, 0.10, 0.03])
        self.btn_reset = Button(self.ax_reset, "Reset")

        # wire callbacks: heavy sliders recompute, threshold only re-renders
        for sl in (self.sl_phase, self.sl_hr, self.sl_vpeak, self.sl_angle,
                   self.sl_wallmot, self.sl_prf, self.sl_f0, self.sl_nens,
                   self.sl_wf):
            sl.on_changed(self._on_heavy)
        self.sl_thr.on_changed(self._on_light)
        self.btn_play.on_clicked(self._toggle_play)
        self.btn_reset.on_clicked(self._reset)

        # animation timer
        self.timer = self.fig.canvas.new_timer(interval=90)
        self.timer.add_callback(self._tick)

    # ---- callbacks --------------------------------------------------------
    def _read_sliders(self):
        self.phase = self.sl_phase.val
        self._hr = self.sl_hr.val
        self._vpeak = self.sl_vpeak.val / 100.0
        self._angle = self.sl_angle.val
        self._wallmot = self.sl_wallmot.val * 1e-3
        self._prf = self.sl_prf.val * 1e3
        self._f0 = self.sl_f0.val * 1e6
        self._nens = int(self.sl_nens.val)
        self._wforder = int(self.sl_wf.val)
        self.threshold_db = self.sl_thr.val

    def _on_heavy(self, _=None):
        self._read_sliders()
        self._build_params()
        self.recompute()
        self.render()

    def _on_light(self, _=None):
        self.threshold_db = self.sl_thr.val
        self.render()

    def _toggle_play(self, _=None):
        self.playing = not self.playing
        self.btn_play.label.set_text("Pause" if self.playing else "Play")
        if self.playing:
            self.timer.start()
        else:
            self.timer.stop()

    def _tick(self):
        if not self.playing:
            return
        new = (self.sl_phase.val + 0.02) % 1.0
        self.sl_phase.set_val(new)   # triggers _on_heavy -> recompute + render

    def _reset(self, _=None):
        for sl, v in [(self.sl_phase, 0.15), (self.sl_hr, 72),
                      (self.sl_vpeak, 55), (self.sl_angle, 60),
                      (self.sl_wallmot, 0.6), (self.sl_prf, 5.0),
                      (self.sl_f0, 5.0), (self.sl_nens, 16),
                      (self.sl_wf, 2), (self.sl_thr, -22)]:
            sl.set_val(v)

    # ---- compute ----------------------------------------------------------
    def recompute(self):
        self.est = ds.run_frame(self.p, self.sc, self.phase, spatial_smooth=1.0)

    # ---- draw -------------------------------------------------------------
    def render(self):
        # clear auxiliary axes (colorbars, twin axes) from the previous frame
        for a in self._aux_axes:
            try:
                a.remove()
            except Exception:
                pass
        self._aux_axes = []

        est = self.est
        p = self.p
        b = est["bmode"]
        pw = est["power_db"]
        pw_rel = pw - pw.max()
        mask = pw_rel > self.threshold_db

        vel = est["velocity"] * 100.0                 # cm/s
        vnyq = p.velocity_nyquist_along * 100.0

        # --- color Doppler ---
        self.ax_color.clear()
        self.ax_color.imshow(b, cmap="gray", extent=self.ext, aspect="equal",
                             vmin=0, vmax=1)
        vv = np.ma.masked_where(~mask, vel)
        self.im_color = self.ax_color.imshow(
            vv, cmap="bwr", vmin=-vnyq, vmax=vnyq, extent=self.ext,
            aspect="equal", alpha=0.9)
        self._draw_vessel(self.ax_color)
        self.ax_color.set_title(
            f"Color Doppler   (v_Nyquist = +/-{vnyq:.0f} cm/s)")
        self.ax_color.set_xlabel("lateral (cm)"); self.ax_color.set_ylabel("depth (cm)")
        self._colorbar(self.ax_color, self.im_color, "cm/s")

        # --- power Doppler ---
        self.ax_power.clear()
        self.ax_power.imshow(b, cmap="gray", extent=self.ext, aspect="equal",
                             vmin=0, vmax=1)
        pd = np.ma.masked_where(~mask, pw_rel)
        self.im_power = self.ax_power.imshow(
            pd, cmap="hot", vmin=self.threshold_db, vmax=0, extent=self.ext,
            aspect="equal", alpha=0.9)
        self._draw_vessel(self.ax_power)
        self.ax_power.set_title("Power Doppler   (integrated backscatter)")
        self.ax_power.set_xlabel("lateral (cm)"); self.ax_power.set_ylabel("depth (cm)")
        self._colorbar(self.ax_power, self.im_power, "dB")

        # --- Doppler spectrum at brightest flow pixel ---
        self.ax_spec.clear()
        self._draw_spectrum()

        # --- cardiac waveforms ---
        self.ax_wave.clear()
        self._draw_waveforms()

        self.fig.canvas.draw_idle()

    def _draw_vessel(self, ax):
        p = self.p
        R = self.est["radius"]
        c = p.vessel_centre
        a = p.flow_dir
        n = np.array([-a[1], a[0]])          # perpendicular in plane
        L = 0.9 * max(p.fov_x, p.fov_z)
        for sgn in (+1, -1):
            p0 = c + sgn * R * n - a * L
            p1 = c + sgn * R * n + a * L
            ax.plot([p0[0] * 100, p1[0] * 100],
                    [p0[1] * 100, p1[1] * 100],
                    color="cyan", lw=1.0, alpha=0.7)
        ax.set_xlim(self.ext[0], self.ext[1])
        ax.set_ylim(self.ext[2], self.ext[3])

    def _draw_spectrum(self):
        ax = self.ax_spec
        s = self.est["cube_f"]
        pw = self.est["power_db"]
        iz, ix = np.unravel_index(np.argmax(pw), pw.shape)
        sig = s[:, iz, ix]
        nfft = 256
        spec = np.fft.fftshift(np.fft.fft(sig, n=nfft))
        psd = 20 * np.log10(np.abs(spec) + 1e-9)
        psd -= psd.max()
        p = self.p
        f = np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0 / p.prf))
        v = f * ds.C_SOUND / (2 * p.f0) / max(p.cos_theta, 1e-3) * 100  # cm/s
        ax.fill_between(v, psd, -60, color="tab:orange", alpha=0.5)
        ax.plot(v, psd, color="tab:orange", lw=1.2)
        vnyq = p.velocity_nyquist_along * 100
        ax.axvline(0, color="0.6", lw=0.7)
        ax.set_xlim(-vnyq, vnyq)
        ax.set_ylim(-50, 2)
        ax.set_title("Doppler spectrum at brightest sample volume")
        ax.set_xlabel("velocity (cm/s)")
        ax.set_ylabel("power (dB)")

    def _draw_waveforms(self):
        ax = self.ax_wave
        p = self.p
        ph = np.linspace(0, 1, 400)
        v = p.peak_velocity * ds.flow_waveform(ph, p) * 100
        R, _ = ds.radius_waveform(ph, p)
        ax.plot(ph, v, color="crimson", lw=1.6, label="peak velocity")
        ax.set_xlabel("cardiac phase")
        ax.set_ylabel("velocity (cm/s)", color="crimson")
        ax.tick_params(axis="y", labelcolor="crimson")
        ax.axvline(self.phase % 1.0, color="k", lw=1.0, ls="--")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, max(v.max() * 1.15, 1))

        ax2 = ax.twinx()
        self._aux_axes.append(ax2)
        ax2.plot(ph, R * 1e3, color="tab:blue", lw=1.4, label="radius")
        ax2.set_ylabel("vessel radius (mm)", color="tab:blue")
        ax2.tick_params(axis="y", labelcolor="tab:blue")
        rnow = self.est["radius"] * 1e3
        state = "expanding" if self.est["wall_velocity"] > 0 else "recoiling"
        ax.set_title(f"Cardiac cycle   (R = {rnow:.2f} mm, {state})")

    def _colorbar(self, ax, im, label):
        # lightweight inset colorbar to avoid re-layout thrash
        cax = ax.inset_axes([1.02, 0.0, 0.03, 1.0])
        cb = self.fig.colorbar(im, cax=cax)
        cb.ax.tick_params(labelsize=8)
        cb.set_label(label, fontsize=8)
        self._aux_axes.append(cax)


def main():
    App()
    plt.show()


if __name__ == "__main__":
    main()
