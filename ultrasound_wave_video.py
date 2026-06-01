import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# --- Configuration ---
SHOW_AIR = False   # set False to hide air region and show bone -> tissue only

# =====================================================================
# REALISTIC ULTRASOUND PARAMETERS
# =====================================================================

# Frequencies (Hz)
low_freq  = 1e6    # 1 MHz  (deep imaging / transcranial)
high_freq = 10e6   # 10 MHz (superficial / high-resolution)

# --- Speeds of sound (m/s) ---
# Cortical bone: ~3500 m/s (range 3000-4000 depending on porosity)
# Soft tissue:   ~1540 m/s (standard clinical assumption)
# Air:           ~343 m/s
bone_speed   = 3500.0   # m/s
tissue_speed = 1540.0   # m/s
air_speed    = 343.0     # m/s

# --- Acoustic impedances (MRayl = 10^6 Pa*s/m) ---
# Z = density * speed
# Cortical bone: density ~1900 kg/m^3, Z ~ 6.65-7.8 MRayl
# Soft tissue:   density ~1050 kg/m^3, Z ~ 1.6 MRayl
# Air:           density ~1.2 kg/m^3,  Z ~ 0.0004 MRayl
bone_impedance   = 7.8     # MRayl
tissue_impedance = 1.63    # MRayl
air_impedance    = 0.0004  # MRayl

# --- Attenuation coefficients (dB/cm/MHz) ---
# These are the standard literature values:
#   Soft tissue: ~0.5 dB/cm/MHz  (linear with frequency)
#   Cortical bone: ~6-10 dB/cm/MHz at clinical frequencies
#     (literature range: Szabo reports ~3.5 for cancellous bone,
#      cortical bone is much higher; skull studies show ~13 dB/cm
#      total through ~8 mm at 1 MHz, giving effective ~10-20 dB/cm/MHz
#      when scattering/mode-conversion included)
#   Air: effectively opaque at MHz frequencies (~100+ dB/cm at 1 MHz,
#        scaling as f^2)
#
# We use conservative cortical bone value and note that for
# in tissue, attenuation scales approximately linearly with freq;
# for air, it scales approximately as freq^2.
bone_atten_dB_per_cm_MHz   = 10.0    # dB/cm/MHz (cortical bone, includes scattering)
tissue_atten_dB_per_cm_MHz = 0.5     # dB/cm/MHz (soft tissue average)
air_atten_dB_per_cm_MHz    = 100.0   # dB/cm/MHz (very high; air is essentially opaque)

# --- Transmission coefficients at interfaces ---
# Pressure transmission coefficient (normal incidence, planar wave):
#   T = 2*Z2 / (Z1 + Z2)
# Intensity transmission coefficient:
#   T_I = 4*Z1*Z2 / (Z1+Z2)^2

def intensity_transmission(Z1, Z2):
    """Fraction of intensity transmitted at a planar interface."""
    return (4 * Z1 * Z2) / (Z1 + Z2)**2

# Through the bone slab there are two interfaces:
#   1) tissue -> bone  (entering skull)
#   2) bone -> tissue  (exiting skull into brain)
# Total intensity transmission through both interfaces (no attenuation yet):
T_interface_tissue_bone = intensity_transmission(tissue_impedance, bone_impedance)
T_interface_bone_tissue = intensity_transmission(bone_impedance, tissue_impedance)
# For a symmetric pair, these are actually the same value:
T_slab_intensity = T_interface_tissue_bone  # same formula gives same number
T_slab_both      = T_slab_intensity ** 2     # squaring is wrong here; they're the same
# Actually, for a slab with the SAME mismatch on both sides:
# T_total_intensity = T_interface^2  only if we treat them independently.
# But the correct single-slab formula (ignoring internal reflections and
# assuming the slab is thick enough that reverberations are negligible) is:
# T_slab = T1 * T2 where T1 and T2 are the intensity transmission at each face.
# Since Z1->Z2->Z1 (tissue->bone->tissue), T1 = T2 = 4*Z1*Z2/(Z1+Z2)^2
# So T_total = T1^2 ... but that gives ~0.31, meaning ~69% reflected total.
#
# However, the correct Fabry-Perot-style slab transmission for incoherent
# (broadband ultrasound) is just T1*T2 = T^2.
T_slab_total_intensity = T_slab_intensity  # Per-interface intensity transmission
# For the full slab (two interfaces):
T_slab_full = T_slab_total_intensity ** 2

# Convert to amplitude
T_amplitude_through_bone = np.sqrt(T_slab_full)

# Tissue-to-air interface (massive mismatch, ~99.95% reflected)
T_tissue_air_intensity = intensity_transmission(tissue_impedance, air_impedance)
T_tissue_air_amplitude = np.sqrt(T_tissue_air_intensity)

print("=" * 60)
print("REALISTIC ULTRASOUND SIMULATION PARAMETERS")
print("=" * 60)
print(f"\nFrequencies: {low_freq/1e6:.0f} MHz and {high_freq/1e6:.0f} MHz")
print(f"\nSpeeds of sound:")
print(f"  Bone:   {bone_speed:.0f} m/s")
print(f"  Tissue: {tissue_speed:.0f} m/s")
print(f"  Air:    {air_speed:.0f} m/s")
print(f"\nWavelengths at {low_freq/1e6:.0f} MHz:")
print(f"  Bone:   {bone_speed/low_freq*1000:.3f} mm")
print(f"  Tissue: {tissue_speed/low_freq*1000:.3f} mm")
print(f"  Air:    {air_speed/low_freq*1000:.4f} mm")
print(f"\nWavelengths at {high_freq/1e6:.0f} MHz:")
print(f"  Bone:   {bone_speed/high_freq*1000:.4f} mm")
print(f"  Tissue: {tissue_speed/high_freq*1000:.4f} mm")
print(f"  Air:    {air_speed/high_freq*1000:.5f} mm")
print(f"\nAcoustic impedances (MRayl):")
print(f"  Bone:   {bone_impedance}")
print(f"  Tissue: {tissue_impedance}")
print(f"  Air:    {air_impedance}")
print(f"\nInterface transmission (intensity):")
print(f"  Per tissue-bone interface: {T_slab_total_intensity:.4f} ({T_slab_total_intensity*100:.1f}%)")
print(f"  Through bone slab (2 interfaces): {T_slab_full:.4f} ({T_slab_full*100:.1f}%)")
print(f"  Amplitude factor (slab): {T_amplitude_through_bone:.4f}")
print(f"  Tissue-air (intensity): {T_tissue_air_intensity:.6f} ({T_tissue_air_intensity*100:.4f}%)")
print(f"  Tissue-air (amplitude): {T_tissue_air_amplitude:.6f}")
print(f"\nAttenuation coefficients:")
print(f"  Bone:   {bone_atten_dB_per_cm_MHz} dB/cm/MHz")
print(f"  Tissue: {tissue_atten_dB_per_cm_MHz} dB/cm/MHz")
print(f"  Air:    {air_atten_dB_per_cm_MHz} dB/cm/MHz")

# --- Simulation spatial domain ---
# We work in centimeters for the spatial axis since attenuation
# coefficients are in dB/cm.
# Bone thickness: ~0.7 cm (typical skull, ~7 mm cortical bone)
# Total simulation length: 5 cm (enough to see tissue attenuation)
bone_thickness = 0.7       # cm (skull cortical bone)
boundary = bone_thickness  # bone-tissue boundary at 0.7 cm
tissue_air_boundary = 4.0  # cm (only used if SHOW_AIR)
x_max = 5.0                # cm total

# =====================================================================
# ACTUAL PHYSICAL WAVENUMBERS
#
# k = 2*pi*f / v   (units: rad/cm, with v converted to cm/s)
#
# At 1 MHz in tissue: lambda = 0.154 cm, so ~32.5 cycles per 5 cm
# At 10 MHz in tissue: lambda = 0.0154 cm, so ~325 cycles per 5 cm
#
# We need enough spatial samples to resolve these oscillations.
# Nyquist: at least 2 samples per wavelength, but for smooth plots
# we want ~10-20 samples per wavelength.
#
# Shortest wavelength: 10 MHz in air = 343/10e6 = 0.00343 cm
# But if SHOW_AIR is False, shortest is 10 MHz in tissue = 0.0154 cm
# For 20 samples per wavelength over 5 cm: 5/0.0154 * 20 ~ 6500 points
# Use 10000 for good measure (still fast for matplotlib).
# =====================================================================
N_POINTS = 10000
x = np.linspace(0, x_max, N_POINTS)

# =====================================================================
# HELPER: convert dB/cm attenuation to Neper/cm (for amplitude decay)
# amplitude = A0 * exp(-alpha_Np * distance)
# alpha_Np = alpha_dB / 8.686
# =====================================================================
def dB_to_Np(alpha_dB):
    return alpha_dB / 8.686

# =====================================================================
# PHYSICAL WAVENUMBERS (rad/cm)
# v must be in cm/s to get k in rad/cm
# =====================================================================
def physical_k(freq_Hz, speed_m_per_s):
    """Return wavenumber in rad/cm for given frequency and speed."""
    speed_cm_per_s = speed_m_per_s * 100.0  # m/s to cm/s
    return 2.0 * np.pi * freq_Hz / speed_cm_per_s

fig, axes = plt.subplots(2, 2, figsize=(16, 8), sharex=True, sharey=True)
fig.patch.set_facecolor('#FFFFFF')
for ax in axes.flat:
    ax.set_facecolor('#FFFFFF')

if SHOW_AIR:
    _title = "Ultrasound Attenuation: Bone \u2192 Tissue \u2192 Air vs Tissue Only (Physical Wavelengths)"
    _col0_label = (
        f"Through Bone Slab ({bone_thickness*10:.0f} mm)\n"
        f"Interface loss: {(1-T_slab_full)*100:.0f}% intensity reflected\n"
        f"Bone atten: {bone_atten_dB_per_cm_MHz} dB/cm/MHz"
    )
else:
    _title = "Ultrasound Attenuation: Through Bone vs Tissue Only (Physical Wavelengths)"
    _col0_label = (
        f"Through {bone_thickness*10:.0f} mm Bone Slab\n"
        f"Interface loss: {(1-T_slab_full)*100:.0f}% of intensity reflected\n"
        f"Bone atten: {bone_atten_dB_per_cm_MHz} dB/cm/MHz"
    )

fig.suptitle(_title, fontsize=14, y=0.98)

axes[0, 0].annotate(
    _col0_label,
    xy=(0.5, 1.18), xycoords='axes fraction',
    ha='center', fontsize=10, fontweight='bold', color='#444444'
)
axes[0, 1].annotate(
    f"Tissue Only\n(atten: {tissue_atten_dB_per_cm_MHz} dB/cm/MHz)",
    xy=(0.5, 1.18), xycoords='axes fraction',
    ha='center', fontsize=10, fontweight='bold', color='#444444'
)


def setup_bone_tissue(ax, freq_label):
    ax.set_xlim(0, x_max)
    ax.set_ylim(-1.5, 1.5)
    ax.axvline(x=boundary, color='gray', linestyle='--', linewidth=1)
    ax.axvspan(0, boundary, alpha=0.12, color='royalblue')
    ax.text(boundary/2, 1.3, 'Bone', ha='center', fontsize=10,
            color='royalblue', fontweight='bold')
    if SHOW_AIR:
        ax.axvline(x=tissue_air_boundary, color='gray', linestyle='--', linewidth=1)
        ax.axvspan(boundary, tissue_air_boundary, alpha=0.08, color='indianred')
        ax.axvspan(tissue_air_boundary, x_max, alpha=0.12, color='steelblue')
        ax.text((boundary + tissue_air_boundary)/2, 1.3, 'Tissue',
                ha='center', fontsize=10, color='indianred', fontweight='bold')
        ax.text((tissue_air_boundary + x_max)/2, 1.3, 'Air',
                ha='center', fontsize=10, color='steelblue', fontweight='bold')
    else:
        ax.axvspan(boundary, x_max, alpha=0.08, color='indianred')
        ax.text((boundary + x_max)/2, 1.3, 'Tissue', ha='center',
                fontsize=10, color='indianred', fontweight='bold')
    ax.set_title(freq_label, loc='left', fontsize=11)


def setup_tissue_only(ax, freq_label):
    ax.set_xlim(0, x_max)
    ax.set_ylim(-1.5, 1.5)
    ax.axvspan(0, x_max, alpha=0.08, color='indianred')
    ax.text(x_max/2, 1.3, 'Tissue Only', ha='center', fontsize=10,
            color='indianred', fontweight='bold')
    ax.set_title(freq_label, loc='left', fontsize=11)


setup_bone_tissue(axes[0, 0], f"Low Frequency ({low_freq/1e6:.0f} MHz)")
setup_tissue_only(axes[0, 1], f"Low Frequency ({low_freq/1e6:.0f} MHz)")
setup_bone_tissue(axes[1, 0], f"High Frequency ({high_freq/1e6:.0f} MHz)")
setup_tissue_only(axes[1, 1], f"High Frequency ({high_freq/1e6:.0f} MHz)")

axes[1, 0].set_xlabel("Position (cm)")
axes[1, 1].set_xlabel("Position (cm)")
axes[0, 0].set_ylabel("Amplitude")
axes[1, 0].set_ylabel("Amplitude")

lines = {}
envs = {}
for key in ['bt_lo', 'bt_hi', 'to_lo', 'to_hi']:
    row = 0 if 'lo' in key else 1
    col = 0 if 'bt' in key else 1
    lines[key], = axes[row, col].plot([], [], lw=0.8, color='black')
    envs[key + '_p'], = axes[row, col].plot([], [], lw=1, ls=':', color='gray')
    envs[key + '_n'], = axes[row, col].plot([], [], lw=1, ls=':', color='gray')

all_artists = list(lines.values()) + list(envs.values())


def compute_bone_tissue(x, t, freq_Hz):
    """
    Compute wave with realistic attenuation through bone slab then tissue.

    Both the envelope AND the oscillation wavelengths are physically accurate.
    k = 2*pi*f/v for each medium.
    """
    freq_MHz = freq_Hz / 1e6

    # Attenuation in dB/cm for each medium at this frequency
    alpha_bone_dB   = bone_atten_dB_per_cm_MHz * freq_MHz      # dB/cm
    alpha_tissue_dB = tissue_atten_dB_per_cm_MHz * freq_MHz     # dB/cm
    alpha_air_dB    = air_atten_dB_per_cm_MHz * freq_MHz**2     # dB/cm (f^2 for air)

    # Convert to Neper/cm for exponential decay
    alpha_bone_Np   = dB_to_Np(alpha_bone_dB)
    alpha_tissue_Np = dB_to_Np(alpha_tissue_dB)
    alpha_air_Np    = dB_to_Np(alpha_air_dB)

    # Physical wavenumbers (rad/cm)
    k_bone   = physical_k(freq_Hz, bone_speed)
    k_tissue = physical_k(freq_Hz, tissue_speed)
    k_air    = physical_k(freq_Hz, air_speed)

    # Angular frequency for animation (visual speed, not physical)
    # We pick a visual omega so the wave animates at a pleasant pace.
    # This controls how fast the wave appears to move, not the spatial structure.
    omega_visual = 2 * np.pi * 2.0

    y = np.zeros_like(x)
    envelope = np.zeros_like(x)

    bone_mask = x <= boundary
    if SHOW_AIR:
        tissue_mask = (x > boundary) & (x <= tissue_air_boundary)
        air_mask = x > tissue_air_boundary
    else:
        tissue_mask = x > boundary
        air_mask = np.zeros_like(x, dtype=bool)

    # --- Bone region ---
    env_bone = np.exp(-alpha_bone_Np * x[bone_mask])
    y[bone_mask] = env_bone * np.sin(k_bone * x[bone_mask] - omega_visual * t)
    envelope[bone_mask] = env_bone

    # --- Amplitude at exit of bone slab ---
    # Attenuation through bone thickness + interface reflection losses
    amp_after_bone = np.exp(-alpha_bone_Np * boundary) * T_amplitude_through_bone

    # --- Tissue region ---
    dist_into_tissue = x[tissue_mask] - boundary
    env_tissue = amp_after_bone * np.exp(-alpha_tissue_Np * dist_into_tissue)
    y[tissue_mask] = env_tissue * np.sin(k_tissue * x[tissue_mask] - omega_visual * t)
    envelope[tissue_mask] = env_tissue

    # --- Air region (if shown) ---
    if SHOW_AIR and np.any(air_mask):
        tissue_length = tissue_air_boundary - boundary
        amp_at_air = amp_after_bone * np.exp(-alpha_tissue_Np * tissue_length) * T_tissue_air_amplitude
        dist_into_air = x[air_mask] - tissue_air_boundary
        env_air = amp_at_air * np.exp(-alpha_air_Np * dist_into_air)
        y[air_mask] = env_air * np.sin(k_air * x[air_mask] - omega_visual * t)
        envelope[air_mask] = env_air

    return y, envelope


def compute_tissue_only(x, t, freq_Hz):
    """
    Compute wave through tissue only (no bone slab).
    """
    freq_MHz = freq_Hz / 1e6
    alpha_tissue_dB = tissue_atten_dB_per_cm_MHz * freq_MHz
    alpha_tissue_Np = dB_to_Np(alpha_tissue_dB)

    k_tissue = physical_k(freq_Hz, tissue_speed)
    omega_visual = 2 * np.pi * 2.0

    envelope = np.exp(-alpha_tissue_Np * x)
    y = envelope * np.sin(k_tissue * x - omega_visual * t)
    return y, envelope


def init():
    for a in all_artists:
        a.set_data([], [])
    return all_artists


def animate(frame):
    t = frame * 0.02

    y, e = compute_bone_tissue(x, t, low_freq)
    lines['bt_lo'].set_data(x, y)
    envs['bt_lo_p'].set_data(x, e)
    envs['bt_lo_n'].set_data(x, -e)

    y, e = compute_bone_tissue(x, t, high_freq)
    lines['bt_hi'].set_data(x, y)
    envs['bt_hi_p'].set_data(x, e)
    envs['bt_hi_n'].set_data(x, -e)

    y, e = compute_tissue_only(x, t, low_freq)
    lines['to_lo'].set_data(x, y)
    envs['to_lo_p'].set_data(x, e)
    envs['to_lo_n'].set_data(x, -e)

    y, e = compute_tissue_only(x, t, high_freq)
    lines['to_hi'].set_data(x, y)
    envs['to_hi_p'].set_data(x, e)
    envs['to_hi_n'].set_data(x, -e)

    return all_artists


# --- Add annotation boxes with key numbers ---
def add_info_box(ax, freq_Hz, mode='bone_tissue'):
    freq_MHz = freq_Hz / 1e6
    if mode == 'bone_tissue':
        # Total attenuation through bone slab
        bone_atten_total = bone_atten_dB_per_cm_MHz * freq_MHz * bone_thickness
        # Interface loss in dB
        interface_loss_dB = -10 * np.log10(T_slab_full)
        # Tissue attenuation at 1 cm past boundary
        tissue_atten_1cm = tissue_atten_dB_per_cm_MHz * freq_MHz * 1.0
        # Wavelengths
        wl_bone_mm = bone_speed / freq_Hz * 1000
        wl_tissue_mm = tissue_speed / freq_Hz * 1000

        info = (
            f"Bone: {bone_atten_total:.1f} dB in {bone_thickness*10:.0f} mm\n"
            f"Interface: {interface_loss_dB:.1f} dB loss\n"
            f"Tissue: {tissue_atten_1cm:.1f} dB/cm\n"
            f"\u03bb bone = {wl_bone_mm:.3f} mm\n"
            f"\u03bb tissue = {wl_tissue_mm:.3f} mm"
        )
        ax.text(0.97, 0.05, info, transform=ax.transAxes, fontsize=8,
                verticalalignment='bottom', horizontalalignment='right',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow',
                         edgecolor='gray', alpha=0.9),
                family='monospace')
    else:
        tissue_atten_1cm = tissue_atten_dB_per_cm_MHz * freq_MHz * 1.0
        wl_mm = tissue_speed / freq_Hz * 1000
        info = (
            f"Tissue: {tissue_atten_1cm:.1f} dB/cm\n"
            f"\u03bb = {wl_mm:.3f} mm"
        )
        ax.text(0.97, 0.05, info, transform=ax.transAxes, fontsize=8,
                verticalalignment='bottom', horizontalalignment='right',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow',
                         edgecolor='gray', alpha=0.9),
                family='monospace')


add_info_box(axes[0, 0], low_freq, 'bone_tissue')
add_info_box(axes[0, 1], low_freq, 'tissue_only')
add_info_box(axes[1, 0], high_freq, 'bone_tissue')
add_info_box(axes[1, 1], high_freq, 'tissue_only')


ani = animation.FuncAnimation(fig, animate, init_func=init,
                              frames=300, interval=30, blit=True)

fig.tight_layout(rect=[0, 0, 1, 0.88])

_filename = "bone_tissue_realistic.gif"
ani.save(_filename, writer="pillow", fps=30,
         savefig_kwargs={'facecolor': '#FFFFFF'})
print(f"\nSaved: {_filename}")
plt.close()

# --- Print summary of what the plot shows ---
print("\n" + "=" * 60)
print("WHAT THE ANIMATION SHOWS")
print("=" * 60)
print(f"""
PHYSICAL WAVELENGTHS ARE SHOWN:
  The wave oscillations use the true wavenumber k = 2*pi*f/v
  for each medium, so the spatial frequency you see on the plot
  reflects the actual wavelength in that material.

  1 MHz wavelengths:
    Bone:   {bone_speed/low_freq*1000:.3f} mm  ({bone_speed/low_freq*100:.4f} cm)
    Tissue: {tissue_speed/low_freq*1000:.3f} mm  ({tissue_speed/low_freq*100:.4f} cm)

  10 MHz wavelengths:
    Bone:   {bone_speed/high_freq*1000:.4f} mm  ({bone_speed/high_freq*100:.5f} cm)
    Tissue: {tissue_speed/high_freq*1000:.4f} mm  ({tissue_speed/high_freq*100:.5f} cm)

  At 10 MHz the oscillations are very dense (~325 cycles across
  5 cm of tissue). The envelope (dotted lines) makes the
  attenuation trend clear even when individual cycles merge visually.

KEY OBSERVATIONS:
  1 MHz through bone:  Moderate attenuation in bone (~7 dB through 7mm)
                       plus ~5 dB interface reflection loss.
                       Tissue attenuation is gentle (0.5 dB/cm).
                       Wavelength change at the bone-tissue boundary
                       is visible (bone has longer wavelength).

  10 MHz through bone: Severe attenuation in bone (~70 dB through 7mm!)
                       Signal is essentially destroyed.
                       Even in tissue alone, 5 dB/cm is significant.
                       The very dense oscillations reflect the short
                       physical wavelength at this frequency.

  This is why transcranial ultrasound uses low frequencies (0.5-2 MHz)
  and superficial imaging uses high frequencies (7-15 MHz).
""")