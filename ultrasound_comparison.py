"""
Ultrasound Transmission Through Skull: Parametric Comparison
=============================================================
Compares transmission, SNR, and resolution for:
  1. No skull (tissue only)
  2. Through skull, no impedance matching
  3. Through skull, single quarter-wave matching layer
  4. Through skull, dual quarter-wave matching layers

All calculations are parametric and fully derived from first principles.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# ─── Physical Parameters ────────────────────────────────────────────

c_t = 1540.0        # speed of sound in soft tissue (m/s)
c_b = 3500.0        # speed of sound in cortical bone (m/s)
rho_t = 1050.0      # density of soft tissue (kg/m^3)
rho_b = 1900.0      # density of cortical bone (kg/m^3)

Z_t = rho_t * c_t   # acoustic impedance of tissue (Rayl)
Z_b = rho_b * c_b   # acoustic impedance of bone (Rayl)

alpha_b = 13.0       # bone absorption coeff (dB/cm/MHz)
alpha_t = 0.5        # tissue absorption coeff (dB/cm/MHz)

d_b = 0.5            # skull bone thickness (cm)
d_t_total = 5.0      # total tissue path: scalp + brain (cm)
n_cycles = 2         # cycles per pulse

f0_design = 2.0      # design frequency for matching layer (MHz)

# Matching layer: optimal single layer
Z_m1 = np.sqrt(Z_t * Z_b)
# For the matching layer speed, pick a realistic material
# (e.g., a loaded epoxy). We choose c_m so that rho_m * c_m = Z_m1
c_m1 = 2500.0        # approximate speed in matching material (m/s)

# Dual matching layers
Z_m_layer1 = (Z_t**2 * Z_b) ** (1/3)
Z_m_layer2 = (Z_t * Z_b**2) ** (1/3)
c_m_layer1 = 2200.0
c_m_layer2 = 2800.0

# ─── Frequency Range ────────────────────────────────────────────────

f = np.linspace(0.2, 15.0, 1000)  # MHz

# ─── Helper Functions ───────────────────────────────────────────────

def interface_transmission(Z1, Z2):
    """Intensity transmission at a single unmatched interface."""
    return 4 * Z1 * Z2 / (Z1 + Z2)**2

def absorption_fraction(alpha, d, freq):
    """Fractional intensity transmission after absorption.
    alpha in dB/cm/MHz, d in cm, freq in MHz."""
    return 10 ** (-alpha * d * freq / 10)

def matched_interface_T(Z1, Z2, Zm, f_arr, f_design, c_match):
    """Transmission through a single matched interface (3-layer sandwich)
    as a function of frequency."""
    d_m = c_match / (4 * f_design * 1e6)  # matching layer thickness (m)
    k_m = 2 * np.pi * f_arr * 1e6 / c_match  # wave number
    phi = k_m * d_m  # phase
    num = 4 * Z1 * Z2
    denom = ((Z1 + Z2) * np.cos(phi))**2 + ((Zm + Z1*Z2/Zm) * np.sin(phi))**2
    return num / denom

def dual_matched_interface_T(Z1, Z2, Zm1, Zm2, f_arr, f_design, cm1, cm2):
    """Transmission through a dual-matched interface using transfer matrices."""
    T_total = np.zeros_like(f_arr)
    for i, freq in enumerate(f_arr):
        omega = 2 * np.pi * freq * 1e6
        # Layer 1
        d1 = cm1 / (4 * f_design * 1e6)
        k1 = omega / cm1
        phi1 = k1 * d1
        M1 = np.array([
            [np.cos(phi1), 1j * Zm1 * np.sin(phi1)],
            [1j * np.sin(phi1) / Zm1, np.cos(phi1)]
        ])
        # Layer 2
        d2 = cm2 / (4 * f_design * 1e6)
        k2 = omega / cm2
        phi2 = k2 * d2
        M2 = np.array([
            [np.cos(phi2), 1j * Zm2 * np.sin(phi2)],
            [1j * np.sin(phi2) / Zm2, np.cos(phi2)]
        ])
        M = M1 @ M2
        A = M[0, 0]
        B = M[0, 1]
        C = M[1, 0]
        D = M[1, 1]
        # Transmission coefficient
        num = 2.0
        denom_val = A + B / Z2 + C * Z1 + D * Z1 / Z2
        t = num / denom_val
        T_total[i] = np.real(np.abs(t)**2 * Z2 / Z1)
    return np.clip(T_total, 0, 1)

# ─── Compute Transmissions ─────────────────────────────────────────

# 1. No skull: tissue absorption only (round-trip)
T_no_skull_RT = absorption_fraction(alpha_t, 2 * d_t_total, f)

# 2. Skull, no matching (round-trip)
T_iface_unmatched = interface_transmission(Z_t, Z_b)
T_skull_no_match_RT = (
    T_iface_unmatched ** 4 *              # 4 interfaces round-trip
    absorption_fraction(alpha_b, 2*d_b, f) *  # bone twice
    absorption_fraction(alpha_t, 2*d_t_total, f)  # tissue twice
)

# 3. Skull, single matching layer (round-trip)
T_matched_1_oneway = matched_interface_T(Z_t, Z_b, Z_m1, f, f0_design, c_m1)
T_skull_match1_RT = (
    T_matched_1_oneway ** 4 *
    absorption_fraction(alpha_b, 2*d_b, f) *
    absorption_fraction(alpha_t, 2*d_t_total, f)
)

# 4. Skull, dual matching layers (round-trip)
T_matched_2_oneway = dual_matched_interface_T(
    Z_t, Z_b, Z_m_layer1, Z_m_layer2, f, f0_design, c_m_layer1, c_m_layer2
)
T_skull_match2_RT = (
    T_matched_2_oneway ** 4 *
    absorption_fraction(alpha_b, 2*d_b, f) *
    absorption_fraction(alpha_t, 2*d_t_total, f)
)

# SNR in dB
eps = 1e-30
SNR_no_skull = 10 * np.log10(T_no_skull_RT + eps)
SNR_skull_no_match = 10 * np.log10(T_skull_no_match_RT + eps)
SNR_skull_match1 = 10 * np.log10(T_skull_match1_RT + eps)
SNR_skull_match2 = 10 * np.log10(T_skull_match2_RT + eps)

# Resolution
axial_res = n_cycles * c_t / (2 * f * 1e6) * 1e3  # in mm

# ─── Plotting ───────────────────────────────────────────────────────

fig = plt.figure(figsize=(14, 16))
fig.suptitle(
    'Transcranial Ultrasound: Transmission, SNR, and Resolution',
    fontsize=16, fontweight='bold', y=0.98
)
gs = GridSpec(3, 2, hspace=0.35, wspace=0.3)

colors = ['#2ecc71', '#e74c3c', '#3498db', '#9b59b6']
labels = [
    'No skull (tissue only)',
    'Skull, no matching',
    'Skull, single $\\lambda/4$ match',
    'Skull, dual $\\lambda/4$ match'
]

# --- Plot 1: Round-trip intensity transmission (linear) ---
ax1 = fig.add_subplot(gs[0, 0])
ax1.semilogy(f, T_no_skull_RT, color=colors[0], lw=2, label=labels[0])
ax1.semilogy(f, T_skull_no_match_RT, color=colors[1], lw=2, label=labels[1])
ax1.semilogy(f, T_skull_match1_RT, color=colors[2], lw=2, label=labels[2])
ax1.semilogy(f, T_skull_match2_RT, color=colors[3], lw=2, label=labels[3])
ax1.set_xlabel('Frequency (MHz)')
ax1.set_ylabel('Round-Trip Intensity Transmission')
ax1.set_title('Round-Trip Transmission vs Frequency')
ax1.legend(fontsize=8, loc='lower left')
ax1.set_xlim(0.2, 15)
ax1.set_ylim(1e-30, 1)
ax1.grid(True, alpha=0.3)

# --- Plot 2: SNR in dB ---
ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(f, SNR_no_skull, color=colors[0], lw=2, label=labels[0])
ax2.plot(f, SNR_skull_no_match, color=colors[1], lw=2, label=labels[1])
ax2.plot(f, SNR_skull_match1, color=colors[2], lw=2, label=labels[2])
ax2.plot(f, SNR_skull_match2, color=colors[3], lw=2, label=labels[3])
ax2.axhline(-40, color='gray', ls='--', lw=1, label='SNR = -40 dB threshold')
ax2.set_xlabel('Frequency (MHz)')
ax2.set_ylabel('Round-Trip SNR (dB)')
ax2.set_title('Round-Trip SNR vs Frequency')
ax2.legend(fontsize=8, loc='lower left')
ax2.set_xlim(0.2, 15)
ax2.set_ylim(-100, 0)
ax2.grid(True, alpha=0.3)

# --- Plot 3: Axial resolution vs frequency ---
ax3 = fig.add_subplot(gs[1, 0])
ax3.plot(f, axial_res, color='#e67e22', lw=2.5)
ax3.set_xlabel('Frequency (MHz)')
ax3.set_ylabel('Axial Resolution (mm)')
ax3.set_title(f'Axial Resolution vs Frequency (n={n_cycles} cycles)')
ax3.set_xlim(0.2, 15)
ax3.set_ylim(0, 8)
ax3.grid(True, alpha=0.3)
ax3.axvspan(1, 2.5, alpha=0.15, color='red', label='Transcranial range')
ax3.axvspan(5, 15, alpha=0.15, color='green', label='Superficial range')
ax3.legend(fontsize=9)

# --- Plot 4: Single interface matching comparison ---
ax4 = fig.add_subplot(gs[1, 1])
T_unmatched_vs_f = np.full_like(f, interface_transmission(Z_t, Z_b))
T_single_match_iface = matched_interface_T(Z_t, Z_b, Z_m1, f, f0_design, c_m1)
T_dual_match_iface = dual_matched_interface_T(
    Z_t, Z_b, Z_m_layer1, Z_m_layer2, f, f0_design, c_m_layer1, c_m_layer2
)
ax4.plot(f, T_unmatched_vs_f, color=colors[1], lw=2, label='No matching')
ax4.plot(f, T_single_match_iface, color=colors[2], lw=2, label='Single $\\lambda/4$')
ax4.plot(f, T_dual_match_iface, color=colors[3], lw=2, label='Dual $\\lambda/4$')
ax4.axvline(f0_design, color='gray', ls=':', lw=1, label=f'Design freq = {f0_design} MHz')
ax4.set_xlabel('Frequency (MHz)')
ax4.set_ylabel('Interface Transmission')
ax4.set_title('Single Interface: Matching Comparison')
ax4.legend(fontsize=9)
ax4.set_xlim(0.2, 10)
ax4.set_ylim(0, 1.05)
ax4.grid(True, alpha=0.3)

# --- Plot 5: Gain from matching (dB improvement) ---
ax5 = fig.add_subplot(gs[2, 0])
gain_match1 = 10*np.log10((T_skull_match1_RT+eps)/(T_skull_no_match_RT+eps))
gain_match2 = 10*np.log10((T_skull_match2_RT+eps)/(T_skull_no_match_RT+eps))
ax5.plot(f, gain_match1, color=colors[2], lw=2, label='Single $\\lambda/4$ gain')
ax5.plot(f, gain_match2, color=colors[3], lw=2, label='Dual $\\lambda/4$ gain')
ax5.set_xlabel('Frequency (MHz)')
ax5.set_ylabel('SNR Gain Over Unmatched (dB)')
ax5.set_title('Impedance Matching Benefit')
ax5.legend(fontsize=9)
ax5.set_xlim(0.2, 10)
ax5.grid(True, alpha=0.3)

# --- Plot 6: Parameter summary table ---
ax6 = fig.add_subplot(gs[2, 1])
ax6.axis('off')
table_data = [
    ['Z_tissue', f'{Z_t/1e6:.2f} MRayl'],
    ['Z_bone', f'{Z_b/1e6:.2f} MRayl'],
    ['Z_match (single)', f'{Z_m1/1e6:.2f} MRayl'],
    ['Z_match1 (dual)', f'{Z_m_layer1/1e6:.2f} MRayl'],
    ['Z_match2 (dual)', f'{Z_m_layer2/1e6:.2f} MRayl'],
    ['Bone absorption', f'{alpha_b} dB/cm/MHz'],
    ['Tissue absorption', f'{alpha_t} dB/cm/MHz'],
    ['Skull thickness', f'{d_b} cm'],
    ['Tissue path', f'{d_t_total} cm'],
    ['Design frequency', f'{f0_design} MHz'],
    ['Unmatched T (1 iface)', f'{interface_transmission(Z_t,Z_b):.4f}'],
    ['Unmatched T (2 iface)', f'{interface_transmission(Z_t,Z_b)**2:.4f}'],
]
table = ax6.table(
    cellText=table_data,
    colLabels=['Parameter', 'Value'],
    loc='center',
    cellLoc='left',
    colWidths=[0.5, 0.4]
)
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 1.4)
for key, cell in table.get_celld().items():
    if key[0] == 0:
        cell.set_facecolor('#3498db')
        cell.set_text_props(color='white', fontweight='bold')
    else:
        cell.set_facecolor('#f8f9fa' if key[0] % 2 == 0 else 'white')
ax6.set_title('Parameters Used', fontweight='bold', pad=20)

plt.savefig('/home/claude/ultrasound_comparison.png', dpi=150, bbox_inches='tight')
plt.close()

# ─── Print Key Results ──────────────────────────────────────────────

print("=" * 65)
print("TRANSCRANIAL ULTRASOUND TRANSMISSION ANALYSIS")
print("=" * 65)

for freq_check in [1.0, 2.0, 5.0, 10.0]:
    idx = np.argmin(np.abs(f - freq_check))
    print(f"\n--- At {freq_check} MHz ---")
    print(f"  Axial resolution:        {axial_res[idx]:.2f} mm")
    print(f"  RT no skull:             {SNR_no_skull[idx]:.1f} dB")
    print(f"  RT skull, no match:      {SNR_skull_no_match[idx]:.1f} dB")
    print(f"  RT skull, single match:  {SNR_skull_match1[idx]:.1f} dB")
    print(f"  RT skull, dual match:    {SNR_skull_match2[idx]:.1f} dB")
    if T_skull_no_match_RT[idx] > 0:
        print(f"  Matching gain (single):  {gain_match1[idx]:.1f} dB")
        print(f"  Matching gain (dual):    {gain_match2[idx]:.1f} dB")

print("\n" + "=" * 65)
