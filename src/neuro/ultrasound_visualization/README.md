# Pulsatile Vessel Ultrasound Doppler Simulator

Signal-level simulation of the reflected ultrasound echo from a contracting and
expanding blood vessel, with interactive color Doppler and power Doppler.

The color and power Doppler maps are not drawn. A cloud of moving point
scatterers produces a simulated IQ slow-time datacube, and the maps are estimated
from it with the Kasai autocorrelation estimator, so aliasing, wall filtering,
Doppler-angle sensitivity and ensemble length all behave realistically.

## Files
- `doppler_sim.py` : the physics and signal-processing core (imported by both front ends).
- `doppler_gui.py` : standalone interactive Matplotlib GUI.
- `ultrasound_doppler.ipynb` : notebook front end using ipywidgets.

Keep all three in the same folder.

## Requirements
```
pip install numpy scipy matplotlib ipywidgets
```
(`ipywidgets` is only needed for the notebook.)

## Run the script
```
python doppler_gui.py
```
A window opens with four live panels (B-mode + color Doppler, B-mode + power
Doppler, the Doppler spectrum at the brightest sample volume, and the cardiac
velocity / vessel-radius waveforms), sliders, and a Play button that animates the
vessel through the cardiac cycle.

## Run the notebook
Open `ultrasound_doppler.ipynb` in Jupyter and run all cells. Use the sliders and
the Play widget. For smoother animation, install `ipympl` and change
`%matplotlib inline` to `%matplotlib widget`.

## Things to try
- Lower the PRF or raise peak velocity until the color Doppler aliases (red flips
  to blue inside the vessel; the spectrum wraps at the Nyquist edge).
- Push the Doppler angle toward 80 degrees: color velocity gets noisy while power
  Doppler barely changes (it is largely angle independent).
- Set the wall filter order to 0 during systolic wall distension to see wall
  clutter leak into the maps, then raise it to clean the display.
- Compare color vs power at low diastolic flow: power Doppler keeps filling the
  lumen while color fades, showing its greater sensitivity to slow flow.
