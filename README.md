# Vibration-Based Machine Condition Monitoring System

A virtual data-acquisition and diagnostics system for predictive maintenance of rotating machines. An accelerometer on a motor bearing housing (6205 bearing, 1480 rpm) is simulated. The program processes the signal the way industrial condition-monitoring systems (SKF, Emerson AMS, etc.) do and diagnoses the fault automatically.

```
Accelerometer (100 mV/g) ─► 8th-order Butterworth anti-alias ─► 16-bit ADC @ 12.8 kS/s
     ├─► Time features: RMS, peak, crest factor, kurtosis
     ├─► Hann-window FFT ─► frequency-domain integration ─► velocity RMS ─► ISO 10816-3 zone A/B/C/D
     ├─► Band-pass 2–4.5 kHz ─► Hilbert envelope ─► envelope spectrum ─► BPFO / BPFI detection
     └─► Rule-based diagnosis: healthy | unbalance | misalignment | outer-race | inner-race
```

## Physics modelled
- **Unbalance**: dominant 1X component.
- **Misalignment**: strong 2X (and 3X) components.
- **Bearing defects**: periodic impacts at BPFO = 88.4 Hz or BPFI = 133.6 Hz, computed from the bearing geometry. Each impact rings the housing's 3 kHz resonance. Impact timing has 1 % random slip. Inner-race impacts are amplitude-modulated by shaft rotation, which produces the 1X sidebands seen in the envelope spectrum.
- **Interference**: broadband noise and 100 Hz electrical vibration. An optional 9.5 kHz VFD interference tone shows why anti-aliasing matters. Without the filter it aliases to 3.3 kHz, inside the envelope band.

## Key results
- All five machine conditions are diagnosed correctly. Each condition has a clear signature: kurtosis is about 3 for a healthy machine and above 20 for bearing faults, and the envelope-spectrum peak sits 30–90× above the noise floor.
- **Monte-Carlo validation** used 200 randomised records (speed −3 to +2 %, random amplitudes and noise):
  - Developed faults: **100 % accuracy**
  - Incipient faults buried in 3× heavier noise: **72.5 % accuracy**, with **zero false alarms** and **zero confusion between fault types**. All errors are missed early faults, the expected trade-off for a conservative alarm threshold.

## Plots
![Condition dashboard](results/1_condition_dashboard.png)
![Anti-aliasing demonstration](results/2_anti_aliasing.png)

| Developed faults | Incipient faults |
|---|---|
| ![](results/3_confusion_developed.png) | ![](results/3_confusion_incipient.png) |

## Run
```
pip install -r requirements.txt
python vibration_monitor.py
```
Outputs in `results/`: condition dashboard, anti-aliasing demo, confusion matrices and `summary.txt`.

## CV bullet points
- Developed a **vibration-based condition monitoring system** in Python. It covers accelerometer signal acquisition, anti-aliasing filtering, FFT, frequency-domain integration to velocity and **ISO 10816-3 severity classification**.
- Implemented **envelope analysis (Hilbert demodulation)** to detect rolling-element bearing defects at their characteristic frequencies (BPFO/BPFI) computed from bearing geometry.
- Built a rule-based diagnostic engine for unbalance, misalignment, and outer- and inner-race faults. It reached **100 % accuracy on 200 Monte-Carlo test cases** and 72.5 % on incipient faults under heavy noise, with zero false alarms.

## Possible hardware extension
ADXL345/ADXL1002 accelerometer + ESP32 (or a NI myDAQ) on a small DC motor with an added eccentric mass for unbalance. Use `analyse()` unchanged on the recorded data, or validate on the public CWRU bearing dataset.
