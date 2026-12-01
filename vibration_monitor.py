"""
Vibration-Based Machine Condition Monitoring System (virtual DAQ)
=================================================================
Simulates an IEPE accelerometer (100 mV/g) on the bearing housing of a 4-pole
induction motor with a 6205 deep-groove ball bearing, and implements the full
signal-processing chain used in industrial predictive-maintenance systems:

  accelerometer -> 8th-order Butterworth anti-aliasing filter -> 16-bit ADC (12.8 kS/s)
  -> time-domain features (RMS, peak, crest factor, kurtosis)
  -> FFT (Hann window) + frequency-domain integration to velocity
  -> ISO 10816-3 severity zone (A/B/C/D)
  -> envelope analysis (band-pass + Hilbert demodulation) for bearing defects
  -> rule-based diagnosis: healthy / unbalance / misalignment / outer-race / inner-race fault

A Monte-Carlo test (random speed, amplitudes, noise) reports diagnostic accuracy.
Outputs: plots + summary in ./results
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal
from scipy.stats import kurtosis

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
G = 9.81

# ----------------------------------------------------------------- DAQ settings
FS_ANALOG = 51_200        # "continuous-time" simulation rate
DECIM = 4
FS = FS_ANALOG // DECIM   # 12 800 S/s ADC
DURATION = 2.0            # s per record -> 0.5 Hz FFT resolution
SENS = 0.100              # V/g accelerometer sensitivity
ADC_BITS, ADC_RANGE = 16, 5.0
RESONANCE = 3_000.0       # housing structural resonance excited by bearing impacts [Hz]

# 6205 bearing geometry
N_BALLS, D_BALL, D_PITCH, PHI = 9, 7.94, 39.04, 0.0


def bearing_freqs(fr):
    r = D_BALL / D_PITCH * np.cos(PHI)
    return dict(BPFO=N_BALLS / 2 * fr * (1 - r), BPFI=N_BALLS / 2 * fr * (1 + r))


CLASSES = ["healthy", "unbalance", "misalignment", "outer_race", "inner_race"]


# ----------------------------------------------------------------- signal synthesis
def synthesize(cls, rpm, rng, interference_hz=None, incipient=False):
    """Return continuous-time acceleration [g] at FS_ANALOG for a given machine condition.
    incipient=True: early-stage faults (weak impacts, milder rotor faults) buried in heavier noise."""
    t = np.arange(int(DURATION * FS_ANALOG)) / FS_ANALOG
    fr = rpm / 60
    u = lambda lo, hi: rng.uniform(lo, hi)
    a1, a2 = u(0.008, 0.025), u(0.002, 0.008)              # residual unbalance / alignment
    k = 0.6 if incipient else 1.0
    if cls == "unbalance":
        a1 = k * u(0.10, 0.25)
    elif cls == "misalignment":
        a1, a2 = k * u(0.04, 0.08), k * u(0.10, 0.20)
    x = a1 * np.sin(2 * np.pi * fr * t + u(0, 6.28)) \
        + a2 * np.sin(2 * np.pi * 2 * fr * t + u(0, 6.28)) \
        + 0.6 * a2 * np.sin(2 * np.pi * 3 * fr * t + u(0, 6.28))
    x += 0.004 * np.sin(2 * np.pi * 100 * t)                # electrical 2x line frequency

    if cls in ("outer_race", "inner_race"):
        bf = bearing_freqs(fr)
        f_def = bf["BPFO"] if cls == "outer_race" else bf["BPFI"]
        period = 1 / f_def
        n_imp = int(DURATION / period)
        times = np.arange(n_imp) * period + rng.normal(0, 0.01 * period, n_imp)   # ~1 % slip jitter
        amps = np.full(n_imp, u(0.08, 0.4) if incipient else u(0.5, 1.5))
        if cls == "inner_race":   # defect rotates with shaft -> load-zone amplitude modulation
            amps *= 0.55 + 0.45 * np.cos(2 * np.pi * fr * times)
        imp = np.zeros_like(t)
        idx = np.clip((times * FS_ANALOG).astype(int), 0, len(t) - 1)
        np.add.at(imp, idx, amps)
        tk = np.arange(int(0.01 * FS_ANALOG)) / FS_ANALOG
        kernel = np.exp(-tk / 0.0006) * np.sin(2 * np.pi * RESONANCE * tk)       # ringing response
        x += signal.fftconvolve(imp, kernel)[: len(t)]

    x += rng.normal(0, u(0.08, 0.20) if incipient else u(0.02, 0.06), len(t))               # broadband machine/process noise
    if interference_hz:                                     # e.g. VFD switching pickup
        x += 0.3 * np.sin(2 * np.pi * interference_hz * t)
    return x


def acquire(x_g, aa_filter=True):
    """Anti-aliasing filter + decimation + ADC quantisation. Returns acceleration [g] at FS."""
    if aa_filter:
        sos = signal.butter(8, 0.4 * FS, fs=FS_ANALOG, output="sos")   # 5.12 kHz cut-off
        x_g = signal.sosfilt(sos, x_g)
    v = np.clip(x_g[::DECIM] * SENS, -ADC_RANGE, ADC_RANGE)
    lsb = 2 * ADC_RANGE / 2**ADC_BITS
    return np.round(v / lsb) * lsb / SENS


# ----------------------------------------------------------------- feature extraction
def amplitude_spectrum(x, fs):
    w = np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x * w)) * 2 / w.sum()
    return np.fft.rfftfreq(len(x), 1 / fs), spec


def velocity_mm_s(acc_g, fs, band=(10, 1000)):
    """Frequency-domain integration of acceleration -> band-limited velocity [mm/s]."""
    a = np.fft.rfft(acc_g * G)
    f = np.fft.rfftfreq(len(acc_g), 1 / fs)
    v = np.zeros_like(a)
    m = (f >= band[0]) & (f <= band[1])
    v[m] = a[m] / (2j * np.pi * f[m])
    return np.fft.irfft(v, len(acc_g)) * 1e3


def iso10816_zone(v_rms):
    # ISO 10816-3, group 2 machines (15-300 kW), rigid foundation
    for lim, z in ((1.4, "A"), (2.8, "B"), (4.5, "C")):
        if v_rms < lim:
            return z
    return "D"


def peak_near(f, s, f0, tol=0.02):
    m = (f > f0 * (1 - tol)) & (f < f0 * (1 + tol))
    return s[m].max() if m.any() else 0.0


def envelope_spectrum(acc, fs):
    sos = signal.butter(4, [2_000, 4_500], btype="bandpass", fs=fs, output="sos")
    env = np.abs(signal.hilbert(signal.sosfiltfilt(sos, acc)))
    return amplitude_spectrum(env - env.mean(), fs)


def analyse(acc, rpm):
    fr = rpm / 60
    vel = velocity_mm_s(acc, FS)
    fv, sv = amplitude_spectrum(vel, FS)
    fe, se = envelope_spectrum(acc, FS)
    bf = bearing_freqs(fr)
    floor = np.median(se[(fe > 10) & (fe < 500)])
    score = {k: sum(peak_near(fe, se, h * f0) for h in (1, 2, 3)) / (3 * floor) for k, f0 in bf.items()}
    feat = dict(
        acc_rms=np.sqrt(np.mean(acc**2)),
        acc_peak=np.max(np.abs(acc)),
        kurtosis=kurtosis(acc, fisher=False),
        vel_rms=np.sqrt(np.mean(vel**2)),
        v1x=peak_near(fv, sv, fr), v2x=peak_near(fv, sv, 2 * fr),
        bpfo_score=score["BPFO"], bpfi_score=score["BPFI"],
    )
    feat["crest"] = feat["acc_peak"] / feat["acc_rms"]
    feat["zone"] = iso10816_zone(feat["vel_rms"])
    feat["diagnosis"] = diagnose(feat)
    return feat, (fv, sv), (fe, se), bf


def diagnose(ft):
    # 1. bearing defects: envelope-spectrum harmonics well above the noise floor
    if max(ft["bpfo_score"], ft["bpfi_score"]) > 8:
        return "outer_race" if ft["bpfo_score"] >= ft["bpfi_score"] else "inner_race"
    # 2. rotor faults only flagged when overall severity leaves zone A/B
    if ft["zone"] in ("C", "D"):
        return "misalignment" if ft["v2x"] > 0.5 * ft["v1x"] else "unbalance"
    return "healthy"


# ----------------------------------------------------------------- main
def main():
    lines = []
    log = lambda s="": (print(s), lines.append(s))
    rng = np.random.default_rng(7)
    rpm = 1480

    bf = bearing_freqs(rpm / 60)
    log(f"Shaft 1X = {rpm/60:.2f} Hz | BPFO = {bf['BPFO']:.1f} Hz | BPFI = {bf['BPFI']:.1f} Hz")
    log(f"DAQ: {FS} S/s, {ADC_BITS}-bit, {DURATION:.0f} s record, df = {1/DURATION:.2f} Hz\n")

    # ---- per-class dashboard
    fig, ax = plt.subplots(len(CLASSES), 3, figsize=(16, 3 * len(CLASSES)))
    log(f"{'condition':14s}{'vRMS mm/s':>10s}{'ISO':>5s}{'kurt':>7s}{'crest':>7s}"
        f"{'1X':>7s}{'2X':>7s}{'BPFO sc':>9s}{'BPFI sc':>9s}  diagnosis")
    for i, cls in enumerate(CLASSES):
        acc = acquire(synthesize(cls, rpm, rng))
        ft, (fv, sv), (fe, se), bf = analyse(acc, rpm)
        log(f"{cls:14s}{ft['vel_rms']:10.2f}{ft['zone']:>5s}{ft['kurtosis']:7.2f}{ft['crest']:7.2f}"
            f"{ft['v1x']:7.2f}{ft['v2x']:7.2f}{ft['bpfo_score']:9.1f}{ft['bpfi_score']:9.1f}  {ft['diagnosis']}")
        t = np.arange(len(acc)) / FS
        n = int(0.2 * FS)
        ax[i, 0].plot(t[:n] * 1e3, acc[:n], lw=.6)
        ax[i, 0].set(ylabel=f"{cls}\nacc [g]", title=f"kurtosis {ft['kurtosis']:.1f}, crest {ft['crest']:.1f}")
        ax[i, 1].plot(fv, sv, lw=.8); ax[i, 1].set_xlim(0, 300)
        for h in (1, 2, 3):
            ax[i, 1].axvline(h * rpm / 60, color="r", ls=":", lw=.8)
        ax[i, 1].set(ylabel="vel [mm/s pk]", title=f"Velocity spectrum | {ft['vel_rms']:.2f} mm/s RMS, ISO zone {ft['zone']}")
        ax[i, 2].plot(fe, se, lw=.8); ax[i, 2].set_xlim(0, 500)
        for h in (1, 2, 3):
            ax[i, 2].axvline(h * bf["BPFO"], color="g", ls=":", lw=.8)
            ax[i, 2].axvline(h * bf["BPFI"], color="m", ls=":", lw=.8)
        ax[i, 2].set(ylabel="env [g]", title=f"Envelope spectrum -> diagnosis: {ft['diagnosis'].upper()}")
    ax[-1, 0].set_xlabel("time [ms]"); ax[-1, 1].set_xlabel("Hz (red: 1X/2X/3X)")
    ax[-1, 2].set_xlabel("Hz (green: BPFO, magenta: BPFI harmonics)")
    for a in ax.flat: a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "1_condition_dashboard.png"), dpi=110); plt.close(fig)

    # ---- anti-aliasing demonstration: 9.5 kHz VFD pickup aliases to 3.3 kHz without AA filter
    x = synthesize("healthy", rpm, rng, interference_hz=9_500)
    fig, ax = plt.subplots(figsize=(10, 3.5))
    for aa, lab in ((False, "no anti-alias filter"), (True, "8th-order Butterworth AA filter")):
        f, s = amplitude_spectrum(acquire(x, aa_filter=aa), FS)
        ax.semilogy(f, s + 1e-6, lw=.8, label=lab)
    ax.axvline(FS - 9_500, color="r", ls=":", label=f"alias of 9.5 kHz at {FS-9500} Hz (inside envelope band)")
    ax.set(xlabel="Hz", ylabel="acc [g]", title="Aliasing of out-of-band interference"); ax.legend(fontsize=8)
    ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(os.path.join(OUT, "2_anti_aliasing.png"), dpi=130); plt.close(fig)

    # ---- Monte-Carlo validation: developed faults and incipient (early-stage) faults
    trials = 40
    for incipient, tag in ((False, "developed faults"), (True, "incipient faults + heavy noise")):
        conf = np.zeros((len(CLASSES), len(CLASSES)), int)
        for i, cls in enumerate(CLASSES):
            for _ in range(trials):
                r = rpm * rng.uniform(0.97, 1.02)          # speed from tachometer
                ft = analyse(acquire(synthesize(cls, r, rng, incipient=incipient)), r)[0]
                conf[i, CLASSES.index(ft["diagnosis"])] += 1
        acc_pct = np.trace(conf) / conf.sum() * 100
        log(f"\nMonte-Carlo validation [{tag}]: {trials} randomised records per class "
            f"(speed -3..+2 %, random amplitudes & noise)")
        log(f"Overall diagnostic accuracy: {acc_pct:.1f} %")
        log("Confusion matrix (rows = true, cols = predicted):")
        log(" " * 14 + "".join(f"{c[:9]:>10s}" for c in CLASSES))
        for i, c in enumerate(CLASSES):
            log(f"{c:14s}" + "".join(f"{v:10d}" for v in conf[i]))

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.imshow(conf, cmap="Blues")
        ax.set_xticks(range(5), CLASSES, rotation=30); ax.set_yticks(range(5), CLASSES)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, conf[i, j], ha="center", va="center", color="w" if conf[i, j] > trials / 2 else "k")
        ax.set(xlabel="predicted", ylabel="true", title=f"{tag}: accuracy {acc_pct:.1f} %")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"3_confusion_{'incipient' if incipient else 'developed'}.png"), dpi=130)
        plt.close(fig)

    with open(os.path.join(OUT, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nPlots and summary written to {OUT}")


if __name__ == "__main__":
    main()
