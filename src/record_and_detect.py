"""
record_and_detect.py  —  Enhanced CLI Version
===============================================
Records 5 seconds of stereo audio and determines sound direction.

ENHANCEMENTS OVER ORIGINAL:
  1. Fixed docstring (was wrong "30 seconds")
  2. Uses updated run_gcc_phat (5 return values)
  3. mic_spacing as CLI input — not hardcoded
  4. GCC weighting selectable
  5. PSLR confidence instead of np.max(cc)*100
  6. Kalman filter applied to result
  7. VAD-aware: explains when frame is too quiet
  8. Saves WAV correctly (file name matches duration)
"""

import numpy as np
import time
import sys
import os

try:
    import sounddevice as sd
except ImportError:
    print("Error: 'sounddevice' missing.  Run: pip install sounddevice")
    sys.exit(1)

from scipy.io import wavfile

sys.path.insert(0, os.path.dirname(__file__))

# ── Import all enhancements ───────────────────────────────────────────────
from gcc_phat import run_gcc_phat, AngleKalmanFilter

FS       = 16000
DURATION = 5   # seconds


def main():
    print("\n" + "=" * 60)
    print("  5-SECOND RECORDING & DIRECTION DETECTION  (Enhanced)")
    print("=" * 60)

    # ── List stereo-capable devices ───────────────────────────────────────
    devices = sd.query_devices()
    print("\nAvailable Stereo Audio Devices:")
    for i, dev in enumerate(devices):
        if dev['max_input_channels'] >= 2:
            print(f"  [{i}] {dev['name']}  (channels: {dev['max_input_channels']})")

    # ── Device selection ──────────────────────────────────────────────────
    dev_str = input("\nEnter device ID (or press Enter for default): ").strip()
    try:
        dev_id = int(dev_str)
    except ValueError:
        dev_id = None
        print("Using default microphone.")

    # ── ENHANCEMENT: mic spacing input ────────────────────────────────────
    # Original hardcoded 0.3 m — wrong for most laptops.
    # User should measure the physical distance between mic elements.
    spacing_str = input(
        "Enter mic spacing in metres (e.g. 0.15 for laptop, 0.30 for wide array): "
    ).strip()
    try:
        mic_spacing = float(spacing_str)
        if mic_spacing <= 0 or mic_spacing > 1.0:
            raise ValueError
    except ValueError:
        mic_spacing = 0.15
        print("  Invalid input — using default 0.15 m")

    # ── ENHANCEMENT: GCC weighting selection ─────────────────────────────
    print("\nGCC Weighting options:")
    print("  phat  — best in quiet/anechoic conditions (original)")
    print("  scot  — better in normal rooms with reflections (recommended)")
    print("  roth  — use when mic1 channel is noisier")
    weighting = input("Choose weighting [phat/scot/roth, default=phat]: ").strip().lower()
    if weighting not in ('phat', 'scot', 'roth'):
        weighting = 'phat'
        print("  Using default: phat")

    # ── Record ────────────────────────────────────────────────────────────
    print(f"\n[INFO] Recording starts in 1 second. Speak or clap!")
    time.sleep(1)
    print("\n>>> START RECORDING <<<")

    try:
        recording = sd.rec(
            int(DURATION * FS),
            samplerate=FS, channels=2,
            device=dev_id, dtype='float32'
        )
        sd.wait()
        print(">>> RECORDING FINISHED <<<")
    except Exception as e:
        print(f"\nFailed to record: {e}")
        sys.exit(1)

    if recording.shape[1] < 2:
        print("\nError: Only 1 channel recorded. Need a stereo microphone.")
        sys.exit(1)

    # ── Save WAV ──────────────────────────────────────────────────────────
    os.makedirs("../data", exist_ok=True)
    save_path    = "../data/recorded_5s.wav"   # FIXED: was "recorded_30s.wav"
    rec_int16    = (recording * 32767).astype(np.int16)
    wavfile.write(save_path, FS, rec_int16)
    print(f"\n[INFO] Saved to: {save_path}")

    # ── Find loudest 1-second chunk ───────────────────────────────────────
    print("[INFO] Finding loudest segment...")
    chunk_size  = FS
    num_chunks  = len(recording) // chunk_size
    best_chunk, max_vol = None, 0.0

    for i in range(num_chunks):
        chunk = recording[i * chunk_size:(i + 1) * chunk_size]
        vol   = np.max(np.abs(chunk))
        if vol > max_vol:
            max_vol    = vol
            best_chunk = chunk

    if max_vol < 0.001:
        print("\n[ERROR] Recording was completely silent.")
        sys.exit(0)

    mic1 = best_chunk[:, 0]
    mic2 = best_chunk[:, 1]

    # ── ENHANCEMENT: call updated run_gcc_phat ────────────────────────────
    # New signature returns (angle, tdoa, confidence, cc, lags)
    # use_multiframe=True for robust overlapping-frame fusion
    print(f"[INFO] Running enhanced GCC-PHAT  (weighting={weighting}, "
          f"mic_spacing={mic_spacing} m)...\n")

    angle, tdoa, confidence, cc, lags = run_gcc_phat(
        mic1, mic2,
        fs=FS,
        mic_spacing=mic_spacing,
        weighting=weighting,
        vad_threshold=0.002,
        use_multiframe=True,
        verbose=True
    )

    # ── Handle silent result ──────────────────────────────────────────────
    if angle is None:
        print("\n[RESULT] No directional sound detected — frame was silent after filtering.")
        print("  Try speaking louder or getting closer to the microphone.")
        sys.exit(0)

    # ── ENHANCEMENT: Kalman filter on angle ───────────────────────────────
    # Single measurement — Kalman mainly applies the confidence-weighting here.
    # In live/streaming mode the Kalman would track across many frames.
    kf = AngleKalmanFilter(Q=1.0, R=20.0)
    smooth_angle, std_deg = kf.step(angle, confidence)

    # ── Direction classification ──────────────────────────────────────────
    if smooth_angle < 85.0:
        position = "LEFT SIDE"
    elif smooth_angle > 95.0:
        position = "RIGHT SIDE"
    else:
        position = "CENTER"

    # ── Print full results ────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"  RESULT: Sound came from the  {position}")
    print("─" * 60)
    print(f"  Raw GCC angle         : {angle:.2f}°")
    print(f"  Kalman-smoothed angle : {smooth_angle:.2f}°")
    print(f"  Kalman uncertainty    : ±{std_deg:.1f}° (1σ)")
    print(f"  TDOA estimate         : {tdoa*1000:.4f} ms")
    print(f"  GCC weighting used    : {weighting}")
    print(f"  Mic spacing           : {mic_spacing} m")
    print("=" * 60 + "\n")

    # ── TTS feedback ──────────────────────────────────────────────────────
    try:
        import pyttsx3
        engine = pyttsx3.init()
        spoken = position.lower().replace(" side", "")
        engine.say(f"Loudest sound detected from the {spoken}")
        engine.runAndWait()
    except Exception:
        pass   # TTS is optional — silent fail is fine


if __name__ == "__main__":
    main()
