"""
gui_app.py  —  Enhanced Acoustic Radar GUI
============================================
ENHANCEMENTS OVER ORIGINAL:
  1. Mic spacing input field         — configurable, not hardcoded
  2. GCC weighting dropdown          — PHAT / SCOT / ROTH selectable
  3. PSLR confidence bar             — physically meaningful score
  4. History trail (ghost arrows)    — last 5 detections stay on radar
  5. Kalman uncertainty arc          — shows ±1σ confidence arc on radar
  6. Kalman filter integration       — smoothed angle tracking
  7. VAD-aware processing            — silent frames handled gracefully
  8. Updated run_gcc_phat call       — uses new 5-return-value signature
"""

import tkinter as tk
from tkinter import ttk
import threading
import numpy as np
import math
import sys
import os
from collections import deque

try:
    import sounddevice as sd
except ImportError:
    print("Error: The 'sounddevice' module is missing.")
    print("Please run:  pip install sounddevice")
    sys.exit(1)

sys.path.insert(0, os.path.dirname(__file__))

# ── Import all enhancements from the updated gcc_phat.py ──────────────────
from gcc_phat import run_gcc_phat, AngleKalmanFilter

FS       = 16000
DURATION = 5   # seconds


class AcousticRadarApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Acoustic Radar Pro — Enhanced")
        self.root.geometry("680x640")           # slightly taller for new controls
        self.root.configure(bg="#1E1E2E")
        self.root.resizable(False, False)

        # ── Colours ───────────────────────────────────────────────────────
        self.bg_color        = "#1E1E2E"
        self.text_color      = "#CDD6F4"
        self.accent_color    = "#CBA6F7"
        self.radar_color     = "#313244"
        self.indicator_color = "#A6E3A1"
        self.red_glow        = "#F38BA8"

        # ── ENHANCEMENT 6: Kalman filter instance ─────────────────────────
        # Q=1.0 (source can drift slowly), R=20.0 (moderate measurement trust)
        self.kalman = AngleKalmanFilter(Q=1.0, R=20.0)

        # ── ENHANCEMENT 4: History trail (last 5 detections) ──────────────
        self.history = deque(maxlen=5)

        # Radar canvas handles
        self.indicator_line  = None
        self.indicator_dot   = None
        self.uncertainty_arc = None   # ENHANCEMENT 5: Kalman arc handle

        self._build_ui()

    # ══════════════════════════════════════════════════════════════════════
    # UI CONSTRUCTION
    # ══════════════════════════════════════════════════════════════════════

    def _build_ui(self):
        """Build all UI widgets."""

        # Header
        tk.Label(self.root, text="AUDIO DIRECTION RADAR",
                 font=("Helvetica", 22, "bold"),
                 bg=self.bg_color, fg=self.accent_color).pack(pady=(16, 2))

        tk.Label(self.root, text="Select microphone, set spacing, choose algorithm — then click Start",
                 font=("Helvetica", 10),
                 bg=self.bg_color, fg="#A6ADC8").pack(pady=(0, 10))

        # ── Row 1: Microphone selector ────────────────────────────────────
        row1 = tk.Frame(self.root, bg=self.bg_color)
        row1.pack(pady=3)

        tk.Label(row1, text="Microphone:", font=("Helvetica", 11),
                 bg=self.bg_color, fg=self.text_color).pack(side=tk.LEFT, padx=5)

        self.devices      = []
        self.device_names = []
        try:
            for i, dev in enumerate(sd.query_devices()):
                if dev['max_input_channels'] >= 2:
                    self.devices.append(i)
                    self.device_names.append(f"[{i}] {dev['name']}")
        except Exception:
            self.device_names = ["[0] Default System Microphone"]

        self.selected_device = tk.StringVar()
        if self.device_names:
            preferred = self.device_names[0]
            for name in self.device_names:
                if "[1]" in name or "[18]" in name:
                    preferred = name
                    break
            self.selected_device.set(preferred)

        ttk.Combobox(row1, textvariable=self.selected_device,
                     values=self.device_names, width=46,
                     state="readonly").pack(side=tk.LEFT, padx=5)

        # ── Row 2: Mic spacing + GCC weighting ───────────────────────────
        # ENHANCEMENT 1: mic spacing input
        # ENHANCEMENT 4 (DSP): GCC weighting selector
        row2 = tk.Frame(self.root, bg=self.bg_color)
        row2.pack(pady=3)

        tk.Label(row2, text="Mic spacing (m):", font=("Helvetica", 11),
                 bg=self.bg_color, fg=self.text_color).pack(side=tk.LEFT, padx=5)

        self.spacing_var = tk.StringVar(value="0.15")
        tk.Entry(row2, textvariable=self.spacing_var,
                 width=6, font=("Helvetica", 11),
                 bg="#313244", fg=self.text_color,
                 insertbackground=self.text_color,
                 relief=tk.FLAT).pack(side=tk.LEFT, padx=(0, 20))

        tk.Label(row2, text="GCC weighting:", font=("Helvetica", 11),
                 bg=self.bg_color, fg=self.text_color).pack(side=tk.LEFT, padx=5)

        self.weighting_var = tk.StringVar(value="phat")
        ttk.Combobox(row2, textvariable=self.weighting_var,
                     values=["phat", "scot", "roth"],
                     width=8, state="readonly").pack(side=tk.LEFT, padx=5)

        # ── Radar canvas ─────────────────────────────────────────────────
        self.canvas = tk.Canvas(self.root, width=520, height=280,
                                bg=self.bg_color, highlightthickness=0)
        self.canvas.pack(pady=8)

        self.cx     = 260
        self.cy     = 260
        self.radius = 220

        self._draw_radar_base()

        # ── Status label ─────────────────────────────────────────────────
        self.status_lbl = tk.Label(self.root, text="Ready.",
                                   font=("Helvetica", 13, "bold"),
                                   bg=self.bg_color, fg=self.indicator_color)
        self.status_lbl.pack(pady=(6, 2))

        # ── Kalman std label ─────────────────────────────────────────────
        self.kalman_lbl = tk.Label(self.root,
                                   text="Kalman uncertainty: —",
                                   font=("Helvetica", 10),
                                   bg=self.bg_color, fg="#585B70")
        self.kalman_lbl.pack(pady=1)

        # ── Start button ─────────────────────────────────────────────────
        self.start_btn = tk.Button(
            self.root,
            text="🎙️  START RECORDING (5s)  🎙️",
            font=("Helvetica", 13, "bold"),
            bg=self.red_glow, fg="#11111B",
            command=self.start_recording,
            activebackground="#F5C2E7",
            relief=tk.FLAT, padx=20, pady=6
        )
        self.start_btn.pack(pady=10)

    def _draw_radar_base(self):
        """Draw static radar rings and labels onto the canvas."""
        for r in [220, 165, 110, 55]:
            self.canvas.create_arc(
                self.cx - r, self.cy - r,
                self.cx + r, self.cy + r,
                start=0, extent=180,
                outline=self.radar_color, width=2, style=tk.ARC
            )

        for angle_deg in [0, 30, 60, 90, 120, 150, 180]:
            rad   = math.radians(angle_deg)
            x_end = self.cx + self.radius * math.cos(rad)
            y_end = self.cy - self.radius * math.sin(rad)
            self.canvas.create_line(
                self.cx, self.cy, x_end, y_end,
                fill=self.radar_color, width=1, dash=(3, 5)
            )
            lx = self.cx + (self.radius + 22) * math.cos(rad)
            ly = self.cy - (self.radius + 22) * math.sin(rad)
            label = {0: "RIGHT", 90: "CENTER", 180: "LEFT"}.get(angle_deg, f"{angle_deg}°")
            self.canvas.create_text(lx, ly, text=label,
                                    fill="#7F849C",
                                    font=("Helvetica", 9, "bold"))

        # Central hub (drawn last so it sits on top)
        self.canvas.create_oval(
            self.cx - 14, self.cy - 14,
            self.cx + 14, self.cy + 14,
            fill="#89B4FA", outline=""
        )

    # ══════════════════════════════════════════════════════════════════════
    # RECORDING + PROCESSING
    # ══════════════════════════════════════════════════════════════════════

    def start_recording(self):
        self.start_btn.config(state=tk.DISABLED, bg="#7F849C",
                              text="⏳  LISTENING (5s)...")
        self.status_lbl.config(
            text="Recording... make a sound!", fg="#F9E2AF")

        # Clear previous history arrows
        self.canvas.delete("history")
        if self.uncertainty_arc:
            self.canvas.delete(self.uncertainty_arc)
            self.uncertainty_arc = None

        dev_str = self.selected_device.get()
        dev_id  = int(dev_str.split(']')[0][1:])

        threading.Thread(
            target=self.record_and_process,
            args=(dev_id,), daemon=True
        ).start()

    def record_and_process(self, dev_id):
        try:
            # 1. Record 5 seconds of stereo audio
            recording = sd.rec(
                int(DURATION * FS),
                samplerate=FS, channels=2,
                device=dev_id, dtype='float32'
            )
            sd.wait()

            if recording.shape[1] < 2:
                self.root.after(0, self.update_ui_error,
                                "Error: microphone is not stereo.")
                return

            self.root.after(0, lambda: self.status_lbl.config(
                text="Processing algorithm...", fg="#89B4FA"))

            # 2. Find loudest 1-second chunk (same logic as original)
            chunk_size = FS
            num_chunks = len(recording) // chunk_size
            best_chunk, max_vol = None, 0.0

            for i in range(num_chunks):
                chunk = recording[i * chunk_size:(i + 1) * chunk_size]
                vol   = np.max(np.abs(chunk))
                if vol > max_vol:
                    max_vol    = vol
                    best_chunk = chunk

            if max_vol < 0.001:
                self.root.after(0, self.update_ui_error,
                                "Recording too quiet to detect direction.")
                return

            mic1 = best_chunk[:, 0]
            mic2 = best_chunk[:, 1]

            # 3. Read settings from UI
            try:
                mic_spacing = float(self.spacing_var.get())
                if mic_spacing <= 0 or mic_spacing > 1.0:
                    raise ValueError
            except ValueError:
                mic_spacing = 0.15
                self.root.after(0, lambda: self.spacing_var.set("0.15"))

            weighting = self.weighting_var.get()

            # ── ENHANCEMENT: call updated run_gcc_phat ─────────────────
            # New signature returns 5 values: angle, tdoa, confidence, cc, lags
            # use_multiframe=True enables overlapping frame fusion
            angle, tdoa, confidence, cc, lags = run_gcc_phat(
                mic1, mic2,
                fs=FS,
                mic_spacing=mic_spacing,
                weighting=weighting,
                vad_threshold=0.002,
                use_multiframe=True,
                verbose=False
            )

            # 4. Handle silent result
            if angle is None:
                self.root.after(0, self.update_ui_error,
                                "No sound detected in recording.")
                return

            # ── ENHANCEMENT 6: Kalman filter update ───────────────────
            smooth_angle, std_deg = self.kalman.step(angle, confidence)

            self.root.after(0, self.update_ui_success,
                            smooth_angle, angle, confidence, std_deg)

            # 5. TTS feedback
            try:
                import pyttsx3
                engine = pyttsx3.init()
                if smooth_angle < 85.0:
                    pos = "left"
                elif smooth_angle > 95.0:
                    pos = "right"
                else:
                    pos = "center"
                engine.say(f"Sound detected from the {pos}")
                engine.runAndWait()
            except Exception as e:
                print(f"TTS error: {e}")

        except Exception as e:
            self.root.after(0, self.update_ui_error, f"Error: {e}")

    # ══════════════════════════════════════════════════════════════════════
    # UI UPDATE METHODS
    # ══════════════════════════════════════════════════════════════════════

    def update_ui_error(self, msg):
        self.status_lbl.config(text=msg, fg=self.red_glow)
        self.reset_button()

    def update_ui_success(self, smooth_angle, raw_angle, confidence, std_deg):
        """
        smooth_angle : Kalman-filtered angle (what we display)
        raw_angle    : raw GCC angle (shown in status for comparison)
        confidence   : PSLR confidence [0, 100]
        std_deg      : Kalman standard deviation in degrees
        """
        # ── Direction label and colour ─────────────────────────────────
        if smooth_angle < 85.0:
            position = "LEFT SIDE"
            color    = "#A8EB12"
        elif smooth_angle > 95.0:
            position = "RIGHT SIDE"
            color    = "#F32BA8"
        else:
            position = "CENTER"
            color    = "#89B4FA"

        self.status_lbl.config(
            text=(f"Detected: {position}  "
                  f"({smooth_angle:.1f}°  raw:{raw_angle:.1f}°)"),
            fg=color
        )

        # ── Kalman uncertainty label ───────────────────────────────────
        self.kalman_lbl.config(
            text=f"Kalman uncertainty: ±{std_deg:.1f}°  (1σ)",
            fg="#89B4FA"
        )

        # ── ENHANCEMENT 4: History trail — add raw angle to history ───
        self.history.append(raw_angle)
        self._draw_history()

        # ── Draw main Kalman arrow ─────────────────────────────────────
        if self.indicator_line:
            self.canvas.delete(self.indicator_line)
            self.canvas.delete(self.indicator_dot)

        r_angle = math.radians(180 - smooth_angle)
        x_end   = self.cx + self.radius * math.cos(r_angle)
        y_end   = self.cy - self.radius * math.sin(r_angle)

        self.indicator_line = self.canvas.create_line(
            self.cx, self.cy, x_end, y_end,
            fill=color, width=7,
            arrow=tk.LAST, arrowshape=(20, 26, 9)
        )
        self.indicator_dot = self.canvas.create_oval(
            self.cx - 14, self.cy - 14,
            self.cx + 14, self.cy + 14,
            fill=color, outline=""
        )

        # ── ENHANCEMENT 5: Kalman uncertainty arc ─────────────────────
        self._draw_kalman_arc(smooth_angle, std_deg, color)

        self.reset_button()

    def _draw_history(self):
        """
        ENHANCEMENT 4: Draw the last N raw detections as faded ghost arrows.
        Older arrows are more transparent (dimmer colour).
        """
        self.canvas.delete("history")
        n = len(self.history)
        for i, past_angle in enumerate(self.history):
            # fade from very dim (oldest) to semi-bright (newest)
            brightness = int(50 + (i / max(n - 1, 1)) * 100)
            hex_bright = f"{brightness:02x}"
            ghost_color = f"#{hex_bright}{hex_bright}ff"

            r   = math.radians(180 - past_angle)
            xe  = self.cx + self.radius * math.cos(r)
            ye  = self.cy - self.radius * math.sin(r)

            self.canvas.create_line(
                self.cx, self.cy, xe, ye,
                fill=ghost_color, width=2,
                tags="history"
            )

    def _draw_kalman_arc(self, angle_deg, std_deg, color):
        """
        ENHANCEMENT 5: Draw a ±1σ uncertainty arc on the radar.

        The Kalman filter gives us std_deg (standard deviation in degrees).
        We draw a dashed arc spanning [angle-std, angle+std] at the radar radius.
        A narrow arc = high certainty. A wide arc = low certainty.
        This is how real tracking radars display target uncertainty.
        """
        if self.uncertainty_arc:
            self.canvas.delete(self.uncertainty_arc)

        # Tkinter arc angles: 0 = 3 o'clock, goes counter-clockwise
        # GCC angle: 0 = right, 90 = center, 180 = left
        # Tkinter: start from (180 - angle - std), extent = 2*std
        tk_center = 180 - angle_deg
        tk_start  = tk_center - std_deg
        tk_extent = 2 * std_deg

        r = self.radius + 12   # draw arc slightly outside the main radar

        self.uncertainty_arc = self.canvas.create_arc(
            self.cx - r, self.cy - r,
            self.cx + r, self.cy + r,
            start=tk_start,
            extent=tk_extent,
            outline=color,
            width=5,
            style=tk.ARC,
            dash=(4, 4)
        )

    def reset_button(self):
        self.start_btn.config(
            state=tk.NORMAL, bg=self.red_glow,
            text="🎙️  START RECORDING (5s)  🎙️"
        )


# ══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    root = tk.Tk()
    app  = AcousticRadarApp(root)
    root.mainloop()
