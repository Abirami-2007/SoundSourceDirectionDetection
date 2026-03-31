# Acoustic Direction Radar (Enhanced)

A real-time, professional-grade signal processing application that records stereo audio and mathematically determines the Time Difference of Arrival (TDOA) to pinpoint exactly which direction the sound came from.

This tool transforms a standard laptop hardware stereo microphone array into an intelligent directional acoustic radar using advanced Digital Signal Processing (DSP) and tracking filters.

## Enhanced Features vs Original Version

- **Sub-Sample Angle Resolution**: Employs parabolic interpolation to estimate sub-sample TDOA. This vastly increases angular precision (~10x better) without demanding a higher acoustic sampling rate.
- **Kalman Filter Tracking**: Angles are smoothed using a 1-D tracking Kalman Filter. This naturally dampens erratic jumps and maintains an arc of true statistical uncertainty (±1σ standard deviation) visible right on the radar.
- **Multi-Frame Fusion**: Analyzes fast, 50ms overlapping frames and fuses them using a weighted median approach. Radically improves robustness in reverberant (echoey) rooms compared to simple monolithic chunk processing.
- **Voice Activity Detection (VAD)**: A built-in RMS gate skips pure silence instead of trying to process floor-noise into random direction spikes.
- **Selectable GCC Weightings**:
  - `PHAT` (Default): Robust general tracking.
  - `SCOT`: Better suited for rooms with reflections and mild echo.
  - `ROTH`: Useful when one recording channel is noisier than the other.
- **Configurable Hardware Details**: Enter your physical microphone spacing directly into the GUI or CLI. Works symmetrically across wide professional arrays and tight laptop microphones.
- **Live Acoustic Radar GUI**: A beautiful Tkinter interface featuring visual history trails (fading ghost arrows).
- **Voice Feedback (TTS)**: The application speaks the detection aloud (e.g., "Left," "Right," "Center").

## Project Structure
- `src/gui_app.py`: The robust Graphical User Interface. Run this file for the visual radar!
- `src/record_and_detect.py`: A lightweight Command Line Interface alternative providing detailed mathematical summaries inside your terminal.
- `src/gcc_phat.py`: The core mathematical engine containing the DSP filters, sub-sample logic, Kalman filtering, and multi-frame processing functions.
- `data/`: Contains the cached audio recording generated during active scanning.

## Prerequisites
Ensure you have the required Python libraries installed:
```bash
pip install numpy scipy sounddevice pyttsx3 matplotlib
```

## How to Run

1. Navigate to the `src` folder:
```bash
cd src
```
2. Run the main Acoustic Radar App:
```bash
python gui_app.py
```
3. Look at the inputs at the top of the interface:
   - Select your **Stereo Microphone** from the dropdown menu (Note: Ensure the device specifies having at least 2 channels).
   - Input your physical **Mic Spacing (m)**. For a standard laptop, 0.15 is roughly accurate.
   - Select a **GCC weighting**.
4. Click **Start Recording**, make a sound (like a clap or speaking), and the radar will calculate the exact trajectory of your sound, plotting it with a trail of historical uncertainty.

*Note: This application fundamentally requires a dual-channel (stereo) microphone to function. Mono inputs will not work.*
