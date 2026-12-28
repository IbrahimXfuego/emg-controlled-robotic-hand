# Recorded EMG → ESP32-S3 → PyBullet

This extension accepts archived V3 samples in place of a sensor. The board returns a class over USB. A separate confirmation controller drives a five-finger PyBullet hand. Ground truth is used only for scoring and display. No electrodes, sensor power, PCA9685, or real motors are needed.

**Validation status:** Physical ESP32-S3 USB replay and simulated actuation tested. See [hardware measurements](HARDWARE.md) for completed runs and observed communication faults. The board runs the classifier. The simulated hand does not send feedback to the recorded signal source.

![Five simulated poses](results/postures.png)

[Research report](REPORT.md) · [Aggregate results](results/metrics.csv) · [Hand animation](results/poses.gif) · [Grasp comparison](results/grasp.png)

## Dependencies and setup

Use the frozen [v1.0.0 study release](https://github.com/IbrahimXfuego/single-channel-emg-esp32/releases/tag/v1.0.0) from Mohammed Ibrahim, [original preprint](https://doi.org/10.5281/zenodo.25649539). No training or writes to the research dependency occur. Place esp32-vote600-inference-v1.zip in the parent repository root or use --model PATH. Only the model ZIP is required from GitHub for software mode. The study's private CSVs are not included. For other data see the CSV contract below.

From the emg-controlled-robotic-hand root on Windows x64 with CPython 3.12 and the Microsoft Visual C++ 2015–2022 x64 runtime:

~~~powershell
Set-Location hil_simulation
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py install_windows.py
& $py -m unittest -v
~~~

The Windows installer verifies pinned conda-forge package hashes and extracts only native PyBullet libraries into the isolated venv. On Linux use a Python 3.12 venv with Tk, install requirements.txt and skip install_windows.py. The measured results used the Windows build. Only one scene runs at a time, rendering uses the CPU, and reference windows are evaluated 32 at a time.

## USB run

Use USB alone with the original gpio6_vote600 sketch and v1.0.0 weights already on the board. Check the port by comparing the list before and after connecting. No part of the application flashes a device. If the sketch is missing, verify the S3 identity and board configuration against the dependency README before any separate PlatformIO upload. A V600 reply identifies the protocol and reports sketch size, not a cryptographic attestation of board weights.

~~~powershell
& $py -m serial.tools.list_ports -v
& $py app.py --backend hil --session recent --mode continuous --verify --async-display
& $py app.py --backend hil --mode rolling --fast --headless --verify --recover
& $py app.py --backend hil --mode centered --fast --headless --verify
~~~

Auto-detection accepts a single Espressif USB VID 303A. For a known port append --port COM11, substituting the current port. A missing or malformed V600 handshake aborts. With --verify, Python prepares comparison labels before the timed loop. Only the USB result controls the virtual hand. Without --verify the hardware path performs no host prediction. The frozen assets are still checked. Close other serial monitors. The port closes in benchmark mode so that ADC streaming is not deliberately resumed.

The optional --recover switch applies only to accelerated headless runs. A failed transaction opens the simulated hand, clears confirmation history and reconnects to the same port with another handshake and sketch-size check. Up to two full-frame retries are allowed. Check failed_transactions in status.json. Live runs abort on failure. If a new handshake fails, reset the board before retrying. The --async-display option sends snapshots to a separate rendering process and can skip display frames when it falls behind. It is incompatible with --video and --headless.

## Explicit software-only runs

These commands use the venv variable from setup. The first starts the dashboard. The following three produce the study runs. Each prints its local output folder.

~~~powershell
& $py app.py --backend software --session recent --mode continuous --seconds 46
& $py app.py --backend software --fast --headless --mode centered
& $py app.py --backend software --fast --headless --mode continuous --confirm 1
& $py app.py --backend software --fast --headless --mode rolling --confirm 3
& $py app.py --backend software --session recent --mode continuous --fast --headless --seconds 46 --video
~~~

Use --session older, recent or both (default). Use --object box or --object ball for contact in the live scene. With a long recording a released object stays loose. The separate retention probe resets the scene per command. Arrow keys orbit the camera, plus and minus zoom. Escape, Space, closing the window or Ctrl+C stops the run and opens the hand. The default speed is 4 rad/s of target change. Set --speed, --confirm and --timeout (seconds, default 0.45) as needed. Use --headless when there is no display. GUI refresh is limited to 5 Hz in paced mode without video to leave time for USB. Inference remains at 10 Hz where possible. The video encodes one frame per update at 10 fps, so use rolling or continuous mode for a time-faithful demonstration.

For the original private study layout only, regenerate the aggregate figures from three complete software runs, replacing directory names below with the printed run IDs. This overwrites the aggregate results. Study validation also reads the existing archived predictions in research_ninapro.

~~~powershell
& $py study.py runs/CENTER_ID runs/INSTANT_ID runs/CONFIRMED_ID
& $py views.py
~~~

## CSV contract and evaluation modes

Use --csv PATH to override discovery with one chronological 500 Hz recording. Each row needs sample or sample_index, timestamp_us, adc or ch1_adc, trial or trial_id, phase and gesture or cue. Use contiguous sample indices, increasing timestamps, 12-bit counts, unique integer trial IDs and prepare, hold, relax phases. The first 500 prepare samples define a centered baseline. Supply at least 1,120 hold samples. Supported labels are close, open, point, rest and thumbs_up. Other cues flow through the stream without contributing to classification scores. Trial IDs may restart between files.

- **Centered** selects a single context-preserving mid-hold packet per trial, compensates from its preparation samples, resets the virtual pose, disables confirmation and grants 800 ms of simulated movement. This offline baseline uses trial segmentation. Do not interpret it as live response.
- **Continuous** evaluates every 50 samples after startup and scores all supported hold updates. Prepare and relax still affect inference and actuation.
- **Rolling** uses the identical causal stream but evaluates the last available decision in each hold. Both modes report both endpoints and continuous metrics, so switching modes alone never changes commands. Confirmation history persists between trials and resets between files.
- **Real time** schedules packets against the original 500 Hz sample clock, retaining recorded timestamps for audit. It never skips samples to catch up. **Fast** removes wall-clock pacing while advancing physics by the same sample intervals. The host batches ADC data because the firmware accepts frames, not individual sensor samples.

## Implementation and output

- replay.py validates data and creates W inputs. device.py handles B, W and acknowledgements. reference.py evaluates the frozen binary forest and floating-point constants directly with NumPy.
- control.py defines the Actuator interface and controller. hand.py implements the virtual backend. A future physical backend must separately define calibration, limits and a safe state. No physical servo path is included.
- dashboard.py renders the waveform, current cue and phase, predictions, command, accuracy, timings and link status. evaluate.py writes endpoint and continuous metrics. study.py compares runs without exporting signals.
- Each ignored runs/ID contains status.json and, when available, updates.csv, trials.csv, summary.csv, confusion.csv, confusion.png and retention.csv. Video stays local. Check complete before using results. Deadline misses are counted only for paced streaming. Failed transactions count aborted W exchanges; the existing protocol has no sequence number or checksum for detecting silent corruption.
- Only aggregate CSVs and signal-free renders belong under results/. Never publish the runs directory, recordings, model ZIP or dashboard recordings with private waveforms.

The reported USB timing fields are microseconds for device stages and milliseconds for host round trip and estimated transport. The latter subtracts device computation and includes buffering and host overhead. All performance claims and caveats are detailed in [REPORT.md](REPORT.md).

## Activity-triggered controller

With the environment above and V600 connected, use these commands for paced replay and accelerated evaluation respectively.

```powershell
& $py app.py --backend hil --session recent --mode triggered --verify --async-display
& $py app.py --backend hil --mode triggered --fast --headless --verify --recover --wait-ticks 19
```

Repeat with `--wait-ticks 22` for the longer delay. Reproduce the chart with
`& $py compare_activity.py CENTERED_RUN ROLLING_RUN TRIGGER19_RUN TRIGGER22_RUN`
using four verified full HIL run directories. See [hardware methods and results](HARDWARE.md#activity-triggered-replay).

The gate column identifies infer, held, settling and idle ticks. Only infer ticks carry fresh predictions. In triggered mode raw denotes the effective policy output, including latched decisions and default Rest. The confirmation count is fixed at one. The host timeout applies to outstanding transactions, with no device heartbeat during idle or latched periods. This controller is for simulated actuation only.

## Hybrid controller and grasp reproduction

```powershell
& $py app.py --backend hil --mode hybrid --fast --headless --verify --recover
& $py compare_activity.py CENTERED_RUN ROLLING_RUN TRIGGER19_RUN TRIGGER22_RUN HYBRID_RUN
& $py grasp.py ROLLING_RUN
& $py grasp_demo.py ROLLING_RUN
```

Replace RUN arguments with local completed run folders. The first command requires the physical board. The remaining commands use existing logs. The demo expects the study's successful recent pair and reversed older pair. It writes runs/grasp-demo.mp4. See [methods and limits](HARDWARE.md#hybrid-and-four-gesture-follow-up). Keep individual trial logs private.
