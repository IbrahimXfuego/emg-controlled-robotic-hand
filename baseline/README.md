# First single-channel prototype

This directory preserves the original single-channel study code from revision be6a135. Its GPIO4 recorder and early replay classifier are historical. The recent input circuit used GPIO6. Use the [published v1.0.0 model](https://github.com/IbrahimXfuego/single-channel-emg-esp32/releases/tag/v1.0.0) for [current hand replay](../hil_simulation/README.md). The two firmware protocols and model exports are different.

## What changed

| Experiment | Observation |
|---|---|
| Six gestures on held-out blocks 4 and 6 | 40/60 correct (66.7%). Close was misidentified as Victory in 7/10 trials. |
| Same 25 retained validation trials | Removing Victory from training changed the score from 18/25 to 21/25 (84%). |
| Early five-class replay | 30/30 device labels agreed with Python across 25 development windows and five synthetic cases. |

The validation comparison and replay agreement answer different questions. Neither estimates accuracy on a new user.

## Software checks

From this folder in a dedicated Python 3.12 environment, run the following without a board or electrodes.

~~~powershell
python -m pip install -r requirements.txt
python tools/record_synthetic.py
python tools/record_adc_bench.py --synthetic --headless --seconds 2
~~~

The fixtures test the recording path. They do not supply muscle signals or train a useful model.

## Code map

- [PlatformIO](platformio.ini) selects serial smoke, original ADC or early replay firmware. The ADC firmware samples GPIO4 at 500 Hz. See the [circuit overview](../media/connections.svg) for the separate recent configuration.
- [Serial smoke check](tools/check_serial_smoke.py) and [ADC recorder](tools/record_adc_bench.py) exercise the original serial protocol. Keep USB tests off-body.
- [Model comparison](tools/train_one_channel.py) expects six private files under `data/collections/one-channel-01-v_sign/` and validates their metadata. [Replay export](tools/replay_model.py) produces files under `build/model-replay/` for the historical replay firmware. Both require local study inputs.
- The [pinned Python environment](requirements-win-py312.lock.txt) and [firmware requirements](requirements-firmware.txt) document the original toolchain. Raw recordings, generated parameters and participant-level outputs are excluded.
