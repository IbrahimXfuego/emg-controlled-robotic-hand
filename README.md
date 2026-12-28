# EMG-controlled robotic hand

## 100% confirmed commands on the recent four-gesture subset

**40/40** final commands matched the prompt after three consecutive predictions. Rest, Open, Close and Point each scored 10/10. The unconfirmed predictions scored 38/40, and the simulated hand completed 37/40 poses. Nine incorrect command changes occurred during those holds.

| Continuous replay | Older | Recent | Combined |
|---|---:|---:|---:|
| Four-gesture final commands | 37/40 | **40/40** | **77/80 (96.25%)** |
| All five gestures | 41/50 | 45/50 | 86/100 |

[See the counts](hil_simulation/results/four.csv). This retrospective analysis excluded Thumbs-up prompts after reviewing results. The unchanged five-class model could still predict Thumbs-up. The recordings came from one person and were previously evaluated.

**In progress** · ESP32-S3 hardware-in-the-loop replay verified · InMoov hand printed · physical actuation pending

I built this project to find out what happens between recognizing a gesture and actually moving a hand. A physical ESP32-S3 classifies recorded muscle signals. The host translates those predictions into joint targets for an original 15-joint PyBullet hand.

[Watch the 14-second grasp demo](media/grasp-demo.mp4) · [Setup](hil_simulation/README.md) · [Experiment report](hil_simulation/HARDWARE.md) · [Bill of materials](BOM.md) · [Wiring](#wiring-and-parts)

![Simulated cylinder, cube and ball during a successful hold](hil_simulation/results/grasp-recent.png)

## Project history

1. [Original single-channel baseline](baseline/) includes PlatformIO firmware, a serial check, ADC recording, model comparison and the first ESP32 replay. The six-gesture baseline scored 40/60 on held-out blocks.
2. [Published research](https://github.com/IbrahimXfuego/single-channel-emg-esp32) provides the final ensemble, its firmware and weights.
3. [Hardware-in-the-loop validation](hil_simulation/) connects the frozen classifier to a simulated hand. The physical InMoov hand is printed. Motor integration and physical grasp testing are next.

## Research dependency

This application uses my [single-channel EMG research repository](https://github.com/IbrahimXfuego/single-channel-emg-esp32), [published v1.0.0 firmware and weights](https://github.com/IbrahimXfuego/single-channel-emg-esp32/releases/tag/v1.0.0) and [Zenodo preprint](https://doi.org/10.5281/zenodo.25649539). The frozen vote600 model averages Extra Trees, spectral LDA and BioPatRec-assisted logistic classifier scores. No retraining occurs here.

1. Replay 500 Hz ADC samples with the original baseline and filter context.
2. Send a 1,110-sample packet over USB at each scheduled update. The board returns a class and computation timings.
3. Confirm three consecutive predictions and move the five virtual fingers. Prompt labels are reserved for evaluation.
4. Compare board decisions against the Python reference and score the resulting motion.

## Results on previously recorded trials

| Continuous replay | Older | Recent | Combined |
|---|---:|---:|---:|
| Correct final commands | 41/50 | 45/50 | 86/100 |
| Correct poses reached | 40/50 | 42/50 | 82/100 |
| Board decisions matching Python | 5,341 | 5,407 | 10,748 of 10,748 |

Median board computation took **9.68 ms** and the median successful round trip took **27.65 ms**. Seven transfers required retries. The four-gesture analysis excluded Thumbs-up prompts after inspection. The classifier still produced all five classes. These are single-participant replay measurements on reused recordings.

![Controller trade-offs on older and recent sessions](hil_simulation/results/activity.png)

### What failed during grasping?

The simulation reused 20 pairs of logged commands across three shapes. It completed 57 of 60 cycles with a five-second simulated hold. One older pair commanded Open during acquisition and Close during release, causing all three failures. The video shows both outcomes. These tests use fixed durations and objects placed on the palm.

![Failed acquisition with the older reversed commands](hil_simulation/results/grasp-older.png)

## Wiring and parts

**[Full bill of materials](BOM.md)** · [Download parts and quantities (CSV)](https://raw.githubusercontent.com/IbrahimXfuego/emg-controlled-robotic-hand/main/BOM.csv)

For HIL replay you need only one ESP32-S3, one USB-C data cable and one laptop. The remaining components cover the earlier acquisition circuit and the physical hand.

![USB-only HIL and separate single-channel V3 bench schematic](media/connections.svg)

| Stage | Parts and connections |
|---|---|
| HIL replay | Laptop, USB-C data cable and ESP32-S3 running gpio6_vote600. Use the native USB connector. Serial replay needs no GPIO wiring. |
| Earlier acquisition | One V3 muscle sensor, three-lead electrode cable and pads, two 9 V batteries, 27 kΩ and 10 kΩ resistors, 100 nF ceramic capacitor, jumpers and breadboard. GPIO6 was the recent ADC input. |
| Printed hand | Hand parts printed from the [InMoov hand and forearm design by Gaël Langevin](https://inmoov.fr/build-yours/hand-and-forarm-v2/). See the original project for files, licensing and assembly. The simulated hand uses independent geometry. |
| Next physical stage | Assemble joints and tendons, integrate the PCA9685 and servos with an appropriately rated external supply, calibrate travel limits and test unloaded motion before grasp trials. Final servo selection and wiring remain unverified. |

The lower schematic documents the historical signal path for off-body bench reference. The two GND pins share the battery midpoint. The negative supply rail stays separate. The divider scales the signal and provides no isolation. Keep electrodes off the body during USB testing. No human recording is needed for this repository.

## Run locally

Follow the [installation and CSV contract](hil_simulation/README.md). Download the [model ZIP](https://github.com/IbrahimXfuego/single-channel-emg-esp32/releases/download/v1.0.0/esp32-vote600-inference-v1.zip) into the repository root. From hil_simulation with the environment activated, use a local recording in the documented format.

~~~powershell
python -m unittest discover
python app.py --backend hil --csv PATH_TO_LOCAL_CSV --mode continuous --verify --async-display
python app.py --backend hil --csv PATH_TO_LOCAL_CSV --mode rolling --fast --headless --verify --recover
~~~

Only aggregate CSVs and simulation media are distributed. Private physiological signals, individual trial logs and model archives stay outside the release. See the [software study](hil_simulation/REPORT.md) for the independent reference implementation.
