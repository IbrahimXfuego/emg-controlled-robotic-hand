# From archived sEMG to simulated finger motion

**Software replay and physics evaluation for an ESP32-S3 hardware-in-the-loop system**

This extension evaluates control downstream of the single-channel study by Mohammed Ibrahim, [Zenodo 10.5281/zenodo.25649539](https://doi.org/10.5281/zenodo.25649539). It leaves that manuscript and its fitted model unchanged. The central question is whether waiting for three identical decisions prevents unintended motion without sacrificing timely execution.

## Scope of evidence

This report covers the initial software phase, when only Bluetooth ports were available. The [subsequent physical ESP32-S3 study](HARDWARE.md) reports USB replay, timing, retries and agreement with this reference. Neither phase used physical servos or collected new physiological recordings.

The new evaluation uses the published model through a separate NumPy reference and dynamic simulation in PyBullet. A historical file contains earlier real board decisions on the recent centered inputs. All 50 new software classifications agree with those archived hardware predictions. The original study's 13.42 ms median computation time pertains only to that earlier replay experiment.

## Input and implementation

One participant, two recording periods. Older blocks 4 and 6 contain 135,064 and 135,118 samples. The recent evaluation record contains 271,923. The three timestamp spans each imply 500 Hz to three decimals. There were 120 complete trials. Five supported commands each supplied ten trials per period. The remaining Victory and wrist extension prompts stayed in chronological replay but were excluded from five-class scoring. The recent trials were previously used for model selection. They provide no independent validation of generalization.

We checked the [v1.0.0 weights](https://github.com/IbrahimXfuego/single-channel-emg-esp32/releases/tag/v1.0.0) against published SHA-256 values. Both local firmware copies matched. No training occurred.

| Asset | SHA-256 |
|---|---|
| Release ZIP | 974663f01a9d9c86da94bc2f51823aa7bfd85fe145673865b729f473a65fc9bf |
| vote600.bin | e56b255f779e0dc10c5cf86d6586ca9e8cd06ff2757b99ac37c0516b689573b9 |
| vote600.hpp, CRLF | 2386439568f16560c26a7db1b4724784d71d6eba31c89afbece0b901829c3401 |
| vote600.cpp | fff4a4ba2dc62581a6af74831dc051fbcca500f3cded9c6119924ca232cbb753 |

The firmware accepts B at 460800 baud and returns V600, free heap and sketch size. Each W is followed by 2,225 little-endian bytes comprising a float32 baseline, uint8 shift and 1,110 uint16 counts. Seventeen 128-byte chunks and one 49-byte chunk each require a plus acknowledgement. RESULT contains a zero-based class ID followed by filtering, features, forest, neural head, spectral and total microseconds. The ID order is Close, Open, Point, Rest, Thumbs-up. There is no confidence field. No confidence rule was added.

For centered trials, the offset is the median of the first 500 preparation samples. The raw frame begins 555 samples before the middle of the hold. Filter shift aligns the decimated center with the original hold length. For streaming, the initial 500 samples establish the baseline and subsequent 1,110-sample frames have shift 5 and stride 50. The 101-tap FIR yields 200 downsampled values at 100 Hz. Fifteen 600 ms windows contribute seven features each to 120 Extra Trees and the calibrated BioPatRec neural head. The spectral classifier uses samples 55 through 1054, clipped after baseline subtraction, with ten log power bands. DC is omitted. The three probability vectors have equal weight. Floating-point arithmetic may differ between NumPy and the board. Every centered and rolling endpoint matched the corresponding archived Python decision.

## Results

| Policy | Period | Correct last decisions | Correct hand poses | Correct hold updates | Wrong motion events | Median first match |
|---|---|---:|---:|---:|---:|---:|
| Immediate | Older | 42/50 | 40/50 | 54.09% | 20 | 1,398 ms |
| Confirmed | Older | 41/50 | 40/50 | 49.90% | 15 | 1,538 ms |
| Immediate | Recent | 43/50 | 41/50 | 59.09% | 30 | 1,284 ms |
| Confirmed | Recent | 45/50 | 42/50 | 54.46% | 21 | 1,479 ms |

![Confirmation trade-off](results/control.png)

The two policies saw identical raw outputs on all 5,341 older and 5,407 recent updates. A wrong movement is a command transition during a supported hold to a different gesture from its cue, followed by at least 0.02 rad of joint displacement within that update. It does not count a sustained wrong posture repeatedly. It excludes preparation, relaxation and unsupported holds. Residual motion can contribute to the displacement. Waiting for confirmation reduced these events by 14/50 (28%). It did not improve accuracy consistently. The endpoint score increased by one trial overall while the fraction of correct hold updates decreased in both periods.

First match is measured from hold cue to the first matching decision during the hold, including a posture already held. Older immediate and confirmed decisions matched at least once on 44 and 42 trials respectively. Recent counts were 47 and 46. Among the 42 older and 46 recent trials with both matches, the median paired delay was 200 ms in each period. These sample-clock latencies exclude USB and hardware computation in the software experiment. An isolated centered replay gave 40/50 older and 47/50 recent correct decisions. It depends on trial segmentation and cannot estimate continuous behavior.

![Rolling replay endpoints before and after confirmation](results/confirmed_confusion.png)

Close recall remained 9/10 in the older period and increased from 9/10 to 10/10 in the recent period. Recent confirmed Thumbs-up recall was only 5/10. One such cue still caused a false Close. A physical hand would need further safeguards.

## Simulated execution and retention

The original palm-up model uses five independently specified flexion targets. Each drives three revolute joints. Thumb limits are 46, 60 and 70 degrees. The other fingers use 80, 100 and 68 degrees. Limits apply to commanded motion. Joint position motors have finite force and targets change by at most 4 rad/s. Gravity is 9.81 m/s² and the solver runs at 240 Hz. No participant-specific anatomy, tendon routing, physical force calibration or closed-loop user feedback was modeled.

Median command-to-motion time was 12.5 ms of simulated time over detected changes. Motion starts at the first step with any joint displaced by 0.02 rad. A successful pose requires the final command to match the cue and all joints to be within 10% of their respective travel from that command's target after its 100 ms simulation interval. The interval can extend just beyond the hold. The isolated centered test gives 800 ms. Rolling execution increased from 81/100 to 82/100 with confirmation.

![Simulated retention probes](results/grasp.png)

For each distinct returned endpoint command a fresh scene placed a free 45 g object on the palm, settled it for 250 ms, applied the command for 750 ms, then pulled upward with 0.60 N for 200 ms. Success requires positive contact force from at least two fingers and displacement at most 35 mm from the placement center. Close retained the box (five fingers, 10.66 mm) and ball (four fingers, 11.98 mm). Open retained neither. Point also held the box, so retention alone does not imply a correct gesture. Geometry and initial placement were tuned during simulator development.

Mapping these deterministic probes to confirmed Close-cue endpoints gives 9/10 older and 10/10 recent retentions for each object. This is a lookup over repeated poses, not independent randomized grasp trials. The probe measures retention of a placed object, not approach, pickup or transport. No simulated object was rigidly attached.

## Timing and reproducibility

Full runs were accelerated with fixed simulated steps. A separate 12-second paced software dashboard test missed 0/88 scheduled 100 ms deadlines after preloading fonts and reducing display refresh to 5 Hz. An earlier 8-second test before display optimization missed 10/48. The short check excludes model preparation and provides no USB throughput guarantee. In hardware mode a deadline includes round trip and host work relative to scheduled frame delivery. Faults stop the run and open the virtual hand. There is no silent software fallback.

See [setup](README.md), [metrics](results/metrics.csv), [centered confusion](results/centered_confusion.csv), [streaming confusion](results/confirmed_confusion.csv) and [retention measurements](results/retention.csv). For a board replication, run both modes with --verify, inspect status.json for successful completion and the sketch size, check agreement against every reference label, and inspect per-packet device and transport times. Recheck with real-time pacing before drawing timing conclusions.
