# Physical ESP32-S3 replay with PyBullet actuation

Follow-up to the [software study](REPORT.md) and [original preprint](https://doi.org/10.5281/zenodo.25649539). This bench run used a physical ESP32-S3 on COM11 (USB 303A:1001) with the existing V600 firmware. Both the archived and independently built firmware binaries matched the reported 1,252,992-byte sketch size. The protocol does not expose a flash hash. No flashing, training, new human recordings or physical actuation occurred.

## Results

The board supplied every decision to the controller. The host reference independently scored the same packets. Both periods use previously evaluated recordings, including data used for model selection. Hardware agreement tests implementation consistency. It does not measure generalization.

| Test | Older | Recent | Total |
|---|---:|---:|---:|
| Centered gesture classification | 40/50 | 47/50 | 87/100 |
| Last rolling decision in hold | 42/50 | 43/50 | 85/100 |
| Three-confirmation command | 41/50 | 45/50 | 86/100 |
| Simulated joints reached correct pose | 40/50 | 42/50 | 82/100 |
| USB vs reference, rolling | 5,341/5,341 | 5,407/5,407 | 10,748/10,748 |

The 120 centered packets matched too. Counts for agreement include out-of-vocabulary prompts and, in rolling replay, preparation and relaxation. Classification endpoints include only the 100 five-class holds. Confirmed Close recall was 19/20. Thumbs-up recall was 9/20. Median cue-to-first-matching command among successful holds was 1,568.75 ms older and 1,508.85 ms recent, on the replay clock plus successful serial round trip. Median motion onset was 12.5 ms of simulated time after a detected command change. The hardware run logged 51 wrong raw transitions and 37 wrong confirmed transitions during scored holds. Recovery resets affect these counts. The separate software comparison without faults recorded 50 and 36.

![Hardware classification and command matrices](results/hardware_confusion.png)

## Timing and failures

| Successful rolling transactions | Median | 95th percentile | Maximum |
|---|---:|---:|---:|
| Embedded computation | 9.675 ms | 14.388 ms | 16.523 ms |
| USB and host overhead estimate | 17.573 ms | 19.221 ms | 22.170 ms |
| Host round trip | 27.648 ms | 32.480 ms | 36.818 ms |

The full run used accelerated scheduling. Seven of 10,755 transaction attempts failed (five missing chunk acknowledgements and two missing results). Each was recovered by opening the virtual hand, resetting confirmation, reconnecting and retransmitting the entire frame. Four faults occurred in older recordings and three in recent data. All scheduled frames eventually returned a valid result. Reconnect pauses and failed attempts are excluded from successful timing percentiles. The protocol cannot identify silent corruption. This run does not demonstrate uninterrupted real-time operation.

Earlier attempts aborted after missing acknowledgements, a missing handshake and a recovery bookkeeping error. These partial attempts are excluded. The completed rolling run saved all updates and trials before a plotting import error. Summary plots were regenerated from those logs after the import fix.

![Physical replay timing](results/hardware_timing.png)

Four paced runs used the same first 46 seconds of recent data (428 updates each after initial context). GUI plus recording and synchronous GUI alone each missed 49 deadlines. Headless missed zero. The separate GUI process missed one and skipped one display refresh. All four matched the host on 428/428 decisions and completed without a failed transaction. These are single short tests under varying host load. Deadlines include host work through display submission, not actual screen presentation. The asynchronous configuration can discard a display refresh without dropping an inference packet.

The object tests in the software report are deterministic simulated probes. The same commands in the physical replay triggered the same virtual retention tests. The input is prerecorded, so a simulated grasp cannot influence the next EMG samples. No mechanical latency or real grasp strength was measured.

## Replication

Use [the setup instructions](README.md) and the full centered and rolling hardware commands. For paced tests run python app.py --backend hil --session recent --mode continuous --seconds 46 --verify with --video, no additional option, --headless, then --async-display. Pass the six completed run directories to hardware_results.py in this order: centered, rolling, video, synchronous display, headless, asynchronous display. This regenerates the [aggregate timing CSV](results/hardware.csv), [rolling metrics](results/hardware_rolling.csv), [confusion matrices](results/hardware_confusion.csv) and plots. Raw waveform video and per-window logs stay local.

## Activity-triggered replay

![Comparison across both periods](results/activity.png)

[Aggregate results and per-class counts](results/activity.csv). The comparison uses the same 100 five-class holds across the previous physical centered and rolling runs and two additional accelerated USB runs. Trigger settings are exploratory. The recordings have been reused throughout development.

The host computes the schedule before replay using a causal scan. It estimates the ADC median and median absolute deviation from the first second, then checks nonoverlapping 100 ms means on the rolling grid. Two consecutive blocks above baseline by at least max(5 counts, 6 median absolute deviations) start an episode. The delay starts at the end of the first qualifying block. Five consecutive blocks below 40% of that threshold end the episode. Short bursts may disappear before inference. A decision is deferred while below the release threshold. These thresholds assume a quiet first second and a rectified envelope.

After the delay, the host sends one unchanged 1,110-sample packet with rolling preprocessing to the board. The command stays latched until release. Idle and settling command Rest. No trial timing or labels enter this controller. This can miss changes without relaxation and cannot correct an early mistake within a contraction. Each run sent 96 packets including unscored phases. All 192 results matched the frozen reference with zero retries on COM11. The two runs are separate tests of the same recordings. The reduction in USB traffic does not establish energy savings.

| Method | Correct commands | Simulated poses | Wrong changes |
|---|---:|---:|---:|
| Centered | 87 | 87 | 11 |
| Continuous with confirmation | 86 | 82 | 37 |
| Trigger 1.9 s | 77 | 77 | 18 |
| Trigger 2.2 s | 80 | 65 | 18 |
| Hybrid | 78 | 78 | 21 |

Commands and poses are scored at the last hold update out of 100 trials. Wrong changes count transitions into an incorrect command during scored holds, so staying in Rest throughout an active hold can fail without adding an event. Centered uses known timing and a separate 800 ms motion probe from Open. Its movement and event counts are not directly comparable with ongoing control. First-match latency includes already matching commands and excludes never-matched holds. The accelerated replay clock includes successful USB round trips. This comparison does not test live physiological onset or real-time scheduling of the new gate.

Continuous confirmation produced the most correct autonomous poses. The longer trigger improved recent Close to 10/10 but recent Thumbs-up remained 3/10. Delayed decisions left less movement time, especially in the older period. Retain continuous control as the default.

## Hybrid and four-gesture follow-up

The same host-side detector waits 1.4 s after the first qualifying block, then requests a prediction every 100 ms while active. Three matching non-Rest outputs lock the command until relaxation or a safety reset. Later predictions are monitored. This choice can preserve an early error. The physical COM11 accelerated run matched Python on all 3,448 transactions, recovering one missed acknowledgement. Median time to first matching command was 2.010 s older and 1.767 s recent among successful holds. Final commands matched 37/50 and 41/50 targets. The continuous controller remains the default for its higher endpoint and execution counts.

[Four-gesture breakdown](results/four.csv). We excluded only prompted Thumbs-up trials after replay. All five possible outputs remained eligible, with Thumbs-up scored as an error. The subset was chosen after reviewing errors. These are descriptive results from existing recordings, with no retraining or independent validation.

| Controller | Older correct / 40 | Recent correct / 40 | Poses / 80 | Wrong changes |
|---|---:|---:|---:|---:|
| Centered probe | 37 | 40 | 77 | 2 |
| Continuous | 37 | 40 | 73 | 16 |
| Trigger 1.9 s | 33 | 37 | 70 | 6 |
| Trigger 2.2 s | 33 | 40 | 60 | 5 |
| Hybrid | 33 | 38 | 71 | 7 |

Continuous raw endpoints scored 74/80. Confirmed endpoints scored 77/80, with 19/20 each for Close, Open and Point and 20/20 Rest. The recent 40/40 included nine wrong changes during holds and only 37/40 completed poses. Centered probes use advance timing and a separate motion interval.

## Functional grasp and release

[Per-shape counts](results/grasp.csv). The continuous hardware log provided 20 pairs of final commands. We paired the nth Close and nth Open prompts within each recording file, regardless of success. Prompts select the tasks. Actual commands alone drive the grasp and release. This constructs synthetic cycles with fixed dwell times, without replaying intervening commands or measuring five-second muscle persistence.

For each shape the palm starts open with a 45 g object on it. The cylinder has radius 30 mm and height 62 mm, the cube side is 60 mm, and the ball radius is 34 mm. Lateral offsets cycle from -6 to +6 mm in 3 mm steps. After settling for 250 ms, the hand gets 750 ms to acquire, then maintains the same command for 5 s under a constant upward 0.60 N pull. The release command lasts 1 s with the pull continuing for the first 500 ms. PyBullet steps at 240 Hz. Checks occur every 50 ms.

Acquisition and final retention require force-bearing contact with at least two fingers and center distance within 35 mm of the nominal starting position. Crossing 35 mm during the hold counts as loss after acquisition. Successful release requires prior retention, no finger contacts and distance over 60 mm after 500 ms. Full success additionally requires correct Close and Open commands.

Each shape scored 9/10 older and 10/10 recent. All 57 acquisitions survived and released. The same reversed Open and Close outputs caused all three acquisition failures. The 60 cycles reuse 20 pairs and repeat deterministic geometry. They cannot establish a real-world grasp probability, grip strength, pickup capability or resistance to transient misclassification.

![Successful recent pair](results/grasp-recent.png)
![Failed older pair](results/grasp-older.png)
