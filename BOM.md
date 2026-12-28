# Bill of materials

[Download CSV](https://raw.githubusercontent.com/IbrahimXfuego/emg-controlled-robotic-hand/main/BOM.csv) · [Connection diagram](media/connections.svg) · [Project overview](README.md)

**To run the simulation with the ESP32, use only the first three items.** The V3 circuit was used to capture the original recordings. The physical hand has been printed and motor integration is pending. Quantities refer to one setup. Items marked TBD still need design decisions.

## HIL replay · tested

| Qty | Component | Role |
|---:|---|---|
| 1 | ESP32-S3 N16R8 | Frozen gesture classifier |
| 1 | USB-C data cable | Board power and serial replay |
| 1 | Laptop | CSV replay, dashboard and PyBullet simulation |

## Single-channel recording · earlier study

| Qty | Component | Role |
|---:|---|---|
| 1 | Muscle Sensor V3 | Analog EMG envelope |
| 1 | Three-lead electrode cable | Sensor input |
| 3 | Electrode pads | Per recording setup |
| 2 | 9 V batteries | Split supply for the V3 |
| 1 | 27 kΩ resistor | Upper divider leg |
| 1 | 10 kΩ resistor | Lower divider leg |
| 1 | 100 nF ceramic capacitor | ADC input filter |
| 1 set | Breadboard and jumpers | Prototype connections |

## Physical hand · printed and on hand

| Qty | Component | Role |
|---:|---|---|
| 1 set | 3D-printed InMoov hand parts | Printed, assembly pending |
| 1 | PCA9685 PWM board | Available, integration pending |
| 2 | Servos | Available for initial bench tests |

## Physical integration · planned

| Qty | Component | Role |
|---:|---|---|
| TBD | Additional servos | Final count and torque depend on the mechanism |
| 1 set | Tendon line and joint hardware | Finger transmission and pivots |
| 1 | External servo supply | Rating pending motor selection |

## Assembly notes

The printed parts follow [Gaël Langevin’s InMoov design](https://inmoov.fr/build-yours/hand-and-forarm-v2/). Confirm the printed revision before sourcing fasteners and tendon hardware. The two available servos are for bench testing. The five simulated fingers do not establish the final motor count.

The replay software uses the [frozen model and firmware](https://github.com/IbrahimXfuego/single-channel-emg-esp32/releases/tag/v1.0.0). PyBullet supplies the virtual actuators, table, cylinder, cube and ball.
