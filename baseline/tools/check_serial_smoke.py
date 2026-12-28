"""Read and check three heartbeats from the bare ESP32-S3 smoke sketch."""

import argparse
import re
import time

import serial


HEARTBEAT = re.compile(rb"SERIAL_SMOKE,([0-9]+),([0-9]+)\r?\n")


def check_port(port_name):
    with serial.Serial(port_name, baudrate=115200, timeout=0.25) as port:
        deadline = time.monotonic() + 10
        previous = None
        count = 0
        while time.monotonic() < deadline:
            match = HEARTBEAT.fullmatch(port.readline(128))
            if match is None:
                continue
            sample = tuple(map(int, match.groups()))
            if previous is not None:
                counter_step = sample[0] - previous[0]
                uptime_step = sample[1] - previous[1]
                if counter_step != 1 or not 950 <= uptime_step <= 1050:
                    raise ValueError("Heartbeat counter or interval is unexpected")
            print(f"SERIAL_SMOKE,{sample[0]},{sample[1]}")
            previous = sample
            count += 1
            if count == 3:
                return
    raise ValueError("Timed out waiting for three heartbeats")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", help="USB serial device, for example COM11")
    args = parser.parse_args()
    try:
        check_port(args.port)
    except (serial.SerialException, ValueError) as error:
        parser.exit(1, f"USB serial check failed: {error}\n")
    print(f"USB serial check passed on {args.port}")


if __name__ == "__main__":
    main()
