"""Plot, record and check the single-channel ESP32-S3 bench stream."""

import argparse
import csv
import math
import random
import re
import time
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import serial


FRAME = re.compile(rb"ADC1,([0-9]{1,20}),([0-9]{1,20}),([0-9]{1,4})\r?")
HEADER = ("source_kind", "session_id", "bench_label", "sample_index", "timestamp_us", "ch1_adc")
PROMPT_HEADER = (
    *HEADER[:2], "protocol", *HEADER[3:], "collection_id", "block_id", "split",
    "trial_id", "cue", "phase", "gesture",
)
PHASES = (("prepare", 2), ("hold", 3), ("relax", 4))
BLOCK_SPLITS = ("train", "validation", "train", "test", "train", "test")
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


class Capture:
    def __init__(self, writer, session):
        self.writer = writer
        self.session = session
        self.pending = b""
        self.plot = deque(maxlen=1000)
        self.previous = None
        self.rows = 0
        self.missing = 0
        self.invalid = 0

    def feed(self, chunk):
        *lines, self.pending = (self.pending + chunk).split(b"\n")
        if len(self.pending) > 96:
            self.pending = b""
            self.invalid += 1
        for line in lines:
            match = FRAME.fullmatch(line)
            if match is None:
                if self.rows or line.startswith(b"ADC1,"):
                    self.invalid += 1
                continue
            index, timestamp, adc = map(int, match.groups())
            if adc > 4095:
                self.invalid += 1
                continue
            if self.previous is not None:
                last_index, last_timestamp = self.previous
                if index <= last_index or timestamp <= last_timestamp:
                    raise ValueError("Device counter or time went backwards. Start a new capture after reset.")
                self.missing += index - last_index - 1
            self.writer.writerow((*self.session, index, timestamp, adc))
            self.previous = index, timestamp
            self.plot.append((timestamp, adc))
            self.rows += 1


class LivePlot:
    def __init__(self, plt, label):
        self.plt = plt
        self.figure, self.axes = plt.subplots(figsize=(9, 4))
        self.line, = self.axes.plot([], [], color="#087a82")
        self.axes.set(
            xlabel="Time relative to latest sample (s)", ylabel="ADC counts",
            xlim=(-2, 0), ylim=(-40, 4135),
        )
        self.axes.grid(alpha=0.25)
        self.axes.set_title(label)
        self.figure.tight_layout()
        plt.show(block=False)

    def update(self, capture, prompt=None):
        if not self.plt.fignum_exists(self.figure.number):
            return False
        if capture.plot:
            latest = capture.plot[-1][0]
            self.line.set_data([(stamp - latest) / 1e6 for stamp, _ in capture.plot],
                               [adc for _, adc in capture.plot])
            status = (
                f"ADC {capture.plot[-1][1]}  |  {capture.rows} saved  |  "
                f"{capture.missing} missing  |  {capture.invalid} invalid"
            )
            self.axes.set_title(f"{prompt}\n{status}" if prompt else status)
            self.figure.canvas.draw_idle()
        self.plt.pause(0.04)
        return True


def inspect_csv(path, session, expected_rows, expected_missing, header=HEADER):
    count = missing = 0
    first = previous = None
    low, high = 4095, 0
    shortest = longest = None
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        if next(reader, None) != list(header):
            raise ValueError("Unexpected CSV header")
        for row in reader:
            if len(row) != len(header) or tuple(row[:3]) != session:
                raise ValueError("Unexpected CSV row or session label")
            index, timestamp, adc = map(int, row[3:6])
            if not 0 <= adc <= 4095 or min(index, timestamp) < 0:
                raise ValueError("CSV contains an invalid ADC value, index or timestamp")
            if previous is None:
                first = timestamp
            else:
                if index <= previous[0] or timestamp <= previous[1]:
                    raise ValueError("CSV contains samples out of order")
                missing += index - previous[0] - 1
                interval = timestamp - previous[1]
                shortest = interval if shortest is None else min(shortest, interval)
                longest = interval if longest is None else max(longest, interval)
            previous = index, timestamp
            count += 1
            low, high = min(low, adc), max(high, adc)
    if count < 2 or count != expected_rows or missing != expected_missing:
        raise ValueError("CSV sample count or gap count did not verify")
    rate = (count - 1) * 1e6 / (previous[1] - first)
    return (
        f"{count} rows, {rate:.1f} samples/s, intervals {shortest}-{longest} us, "
        f"ADC {low}-{high}, {missing} missing"
    )


def synthetic_chunk(start):
    return b"".join(
        f"ADC1,{index},{index * 2000},{1000 + index % 600}\n".encode("ascii")
        for index in range(start, start + 20)
    )


def collection_cues(fifth, collection, block):
    gestures = ["rest", "open", "close", "point", "thumbs_up"]
    if fifth != "none":
        gestures.append(fifth)
    if block is None:
        return gestures + gestures[3:] + gestures[:3]
    cues = gestures * 5
    random.Random(f"{collection}/{block}").shuffle(cues)
    return cues


class PromptWriter:
    def __init__(self, writer, cues, block_details, speed):
        self.writer = writer
        self.trials = len(cues)
        self.steps = []
        end = 0.0
        for trial, cue in enumerate(cues, 1):
            for phase, seconds in PHASES:
                end += seconds / speed
                gesture = cue if phase == "hold" else ""
                self.steps.append((end, (*block_details, str(trial), cue, phase, gesture)))
        self.labels = self.steps[0][1]

    def prompt(self, elapsed):
        for end, labels in self.steps:
            if elapsed < end:
                self.labels = labels
                trial, cue, phase, _ = labels[-4:]
                title = "VICTORY (V-SIGN)" if cue == "v_sign" else cue.replace("_", " ").upper()
                action = {
                    "prepare": f"Get ready for {title}",
                    "hold": "REST now, let your hand relax" if cue == "rest" else f"{title} now, use comfortable effort",
                    "relax": "Relax",
                }[phase]
                return f"Trial {trial}/{self.trials}  |  {action}  |  {math.ceil(end - elapsed)} s"
        return None

    def writerow(self, row):
        self.writer.writerow((*row, *self.labels))

    def verify(self, path):
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            next(reader)
            observed = Counter(tuple(row[6:]) for row in reader)
        expected = {labels for _, labels in self.steps}
        if set(observed) != expected:
            raise ValueError("Some prompted phases were missing or incorrectly labelled")
        holds = Counter(labels[-1] for labels in observed if labels[-2] == "hold")
        print("Verified hold trials by gesture:", dict(sorted(holds.items())))


def confirm_recording(trials):
    from tkinter import Tk, messagebox

    root = Tk()
    root.withdraw()
    try:
        return messagebox.askokcancel(
            "Supervised EMG recording",
            "Start only when your professor is beside you and has checked the exact powered setup "
            "for body connection. Keep servo power, the laptop charger and other wired peripherals "
            "disconnected.\n\n"
            f"{trials} short trials follow. Stop by closing the plot window if you feel discomfort "
            "or want to stop. Click OK when you are ready.",
            parent=root,
        )
    finally:
        root.destroy()


def record(args):
    prompted = args.signal_check or args.pilot or args.block is not None
    five_classes = args.fifth == "none"
    suffix = "five_class" if five_classes else args.fifth
    collection = f"{args.collection}-{suffix}" if args.block is not None else ""
    cues = (
        ("rest", "close", "rest", "close") if args.signal_check
        else collection_cues(args.fifth, collection, args.block) if prompted else ()
    )
    block_info = (collection, str(args.block), BLOCK_SPLITS[args.block - 1]) if args.block else ("", "", "pilot")
    if prompted and not args.synthetic and not confirm_recording(len(cues)):
        print("Recording cancelled before opening the serial port.")
        return 0
    source = "synthetic" if args.synthetic else ("v3_recording" if prompted else "off_body_bench")
    session_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    label = args.label
    if args.signal_check:
        label = "one_channel_rest_close_check_v1"
    elif args.block is not None:
        label = "one_channel_five_class_collection_v1" if five_classes else "one_channel_collection_v1"
    elif args.pilot:
        label = "one_channel_five_class_pilot_v1" if five_classes else "one_channel_pilot_v1"
    session = source, session_id, label
    directory = DATA_DIR / ("synthetic" if args.synthetic else ("pilot" if prompted else "bench"))
    if args.block is not None and not args.synthetic:
        directory = DATA_DIR / "collections" / collection
    directory.mkdir(parents=True, exist_ok=True)
    partial = directory / f"{session_id}.partial.csv"
    filename = f"block-{args.block:02d}" if args.block and not args.synthetic else session_id
    destination = directory / f"{filename}.csv"
    if destination.exists():
        raise ValueError(f"Completed block already exists: {destination}")

    plot = None
    if not args.headless:
        import matplotlib.pyplot as plt
        if plt.get_backend().lower() == "agg":
            raise ValueError("A desktop plot backend is required. Use --headless for CSV only.")
        plot = LivePlot(plt, "Waiting for ADC data" if prompted else label)

    port_name = "loop://" if args.synthetic else args.port
    try:
        with serial.serial_for_url(port_name, baudrate=460800, timeout=0, write_timeout=1) as port:
            with partial.open("x", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                header = PROMPT_HEADER if prompted else HEADER
                writer.writerow(header)
                prompts = PromptWriter(writer, cues, block_info, speed=9 if args.synthetic else 1) if prompted else None
                capture = Capture(prompts if prompts else writer, session)
                started = time.monotonic()
                last_data = last_flush = started
                first_data = None
                mock_index = 0
                while True:
                    elapsed = 0.0 if first_data is None else time.monotonic() - first_data
                    prompt = prompts.prompt(elapsed) if prompts else None
                    if prompts is not None and prompt is None:
                        break
                    if args.synthetic:
                        port.write(synthetic_chunk(mock_index))
                        mock_index += 20
                    before = capture.rows
                    capture.feed(port.read(min(port.in_waiting or 1, 65536)))
                    now = time.monotonic()
                    if capture.rows > before:
                        last_data = now
                        if first_data is None:
                            first_data = now
                    if first_data is None and now - started > 5:
                        raise ValueError("No ADC1 data received. Check the COM port and ADC firmware.")
                    if first_data is not None:
                        if now - last_data > 2:
                            raise ValueError("ADC stream stopped before the capture finished.")
                        if prompts is None and now - first_data >= args.seconds:
                            break
                    if now - last_flush >= 1:
                        handle.flush()
                        last_flush = now
                    if plot is None:
                        time.sleep(0.04)
                    elif not plot.update(capture, prompt):
                        if prompts is not None:
                            raise ValueError("Recording ended before all prompts finished.")
                        break

        summary = inspect_csv(partial, session, capture.rows, capture.missing, header)
        if prompts is not None:
            prompts.verify(partial)
            if capture.missing or capture.invalid:
                raise ValueError("Recording contains missing or invalid frames. See the partial CSV.")
        partial.rename(destination)
        print(f"{source}: verified {summary}, {capture.invalid} invalid lines")
        print(destination)
        return int(bool(capture.missing or capture.invalid))
    finally:
        if plot is not None:
            plot.plt.close(plot.figure)
        if partial.exists():
            print(f"Incomplete capture kept at {partial}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--port", help="ESP32 USB serial port, for example COM11")
    inputs.add_argument("--synthetic", action="store_true", help="exercise the recorder through software loopback")
    parser.add_argument("--headless", action="store_true", help="record without opening the live plot")
    parser.add_argument("--seconds", type=float, default=15)
    parser.add_argument("--label", default="isolated_input", help="description of the bench test")
    prompted = parser.add_mutually_exclusive_group()
    prompted.add_argument("--signal-check", action="store_true", help="prompt two rest and two close trials")
    prompted.add_argument("--pilot", action="store_true", help="prompt two supervised trials per class")
    prompted.add_argument("--block", type=int, choices=range(1, 7), help="record one block with five trials per class")
    parser.add_argument("--collection", help="short pseudonymous ID shared by all six blocks")
    parser.add_argument("--fifth", choices=("none", "pinch", "v_sign"), default="none",
                        help="optional fifth active gesture for reproducing an older protocol")
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be a finite positive number")
    if (args.signal_check or args.pilot or args.block is not None) and args.headless and not args.synthetic:
        parser.error("A live pilot requires the visible prompts and local start confirmation.")
    if args.block is not None and not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,31}", args.collection or ""):
        parser.error("--block requires --collection with a short lowercase ID using letters, digits or hyphens.")
    try:
        raise SystemExit(record(args))
    except (OSError, ValueError, serial.SerialException) as error:
        parser.exit(1, f"ADC capture failed: {error}\n")


if __name__ == "__main__":
    main()
