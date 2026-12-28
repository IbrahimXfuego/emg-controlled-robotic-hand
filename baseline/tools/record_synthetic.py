"""Write and verify a labelled synthetic recorder fixture."""

import argparse
import csv
import math
import random
import tempfile
from pathlib import Path


SAMPLE_PERIOD_US = 2_000
TRIALS = 2
SAMPLES_PER_PHASE = 250
PHASES = ("prepare", "hold", "relax")
SAMPLE_COUNT = TRIALS * len(PHASES) * SAMPLES_PER_PHASE
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data" / "synthetic"


def columns(channels):
    return (
        "source_kind", "session_id", "participant_id", "block_id", "trial_id",
        "sample_index", "timestamp_us",
        *(f"ch{channel}_adc" for channel in range(1, channels + 1)),
        "gesture", "phase",
    )


def trial_labels(sample_index):
    trial, position = divmod(sample_index, len(PHASES) * SAMPLES_PER_PHASE)
    phase = PHASES[position // SAMPLES_PER_PHASE]
    gesture = ("open", "close")[trial] if phase == "hold" else "rest"
    return trial + 1, gesture, phase


def fixture_rows(channels):
    randomizer = random.Random(42)
    for sample_index in range(SAMPLE_COUNT):
        trial, gesture, phase = trial_labels(sample_index)
        signal = {"rest": 0, "open": 150, "close": 320}[gesture]
        adc_codes = (
            round(250 + 30 * channel + signal / (channel + 1)
                  + 10 * math.sin(sample_index / 16 + channel)
                  + randomizer.randint(-4, 4))
            for channel in range(channels)
        )
        yield (
            "synthetic", "synthetic-smoke", "synthetic", 1, trial,
            sample_index, sample_index * SAMPLE_PERIOD_US, *adc_codes,
            gesture, phase,
        )


def verify_csv(path, channels):
    header = columns(channels)
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        if next(reader, None) != list(header):
            raise ValueError("Unexpected CSV columns")
        count = 0
        for index, (row, expected) in enumerate(
            zip(reader, fixture_rows(channels), strict=True)
        ):
            if row != [str(value) for value in expected]:
                raise ValueError(f"CSV row {index + 2} differs from the fixture")
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channels", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", prefix="smoke-", suffix=".csv",
        dir=OUTPUT_DIR, delete=False,
    ) as handle:
        path = Path(handle.name)
        writer = csv.writer(handle)
        writer.writerow(columns(args.channels))
        writer.writerows(fixture_rows(args.channels))
    count = verify_csv(path, args.channels)
    print(f"SYNTHETIC ONLY: verified {count} rows, {args.channels} channel(s)")
    print(path)


if __name__ == "__main__":
    main()
