"""Causal gate on the rectified V3 envelope. No trial or cue inputs."""
import numpy as np


def schedule(adc, wait=19):
    """One event after wait ticks from first high block, rearm on quiet."""
    if wait < 1:
        raise ValueError("Wait must be positive")
    base = np.median(adc[:500])
    noise = np.median(np.abs(adc[:500].astype(float)-base))
    high = max(5., 6*noise)
    up = down = 0
    onset = None
    sent = False
    for end in range(559, len(adc), 50):
        level = float(np.mean(adc[end-49:end+1]))-base
        up = up+1 if level >= high else 0
        down = down+1 if level < high*.4 else 0
        if onset is None and up == 2:
            onset = end-50
        if down >= 5:
            onset = None
            sent = False
        if end < 1609:
            continue
        state = 'idle' if onset is None else 'held' if sent else 'settling'
        if onset is not None and not sent and end-onset >= wait*50 and not down:
            state = 'infer'
            sent = True
        yield state
