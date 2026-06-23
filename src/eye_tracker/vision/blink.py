from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


@dataclass(frozen=True)
class BlinkEvent:
    t_start: float
    t_end: float
    duration_ms: float


def detect_blinks_from_ear(
    t: List[float],
    ear: List[Optional[float]],
    ear_threshold: float = 0.20,
    min_frames: int = 6,
    merge_gap_s: float = 0.05,
    min_duration_ms: float = 80.0,
    max_duration_ms: float = 800.0,
) -> List[BlinkEvent]:
    """
    Simple blink detector:
    - blink region = consecutive frames with ear < threshold
    - require at least min_frames duration
    - merge two blinks if the gap between them is small (merge_gap_s)
    - filter to physiological blink range [min_duration_ms, max_duration_ms]
      (min_frames=6 was designed for 30fps; at 200fps it allows 28ms events
      that are sub-physiological — the duration filter removes these)

    t: timestamps per frame (seconds, monotonic)
    ear: per-frame EAR values, can contain None for missing face/landmarks
    """
    assert len(t) == len(ear)

    events: List[BlinkEvent] = []
    in_blink = False
    start_idx = 0
    low_count = 0

    for i, (ti, ei) in enumerate(zip(t, ear)):
        is_low = (ei is not None) and (ei < ear_threshold)

        if is_low:
            low_count += 1
            if not in_blink and low_count == 1:
                # candidate start
                start_idx = i
            if not in_blink and low_count >= min_frames:
                in_blink = True
        else:
            # reset counter if the eye is not "low"
            if in_blink:
                # blink ends at previous frame
                end_idx = i - 1
                t_start = t[start_idx]
                t_end = t[end_idx]
                dur_ms = (t_end - t_start) * 1000.0
                events.append(BlinkEvent(t_start=t_start, t_end=t_end, duration_ms=dur_ms))
            in_blink = False
            low_count = 0

    # handle blink reaching end
    if in_blink:
        end_idx = len(t) - 1
        t_start = t[start_idx]
        t_end = t[end_idx]
        dur_ms = (t_end - t_start) * 1000.0
        events.append(BlinkEvent(t_start=t_start, t_end=t_end, duration_ms=dur_ms))

    # merge close events
    if not events:
        return events

    merged: List[BlinkEvent] = []
    cur = events[0]
    for nxt in events[1:]:
        gap = nxt.t_start - cur.t_end
        if gap <= merge_gap_s:
            # merge
            new_end = nxt.t_end
            new_dur = (new_end - cur.t_start) * 1000.0
            cur = BlinkEvent(t_start=cur.t_start, t_end=new_end, duration_ms=new_dur)
        else:
            merged.append(cur)
            cur = nxt
    merged.append(cur)

    # Apply physiological duration filter
    return [b for b in merged if min_duration_ms <= b.duration_ms <= max_duration_ms]