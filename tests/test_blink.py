from types import SimpleNamespace

import main


def make_landmarks(left_gap=0.16, right_gap=0.16):
    landmarks = [SimpleNamespace(x=0.5, y=0.5) for _ in range(478)]
    def set_eye(indices, gap):
        points = [
            (0.0, 0.5), (0.3, 0.5-gap/2), (0.7, 0.5-gap/2),
            (1.0, 0.5), (0.7, 0.5+gap/2), (0.3, 0.5+gap/2)
        ]
        for index, (x, y) in zip(indices, points):
            landmarks[index] = SimpleNamespace(x=x, y=y)
    set_eye(main.LEFT_EYE, left_gap)
    set_eye(main.RIGHT_EYE, right_gap)
    return landmarks


def classify(monkeypatch, times, gaps, profile=None):
    clock = iter([times[0] - 0.01, *times])
    monkeypatch.setattr(main.time, "monotonic", lambda: next(clock))
    detector = main.BlinkDetector(profile or {
        "eye_open_baseline": [0.16, 0.16],
        "eye_close_threshold": [0.1088, 0.1088],
        "eye_reopen_threshold": [0.1248, 0.1248],
    })
    states = []
    for now, gap in zip(times, gaps):
        states.append(detector.update(make_landmarks(gap, gap)))
    return states


def test_short_blink_selects_and_long_blink_restarts(monkeypatch):
    short = classify(monkeypatch, [2.0, 2.1, 2.4], [0.16, 0.10, 0.16])[-1]
    long = classify(monkeypatch, [2.0, 2.1, 3.3], [0.16, 0.10, 0.16])[-1]
    assert short[:3] == (True, False, False)
    assert long[:3] == (False, True, False)


def test_flicker_and_out_of_range_durations_do_not_select(monkeypatch):
    flicker = classify(monkeypatch, [2.0, 2.1, 2.14, 2.15], [0.16, 0.10, 0.115, 0.16])
    too_short = classify(monkeypatch, [2.0, 2.1, 2.15], [0.16, 0.10, 0.16])[-1]
    medium = classify(monkeypatch, [2.0, 2.1, 2.8], [0.16, 0.10, 0.16])[-1]
    assert flicker[-1][:2] == (False, False)
    assert too_short[:2] == (False, False)
    assert medium[:2] == (False, False)


def test_wink_mode_is_optional_and_one_eye_can_select(monkeypatch):
    monkeypatch.setattr(main, "WINK_MODE", True)
    times = iter([1.99, 2.0, 2.1, 2.4])
    monkeypatch.setattr(main.time, "monotonic", lambda: next(times))
    detector = main.BlinkDetector({
        "eye_open_baseline": [0.16, 0.16],
        "eye_close_threshold": [0.1088, 0.1088],
        "eye_reopen_threshold": [0.1248, 0.1248],
    })
    detector.update(make_landmarks())
    detector.update(make_landmarks(0.10, 0.16))
    event = detector.update(make_landmarks())
    assert event[0] is True
