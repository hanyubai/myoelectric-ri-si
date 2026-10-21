"""DB6 v0.2 protocol, zero-based half-open published-sample indices; no EMG IO."""
import re
import numpy as np

LABELS = (1, 3, 4, 6, 9, 10, 11)
REPS = (2, 4, 6, 8, 10, 12)
EXCLUDED = frozenset(('S2_D2_T2', 'S9_D1_T1'))
CHANNELS = (0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15)
# Each row: start, stop, class_label, repetition, block (-1=full, 0/1=half).
COLUMNS = ('start', 'stop', 'label', 'repetition', 'block')

def identity(session):
    match = re.fullmatch(r'S(\d+)_D(\d+)_T(\d+)', session)
    if match is None:
        raise ValueError('Invalid session identity')
    s, d, t = map(int, match.groups())
    if not (1 <= s <= 10 and 1 <= d <= 5 and t in (1, 2)):
        raise ValueError('Session outside DB6 protocol')
    return s, d, t

def expected_sources(target):
    s, d, _ = identity(target)
    if d not in (3, 4, 5):
        raise ValueError('Target must be on day 3, 4 or 5')
    return [f'S{s}_D{day}_T{t}' for day in range(1, d) for t in (1, 2)
            if f'S{s}_D{day}_T{t}' not in EXCLUDED]

def integers(value):
    a = np.asarray(value)
    if a.dtype.kind not in 'iuf' or not np.isfinite(a).all() or np.any(a != np.floor(a)):
        raise ValueError('Expected finite integer-valued indices or labels')
    if np.any(a < 0) or np.any(a > np.iinfo(np.int64).max - 1):
        raise ValueError('Indices or labels outside int64 range')
    return a.astype(np.int64)

def make_session_index(labels, repetitions):
    y, r = integers(labels).ravel(), integers(repetitions).ravel()
    if len(y) == 0 or y.shape != r.shape:
        raise ValueError('Empty or inconsistent labels')
    edges = np.r_[0, np.flatnonzero((y[1:] != y[:-1]) | (r[1:] != r[:-1])) + 1, len(y)]
    spans = {}
    for a, b in zip(edges[:-1], edges[1:]):
        if y[a] in LABELS and r[a] in REPS:
            spans.setdefault((int(y[a]), int(r[a])), []).append((int(a), int(b)))
    full, half, centers = [], [], []
    for c in LABELS:
        for rep in REPS:
            seg = spans.get((c, rep), [])
            if len(seg) != 1 or seg[0][1] - seg[0][0] < 2000:
                raise ValueError(f'Class {c}, repetition {rep}: need one contiguous >=2000-sample segment')
            a, b = seg[0]
            start = a + (b - a - 2000) // 2
            centers.append((start, start + 2000, c, rep))
            full.extend((k, k + 500, c, rep, -1) for k in range(start, start + 1501, 100))
            for block in (0, 1):
                half.extend((k, k + 500, c, rep, block)
                            for k in range(start + 1000*block, start + 1000*block + 501, 100))
    return dict(full=np.asarray(full, dtype=np.int64), half=np.asarray(half, dtype=np.int64),
                centers=np.asarray(centers, dtype=np.int64), n_samples=np.asarray(len(y)))

def assert_disjoint(a, b):
    """Reject any overlap between two sets of half-open intervals, including nested ones."""
    events = [(int(x[0]), int(x[1]), 0) for x in a] + [(int(x[0]), int(x[1]), 1) for x in b]
    ends = [-1, -1]
    for start, stop, group in sorted(events):
        if start < 0 or stop <= start:
            raise ValueError('Invalid interval')
        if start < ends[1-group]:
            raise ValueError('Shared published samples across partitions')
        ends[group] = max(ends[group], stop)

def split_unit(index, repetition):
    if repetition not in REPS:
        raise ValueError('Invalid calibration repetition')
    full, half = index['full'], index['half']
    cal = np.flatnonzero(full[:, 3] == repetition)
    test = np.flatnonzero(full[:, 3] != repetition)
    blocks = [np.flatnonzero((half[:, 3] == repetition) & (half[:, 4] == b)) for b in (0, 1)]
    if (len(cal), len(test), *(len(x) for x in blocks)) != (112, 560, 42, 42):
        raise ValueError('Unexpected partition counts')
    assert_disjoint(full[cal], full[test])
    assert_disjoint(half[blocks[0]], half[blocks[1]])
    return dict(calibration_full=cal.tolist(), test_full=test.tolist(),
                calibration_half_0=blocks[0].tolist(), calibration_half_1=blocks[1].tolist())

def validate_rows(rows, repetitions, block=-1):
    a = np.asarray(rows)
    if a.ndim != 2 or a.shape[1] != 5 or a.dtype.kind not in 'iu':
        raise ValueError('Window rows must be an integer N by 5 array')
    n = 16 if block == -1 else 6
    if block not in (-1, 0, 1) or a.shape[0] != 7*len(repetitions)*n:
        raise ValueError('Incorrect number of windows')
    if set(a[:, 2]) != set(LABELS) or set(a[:, 3]) != set(repetitions):
        raise ValueError('Unexpected class/repetition coverage')
    if np.any(a[:, 0] < 0) or np.any(a[:, 1]-a[:, 0] != 500) or np.any(a[:, 4] != block):
        raise ValueError('Invalid window length or block')
    spans = []
    for c in LABELS:
        for rep in repetitions:
            w = a[(a[:, 2] == c) & (a[:, 3] == rep)]
            starts = np.sort(w[:, 0])
            if len(w) != n or not np.array_equal(starts, starts[0]+100*np.arange(n)):
                raise ValueError('Invalid within-segment window grid')
            spans.append((int(starts[0]), int(starts[-1]+500)))
    for i, span in enumerate(spans):
        assert_disjoint([span], spans[i+1:])
    return a
