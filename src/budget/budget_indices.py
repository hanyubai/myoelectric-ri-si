"""Pure label/index functions for the paired 1s/2s audit. No feature/model IO."""
import re
import numpy as np

LABELS = (1, 3, 4, 6, 9, 10, 11)
REPS = (2, 4, 6, 8, 10, 12)
CAL_REPS = (2, 4, 6)
TEST_REPS = (8, 10, 12)
EXCLUDED = frozenset(('S2_D2_T2', 'S9_D1_T1'))
COLUMNS = ('start', 'stop', 'label', 'repetition', 'block')

def identity(name):
    match = re.fullmatch(r'S(\d+)_D(\d+)_T(\d+)', name)
    if not match:
        raise ValueError('Invalid session name')
    s, d, t = map(int, match.groups())
    if not (1 <= s <= 10 and 1 <= d <= 5 and t in (1, 2)):
        raise ValueError('Session outside fixed DB6 design')
    return s, d, t

def integer_labels(values):
    x = np.asarray(values).ravel()
    if (x.size == 0 or x.dtype.kind not in 'iuf' or not np.isfinite(x).all()
            or np.any(x < 0) or np.any(x > 2**53 - 1) or np.any(x != np.floor(x))):
        raise ValueError('Need nonnegative finite integer-valued labels')
    return x.astype(np.int64)

def segments(labels, repetitions):
    y, r = integer_labels(labels), integer_labels(repetitions)
    if y.shape != r.shape:
        raise ValueError('Label lengths differ')
    edges = np.r_[0, np.flatnonzero((y[1:] != y[:-1]) | (r[1:] != r[:-1])) + 1, len(y)]
    spans = {}
    for a, b in zip(edges[:-1], edges[1:]):
        if int(y[a]) in LABELS and int(r[a]) in REPS:
            spans.setdefault((int(y[a]), int(r[a])), []).append((int(a), int(b)))
    return spans, len(y)

def unique_span(spans, label, repetition):
    found = spans.get((label, repetition), [])
    if len(found) != 1:
        raise ValueError(f'Need unique contiguous segment: {label}/{repetition}')
    return found[0]

def center(span, seconds):
    if seconds not in (1, 2):
        raise ValueError('Only fixed budgets 1s and 2s')
    a, b = map(int, span)
    n = 2000 * seconds
    if a < 0 or b - a < n:
        raise ValueError('Contiguous segment shorter than frozen budget')
    start = a + (b - a - n) // 2
    return start, start + n

def window_rows(span, label, repetition, block=-1):
    a, b = map(int, span)
    if block not in (-1, 0, 1) or a < 0 or b - a < 500 or (b - a - 500) % 100:
        raise ValueError('Invalid window/block grid')
    return np.asarray([(k, k + 500, label, repetition, block)
                       for k in range(a, b - 499, 100)], dtype=np.int64)

def disjoint(left, right):
    """Half-open sample intervals; handles nested and overlapping within-side windows."""
    ends = [-1, -1]
    events = [(int(a[0]), int(a[1]), 0) for a in left]
    events += [(int(a[0]), int(a[1]), 1) for a in right]
    for a, b, group in sorted(events):
        if a < 0 or b <= a or a < ends[1 - group]:
            raise ValueError('Cross-partition sample overlap or invalid interval')
        ends[group] = max(ends[group], b)

def source_sessions(target):
    s, d, _ = identity(target)
    if d not in (3, 4, 5):
        raise ValueError('Invalid target day')
    return [f'S{s}_D{day}_T{trial}' for day in range(1, d) for trial in (1, 2)
            if f'S{s}_D{day}_T{trial}' not in EXCLUDED]

def make_index(spans, n_samples, target):
    full, centers = [], []
    for c in LABELS:
        for rep in REPS:
            span = center(unique_span(spans, c, rep), 1)
            centers.append((*span, c, rep))
            full.append(window_rows(span, c, rep))
    result = dict(source_full=np.concatenate(full), source_centers=np.asarray(centers, dtype=np.int64),
                  n_samples=np.asarray(n_samples, dtype=np.int64))
    if not target:
        return result
    result['test_full'] = result['source_full'][np.isin(result['source_full'][:, 3], TEST_REPS)]
    for seconds in (1, 2):
        full, halves, centers = [], [], []
        for c in LABELS:
            for rep in CAL_REPS:
                a, b = center(unique_span(spans, c, rep), seconds)
                centers.append((a, b, c, rep))
                full.append(window_rows((a, b), c, rep))
                midpoint = a + 1000 * seconds
                halves.extend((window_rows((a, midpoint), c, rep, 0),
                               window_rows((midpoint, b), c, rep, 1)))
        result[f'calibration_full_{seconds}s'] = np.concatenate(full)
        result[f'calibration_half_{seconds}s'] = np.concatenate(halves)
        result[f'calibration_centers_{seconds}s'] = np.asarray(centers, dtype=np.int64)
        disjoint(result[f'calibration_full_{seconds}s'], result['test_full'])
    return result

def unit_reference(name, index, rep, seconds):
    if rep not in CAL_REPS or seconds not in (1, 2):
        raise ValueError('Outside fixed paired design')
    full_key, half_key = f'calibration_full_{seconds}s', f'calibration_half_{seconds}s'
    full, half, test = index[full_key], index[half_key], index['test_full']
    cal = np.flatnonzero(full[:, 3] == rep)
    blocks = [np.flatnonzero((half[:, 3] == rep) & (half[:, 4] == b)) for b in (0, 1)]
    expected = (112, 42) if seconds == 1 else (252, 112)
    if (len(cal), *(len(x) for x in blocks), len(test)) != (expected[0], expected[1], expected[1], 336):
        raise ValueError('Wrong partition counts')
    disjoint(full[cal], test)
    disjoint(half[blocks[0]], half[blocks[1]])
    s, d, t = identity(name)
    return dict(unit=f'{name}_R{rep}_B{seconds:.1f}', pair_id=f'{name}_R{rep}', subject=s,
                target_session=name, target_day=d, target_trial=t, calibration_rep=rep,
                budget_seconds=seconds, source_sessions=source_sessions(name),
                target_index=f'sessions/{name}.npz', source_index_key='source_full',
                calibration_full_key=full_key, calibration_full_rows=cal.tolist(),
                calibration_half_key=half_key, calibration_half_0_rows=blocks[0].tolist(),
                calibration_half_1_rows=blocks[1].tolist(), test_key='test_full',
                test_rows=list(range(336)), calibration_windows=len(cal),
                half_windows=len(blocks[0]), test_windows=336,
                globally_future_test=bool(test[:, 0].min() >= full[cal, 1].max()))
