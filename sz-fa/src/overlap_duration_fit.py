"""Shrink fresh alignments inside their native spans to resolve one speaker."""
import math


def fit_intervals(intervals, mutable, max_fraction=.10):
    """Minimize worst fractional duration loss, then total trimming.

    ``intervals`` are in authoritative source order for ONE speaker. Fixed
    intervals cannot move. Fresh intervals may only shrink inward, by at most
    ``max_fraction`` of their uncompressed word span. Preexisting fixed/fixed
    overlaps are outside the requested repair scope.
    """
    if not 0 <= max_fraction < 1:
        raise ValueError('Invalid duration-loss ceiling')
    mutable = set(mutable)
    lookup = {r['id']: r for r in intervals}
    if len(lookup) != len(intervals) or not mutable <= lookup.keys():
        raise ValueError('Duplicate or unknown interval IDs')
    for r in intervals:
        if not all(math.isfinite(r[k]) for k in ('start', 'end')) or r['start'] >= r['end']:
            raise ValueError('Invalid native interval')
    ids = [r['id'] for r in intervals if r['id'] in mutable]
    pos = {uid: i for i, uid in enumerate(ids)}
    edges = [(a, b, a['end'] - b['start']) for i, a in enumerate(intervals)
             for b in intervals[i + 1:]
             if (a['id'] in mutable or b['id'] in mutable) and a['end'] > b['start'] + 1e-9]
    bounds = {r['id']: [r['start'], r['end']] for r in intervals}
    if not edges:
        return dict(feasible=True, bounds=bounds, adjustments={}, max_fraction=0.)
    from scipy.optimize import linprog
    n = len(ids); variables = 2 * n + 1
    matrix, rhs = [], []
    for a, b, amount in edges:
        row = [0.] * variables
        if a['id'] in pos:
            row[2 * pos[a['id']] + 1] = -1.
        if b['id'] in pos:
            row[2 * pos[b['id']]] = -1.
        matrix.append(row); rhs.append(-amount)
    for uid, i in pos.items():
        row = [0.] * variables; row[2*i] = row[2*i+1] = 1.
        current = lookup[uid]['end'] - lookup[uid]['start']
        reference = lookup[uid].get('reference_duration', current)
        if not math.isfinite(reference) or reference < current - 1e-8 or reference <= 0:
            raise ValueError('Invalid native reference duration')
        row[-1] = -reference
        # Count any prior boundary clamp in the SAME cumulative budget.
        matrix.append(row); rhs.append(current - reference)
    limits = [(0., None)] * (2*n) + [(0., max_fraction)]
    options = dict(primal_feasibility_tolerance=1e-9, dual_feasibility_tolerance=1e-9)
    result = linprog([0.]*(2*n)+[1.], A_ub=matrix, b_ub=rhs, bounds=limits,
                     method='highs', options=options)
    if not result.success:
        return dict(feasible=False, reason='overlap_exceeds_10_percent_budget', solver=result.message)
    # Fix the best worst-case fraction, and avoid unnecessary trims elsewhere.
    limits[-1] = (0., min(max_fraction, float(result.x[-1]) + 1e-11))
    refined = linprog([1.]*(2*n)+[0.], A_ub=matrix, b_ub=rhs, bounds=limits,
                      method='highs', options=options)
    if refined.success:
        result = refined
    adjustments = {}; maximum = 0.
    for uid, i in pos.items():
        native = lookup[uid]; duration = native['end'] - native['start']
        left, right = max(0., float(result.x[2*i])), max(0., float(result.x[2*i+1]))
        reference = native.get('reference_duration', duration)
        fraction = (reference - duration + left + right) / reference
        if fraction > max_fraction + 1e-9:
            return dict(feasible=False, reason='duration_loss_ceiling_violated')
        bounds[uid] = [native['start'] + left, native['end'] - right]
        if left + right > 1e-10:
            maximum = max(maximum, fraction)
            adjustments[uid] = dict(original_interval=[native['start'], native['end']],
                adjusted_interval=bounds[uid], left_trim_seconds=left, right_trim_seconds=right,
                duration_loss_fraction=fraction, reference_duration=reference,
                scale=(duration-left-right)/duration, total_scale=1.-fraction)
    for a, b, _ in edges:
        if bounds[a['id']][1] > bounds[b['id']][0] + 1e-8:
            return dict(feasible=False, reason='residual_overlap_after_fit')
    return dict(feasible=True, bounds=bounds, adjustments=adjustments, max_fraction=maximum)


def remap_words(words, lower, upper):
    """Uniformly shrink every word/gap; preserve native word order and labels."""
    a, b = words[0]['start'], words[-1]['end']
    if not a - 1e-8 <= lower < upper <= b + 1e-8:
        raise ValueError('Only inward compression is permitted')
    scale = (upper - lower) / (b - a)
    if not .90 - 1e-9 <= scale <= 1. + 1e-9:
        raise ValueError('More than 10% duration compression')
    result = [dict(w, start=lower+(w['start']-a)*scale,
                   end=lower+(w['end']-a)*scale) for w in words]
    result[0]['start'] = lower; result[-1]['end'] = upper
    return result
