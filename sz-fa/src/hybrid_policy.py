"""Pure timestamp/language policy for MFA-first chunk replacement.

All endpoint budgets refer to the original words, including when both sides
need repair. A failed repair leaves its caller's words untouched.
"""
import math
from process_speeches import languages, normalize_language, LANG_RANGES

EPS = 1e-8


def fit_words(words, lower, upper, bounds=None, budget=.020, retention=.9):
    """Propagate inward from either edge, consuming gaps before moving words.

    ``bounds`` optionally gives each word its own audio chunk limits. No fixed
    neighbour count is used. Output is committed only if every constraint holds.
    """
    original = [dict(w) for w in words]
    out = [dict(w) for w in words]
    limits = bounds or [(lower, upper)] * len(out)
    if len(limits) != len(out) or not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
        raise ValueError('invalid compression bounds')
    durations = []
    for w, (lo, hi) in zip(original, limits):
        if not all(math.isfinite(float(w[k])) for k in ('start', 'end')) or not lo < hi:
            raise ValueError('invalid compression input')
        d = w['end'] - w['start']
        if d <= EPS:
            raise ValueError('zero/negative duration word cannot be compressed')
        durations.append(d)
    # Left-side contact: shorten the end first, then shift the start only as
    # much as necessary to retain 90%. Continue backwards only across contact.
    edge = upper
    for i in range(len(out) - 1, -1, -1):
        w = out[i]
        w['end'] = min(w['end'], edge, limits[i][1])
        w['start'] = min(w['start'], w['end'] - retention * durations[i])
        edge = w['start']
    # Symmetric right-side contact. Final validation detects incompatible
    # contacts and enforces the cumulative budget against ORIGINAL endpoints.
    edge = lower
    for i, w in enumerate(out):
        w['start'] = max(w['start'], edge, limits[i][0])
        w['end'] = max(w['end'], w['start'] + retention * durations[i])
        edge = w['end']
    for i, (w, old, (lo, hi), d) in enumerate(zip(out, original, limits, durations)):
        if (abs(w['start'] - old['start']) > budget + EPS or
                abs(w['end'] - old['end']) > budget + EPS or
                w['end'] - w['start'] < retention * d - EPS or
                w['start'] < max(lower, lo) - EPS or w['end'] > min(upper, hi) + EPS or
                (i and w['start'] < out[i-1]['end'] - EPS)):
            raise ValueError(f'compression infeasible at word {i}: endpoint budget/chunk bounds/90% duration')
    return out, dict(mode='bounded_compression' if out != original else 'unchanged',
                     endpoint_budget_seconds=budget, minimum_duration_ratio=retention,
                     words_adjusted=sum(a != b for a, b in zip(out, original)))


def chunk_languages(row):
    evidence = row.get('language_evidence') or [row.get('language')]
    return languages(row.get('text', ''), evidence)


def primary_language(row):
    detected = chunk_languages(row)
    declared = normalize_language(row.get('language'))
    if declared in detected:
        return declared
    # A baseline still runs on mixed chunks, using the dominant script. Its
    # result is replaced atomically; it never substitutes for a failed Qwen run.
    scores = {code: len(LANG_RANGES[code].findall(row['text'])) if code in LANG_RANGES
              else sum(c.isascii() and c.isalpha() for c in row['text']) for code in detected}
    return max(scores, key=scores.get)


def language_subchunks(row, words):
    """Use Qwen word timing anchors to crop contiguous language runs.

    Zero-duration words remain in their run's transcript. Run boundaries use
    adjacent Qwen anchors when usable. Collapsed, reversed or nonfinite anchors
    fall back to text-weighted AUDIO crops over the parent chunk. These estimated
    crop boundaries are explicitly tagged; all final word times come from MFA.
    """
    if not words:
        raise ValueError('no Qwen words for language subdivision')
    context = chunk_languages(row)
    groups = []
    for word in words:
        text = word['text']
        hint = 'ja' if 'ja' in context and 'zh' not in context else 'vi' if 'vi' in context else None
        codes = languages(text, [hint] if hint and ((hint == 'ja' and LANG_RANGES['zh'].search(text)) or (hint == 'vi' and any(c.isalpha() and c.isascii() for c in text))) else [])
        # Punctuation follows its preceding run, or the first known language.
        codes = [c for c in codes if c != 'unknown']
        if len(codes) > 1:
            raise ValueError('Qwen word spans multiple languages: ' + text)
        code = codes[0] if codes else (groups[-1]['language'] if groups else primary_language(row))
        if not groups or groups[-1]['language'] != code:
            groups.append(dict(language=code, words=[]))
        groups[-1]['words'].append(word)
    lower, upper = row['chunk_start'], row['chunk_end']
    if not all(math.isfinite(v) for v in (lower, upper)) or upper <= lower:
        raise ValueError('invalid parent chunk for language subdivision')
    boundaries = [lower]
    for left, right in zip(groups, groups[1:]):
        boundary = (left['words'][-1]['end'] + right['words'][0]['start']) / 2
        boundaries.append(min(upper, max(lower, boundary)) if math.isfinite(boundary) else float('nan'))
    boundaries.append(upper)
    method = 'qwen_anchors'
    if any(not math.isfinite(a) or not math.isfinite(b) or b-a <= EPS
           for a, b in zip(boundaries, boundaries[1:])):
        # Do not feed an empty crop into MFA or invent corrected Qwen word
        # times. Repartition the whole AUDIO chunk into positive language runs.
        weights = [max(1, sum(c.isalnum() for w in g['words'] for c in w['text'])) for g in groups]
        total = sum(weights)
        boundaries = [lower]
        cumulative = 0
        for weight in weights[:-1]:
            cumulative += weight
            boundaries.append(lower + (upper-lower)*cumulative/total)
        boundaries.append(upper)
        method = 'text_weighted_after_invalid_qwen_anchors'
    out = []
    for index, group in enumerate(groups):
        lo, hi = boundaries[index:index+2]
        if hi - lo <= EPS:
            raise ValueError('parent audio too short for positive language subchunks')
        out.append(dict(row, id=f"{row['id']}::lang{index}", language=group['language'],
                        text=' '.join(w['text'] for w in group['words']),
                        original_text=' '.join(w['text'] for w in group['words']),
                        chunk_start=lo, chunk_end=hi, duration=hi-lo,
                        audio_start_sample=None, audio_end_sample=None,
                        parent_id=row['id'], language_partition_method=method,
                        estimated_audio_partition=method != 'qwen_anchors'))
    return out


def stitch_chunks(rows):
    """Keep replacement chunks fixed; compress surrounding baseline runs.

    Work only within a recording/channel. Failure is explicit on every chunk
    in the affected run; original timestamps are kept for audit.
    """
    from collections import defaultdict
    tracks = defaultdict(list)
    for row in rows:
        tracks[(row.get('dataset'), row.get('recording_id') or row['audio'], row.get('channel', 0))].append(row)
    repairs = []
    for track in tracks.values():
        track.sort(key=lambda r: (r['chunk_start'], r['chunk_end']))
        index = 0
        while index < len(track):
            if track[index].get('backend') != 'mfa' or track[index].get('error'):
                index += 1
                continue
            stop = index
            while stop < len(track) and track[stop].get('backend') == 'mfa' and not track[stop].get('error'):
                stop += 1
            run = track[index:stop]
            words = [w for r in run for w in r.get('original_words', r['words'])]
            limits = [(r['chunk_start'], r['chunk_end']) for r in run for w in r['words']]
            left = track[index-1] if index else None
            right = track[stop] if stop < len(track) else None
            lo, hi = run[0]['chunk_start'], run[-1]['chunk_end']
            if left and not left.get('error') and left.get('words'):
                lo = max(lo, left['words'][-1]['end'])
            if right and not right.get('error') and right.get('words'):
                hi = min(hi, right['words'][0]['start'])
            try:
                fitted, repair = fit_words(words, lo, hi, limits)
                pos = 0
                for r in run:
                    n = len(r['words']); r['words'] = fitted[pos:pos+n]; pos += n
                if repair['words_adjusted']:
                    repairs.append(dict(chunk_ids=[r['id'] for r in run], **repair))
            except ValueError as exc:
                for r in run:
                    r['error'] = 'chunk boundary: ' + str(exc)
                repairs.append(dict(chunk_ids=[r['id'] for r in run], error=str(exc)))
            index = stop
        # Replacement-to-replacement contacts have no adjustable baseline.
        for left, right in zip(track, track[1:]):
            if (left.get('words') and right.get('words') and
                    left['words'][-1]['end'] > right['words'][0]['start'] + EPS):
                for r in (left, right):
                    r.setdefault('error', 'unresolved chunk overlap')
    return repairs
