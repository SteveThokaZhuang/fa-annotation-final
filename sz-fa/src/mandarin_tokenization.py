"""Segment Han runs using the selected MFA dictionary, preserving all letters."""
from functools import lru_cache
from pathlib import Path
import re
import unicodedata


@lru_cache(maxsize=8)
def vocabulary(path):
    with Path(path).open(encoding='utf-8') as handle:
        return frozenset(line.split()[0].casefold() for line in handle if line.strip())


def tokenize(text, dictionary):
    known = vocabulary(str(Path(dictionary).resolve()))
    # Keep letters/numbers verbatim (up to NFKC/case); punctuation is not spoken.
    runs = re.findall(r'[\u3400-\u4dbf\u4e00-\u9fff]+|[^\W_]+',
                      unicodedata.normalize('NFKC', text).casefold())
    output = []
    for run in runs:
        if not re.fullmatch(r'[\u3400-\u4dbf\u4e00-\u9fff]+', run):
            # Separate adjacent Latin/Han runs without losing source letters.
            if re.search(r'[\u3400-\u4dbf\u4e00-\u9fff]', run):
                output.extend(tokenize(' '.join(re.findall(r'[\u3400-\u4dbf\u4e00-\u9fff]+|[^\u3400-\u4dbf\u4e00-\u9fff]+', run)), dictionary).split())
            else:
                output.append(run)
            continue
        # Minimize uncovered characters first, token count second. Unknown
        # characters remain explicit; downstream OOV validation rejects them.
        dp = [(0, 0, [])] + [None] * len(run)
        for end in range(1, len(run) + 1):
            candidates = []
            for start in range(max(0, end - 30), end):
                token = run[start:end]
                if token in known or end - start == 1:
                    prev = dp[start]
                    candidates.append((prev[0] + (len(token) if token not in known else 0),
                                       prev[1] + 1, prev[2] + [token]))
            dp[end] = min(candidates, key=lambda x: x[:2])
        output.extend(dp[-1][2])
    return ' '.join(output)
