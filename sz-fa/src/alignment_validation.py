"""Transcript checks shared by alignment producers and acceptance gates."""
import unicodedata
import re

OOV_LABELS = frozenset({'<unk>', '[unk]', '<oov>', 'spn'})


def lexical(text):
    return ''.join(c for c in unicodedata.normalize('NFKC', str(text)).casefold()
                   if c.isalnum())


def content_issues(words, text=None):
    """Unknown phones are never a transcript, even with valid timestamps.

    Ignore case, whitespace and punctuation when comparing the complete
    transcript; do not permit dropped, duplicated or substituted letters.
    ``text=None`` performs the OOV check without a transcript comparison.
    """
    issues = [dict(index=i, text=w.get('text', ''), start=w.get('start'),
                   end=w.get('end'), reason='oov')
              for i, w in enumerate(words)
              if str(w.get('text', '')).strip().casefold() in OOV_LABELS]
    if text is not None and lexical(''.join(w.get('text', '') for w in words)) != lexical(text):
        issues.append(dict(index=-1, text=str(text), reason='transcript_coverage_mismatch'))
    return issues


def granularity_issues(words, max_word_seconds=5.):
    """Review coarse units and long spans without guessing new word times."""
    issues = []
    for i, word in enumerate(words):
        text = word.get('text', '')
        latin_units = sum(any('LATIN' in unicodedata.name(c, '') and c.isalpha()
                              for c in token) for token in text.split())
        if len(re.findall(r'[\u3400-\u4dbf\u4e00-\u9fff]', text)) >= 8 or latin_units > 1:
            issues.append(dict(index=i, text=text, reason='coarse_word_unit'))
        if word.get('end', 0.) - word.get('start', 0.) > max_word_seconds:
            issues.append(dict(index=i, text=text, start=word.get('start'),
                               end=word.get('end'), reason='word_duration_gt5s'))
    return issues
