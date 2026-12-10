"""Apply the versioned backchannel map before ASR disagreement and fusion."""
from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path


@lru_cache(maxsize=8)
def _load(path, expected_hash):
    path = Path(path)
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected_hash and actual != expected_hash:
        raise ValueError('ASR mapping SHA256 mismatch: ' + str(path))
    module_path = Path(__file__).resolve().parents[2] / 'sz-fa/src/english_backchannel_mapping.py'
    spec = importlib.util.spec_from_file_location('_asr_backchannel_mapping', module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, module.load_mapping(path), actual


def apply_asr_mapping(value, settings):
    path = settings.get('english_backchannel_map')
    if not path or not isinstance(value.get('text'), str) or value.get('transcription_error'):
        return
    evidence = [value.get('language'), settings.get('language')]
    if not any(str(x).casefold() in ('en', 'english', 'en-us', 'en-gb') for x in evidence):
        return
    module, mapping, sha = _load(path, settings.get('english_backchannel_map_sha256'))
    before = value['text']
    after, events = module.map_english_backchannels(before, mapping)
    value['asr_text_mapping'] = dict(mapping_file=str(path), mapping_sha256=sha,
                                   events=events, applied_before='disagreement_and_rover')
    if events:
        value['text_before_asr_mapping'] = before
        value['text'] = after
