"""Writable inference caches when the launching account's home is read-only."""
import os
from pathlib import Path


def configure(scratch, environment=None):
    env = os.environ if environment is None else environment
    root = Path(scratch) / 'runtime-cache' / ('u' + str(os.getuid()))
    defaults = dict(XDG_CACHE_HOME=root / 'xdg', NUMBA_CACHE_DIR=root / 'numba',
                    TRITON_CACHE_DIR=root / 'triton', TORCHINDUCTOR_CACHE_DIR=root / 'inductor',
                    VLLM_CACHE_ROOT=root / 'vllm', VLLM_CONFIG_ROOT=root / 'vllm-config',
                    XDG_CONFIG_HOME=root / 'config', FLASHINFER_WORKSPACE_BASE=root / 'flashinfer')
    for name, path in defaults.items():
        if not env.get(name):
            path.mkdir(parents=True, exist_ok=True)
            env[name] = str(path)
    return {name: env[name] for name in defaults}
