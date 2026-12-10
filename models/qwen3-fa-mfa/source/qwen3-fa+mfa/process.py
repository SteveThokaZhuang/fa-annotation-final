"""Original FA+MFA CLI, defaulting to the shared MFA-first hybrid patch."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/'sz-fa/src'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'qwen3-fa'))
from process import parser, run


def main():
    p = parser()
    p.add_argument('--fa-policy', choices=['hybrid', 'legacy'], default='hybrid')
    p.set_defaults(checkpoint=ROOT/'sz-fa/models/qwen3-forced-aligner/checkpoints')
    p.add_argument('--mfa-python', type=Path, default=ROOT/'sz-fa/models/mfa/bin/python')
    p.add_argument('--dictionary', type=Path, default=ROOT/'models/mfa-english/dictionary/english_us_arpa.dict')
    p.add_argument('--acoustic-model', type=Path, default=ROOT/'models/mfa-english/english_us_arpa.zip')
    p.add_argument('--mfa-jobs', type=int, default=8)
    p.add_argument('--mfa-timeout', type=int, default=1800)
    p.add_argument('--padding', type=float, default=0.35)
    args = p.parse_args()
    if args.fa_policy == 'hybrid':
        from hybrid_bridge import cli_run
        cli_run(args)
        return
    from repair import SentenceRepair
    for path in [args.mfa_python, args.dictionary, args.acoustic_model]:
        if not path.exists():
            p.error('Missing MFA dependency: '+str(path))
    if args.padding < 0 or args.mfa_jobs < 1:
        p.error('padding must be nonnegative; mfa-jobs must be positive')
    run(args, repair_factory=SentenceRepair)


if __name__ == '__main__':
    main()
