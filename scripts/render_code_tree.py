"""Render the actual source tree into README without scanning running job output."""
import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
START = '<!-- CODE_TREE_START -->'
END = '<!-- CODE_TREE_END -->'
EXCLUDED = {'.git', '__pycache__', '.pytest_cache', '.mypy_cache', '.venv', 'venv'}
OPAQUE = {'checkpoints', 'checkpoint'}
NOTES = {
    'config': '上游流水线、环境、资源与数据集配置',
    'pipeline/audio_pipeline': '上游完整调度与执行实现',
    'stages': '上游各阶段入口',
    'models': '模型 adapter、原生依赖与 MFA 资源',
    'vendor': '上游与 Qwen 的第三方源码',
    'sz-fa': 'speech 组织与当前 MFA-first FA',
    'sz-fa/src/run_hybrid_fa.py': '共享 MFA-first runner（保留原实现）',
    'sz-fa/src/hybrid_policy.py': '语言子段与 20 ms / 90% 边界约束',
    'sz-fa/src/complex_handling': '共享模块的导入依赖；当前 FA 不执行旧 shadow 路径',
    'sz-fa/src/qwen3-fa/process.py': 'baseline 使用的校验、审计与兼容函数',
    'new-temp': '现有任务入口与产物；不递归扫描运行目录',
    'new-temp/run_original_recordings_fa.py': 'baseline launcher 导入 inventory / SOURCES，保持原样',
}


def render(root=ROOT):
    lines = [root.name + '/']

    def walk(directory, prefix=''):
        entries = sorted((p for p in directory.iterdir() if p.name not in EXCLUDED),
                         key=lambda p: (not p.is_dir(), p.name))
        for index, path in enumerate(entries):
            last = index == len(entries) - 1
            relative = path.relative_to(root).as_posix()
            label = path.name
            descend = path.is_dir() and not path.is_symlink()
            if path.is_symlink():
                label += ' -> ' + str(path.readlink())
            elif descend:
                label += '/'
            note = NOTES.get(relative)
            if descend and (path.name in OPAQUE or directory == root/'new-temp'):
                descend = False
                note = note or '资源或运行产物，内容不展开'
            if note:
                label += '  # ' + note
            lines.append(prefix + ('└── ' if last else '├── ') + label)
            if descend:
                walk(path, prefix + ('    ' if last else '│   '))

    walk(root)
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Check README without writing it')
    args = parser.parse_args()
    readme = ROOT/'README.md'
    original = readme.read_text()
    before, remainder = original.split(START, 1)
    _, after = remainder.split(END, 1)
    updated = before + START + '\n\n```text\n' + render() + '\n```\n\n' + END + after
    if args.check:
        if updated != original:
            parser.exit(1, 'README code tree is stale; run scripts/render_code_tree.py\n')
        print('README code tree matches the filesystem.')
    else:
        readme.write_text(updated)
        print('README code tree updated.')


if __name__ == '__main__':
    main()
