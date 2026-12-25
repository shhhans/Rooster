"""CLI: ``python -m rooster_eval.understanding run --mode mock|live``.

Mock mode is fully deterministic with zero network and zero API key. Live
mode uses the repository's MiniMax OpenAI-compatible transport with
``MiniMax-M3.1-Flash`` and reads ``MINIMAX_API_KEY`` from the environment only.
"""
import argparse
import json
from pathlib import Path
import sys

from rooster_eval.ablation.provider import ProviderError

from .reports import render_markdown
from .runner import (DEFAULT_MAX_TURNS, UnderstandingRunConfig,
                     run_understanding)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='python -m rooster_eval.understanding',
        description='Understanding v2 evaluation suite (Eva A-F x T1-T7, '
                    'observe-only, batch per scenario)')
    sub = parser.add_subparsers(dest='command', required=True)
    run = sub.add_parser('run', help='run the 6-scenario / 42-question suite')
    run.add_argument('--mode', choices=('mock', 'live'), default='mock')
    run.add_argument('--model', default=None,
                     help='model id override (live default MiniMax-M3.1-Flash)')
    run.add_argument('--fixture-dir', default=None,
                     help='optional scenario fixture directory override')
    run.add_argument('--scenarios', default='all',
                     help='"all" or comma-separated scenario ids')
    run.add_argument('--max-turns', type=int, default=DEFAULT_MAX_TURNS,
                     help='max assistant turns per scenario session')
    run.add_argument('--output-dir', required=True,
                     help='directory for report.json / report.md / traces.jsonl')
    return parser


def _scenario_ids(value):
    if value is None or str(value).strip().lower() == 'all':
        return None
    ids = tuple(part.strip() for part in str(value).split(',') if part.strip())
    return ids or None


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command != 'run':
        return 2
    config = UnderstandingRunConfig(
        mode=args.mode,
        model=args.model,
        fixture_dir=args.fixture_dir,
        scenario_ids=_scenario_ids(args.scenarios),
        max_turns=args.max_turns,
    )
    try:
        bundle = run_understanding(config)
    except ProviderError as exc:
        print(f'error: {exc}', file=sys.stderr, flush=True)
        return 1
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = bundle['report']
    report_path = out_dir / 'report.json'
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
        encoding='utf-8', newline='\n')
    markdown_path = out_dir / 'report.md'
    markdown_path.write_text(render_markdown(report), encoding='utf-8',
                             newline='\n')
    trace_path = out_dir / 'traces.jsonl'
    with trace_path.open('w', encoding='utf-8', newline='\n') as handle:
        for record in bundle['records']:
            handle.write(json.dumps(record, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False) + '\n')
    summary = report['summary']
    print(f"mode={config.mode} provider={bundle['provider']} "
          f"model={bundle['model']}")
    print(f"questions={summary['total_questions']} passed={summary['passed']} "
          f"format_valid={summary['format_valid']} "
          f"answer_correct={summary['answer_correct']} "
          f"evidence_correct={summary['evidence_correct']} "
          f"attempts={summary['attempts_total']}")
    print(f'report: {report_path} (+ report.md)')
    print(f'traces: {trace_path}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
