"""CLI for offline deterministic M4 mock runs and blind-pack export."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .blind import export_blind_pack
from .runner import MvpAgentRunConfig, render_report_markdown, run_mvp_agent, write_outputs
from .suite import build_suite


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='rooster_eval.mvp_agent')
    sub = parser.add_subparsers(dest='command', required=True)

    run_parser = sub.add_parser('run', help='run the M4 suite')
    run_parser.add_argument('--mode', choices=('mock', 'live'), default='mock')
    run_parser.add_argument('--model', default=None)
    run_parser.add_argument('--case-id', action='append', default=None)
    run_parser.add_argument('--output-dir', required=True)

    blind_parser = sub.add_parser(
        'blind-pack', help='export anonymized shuffled blind-judgment files')
    blind_parser.add_argument('--pack', required=True)
    blind_parser.add_argument('--map', required=True)
    blind_parser.add_argument('--seed', type=int, default=99)
    args = parser.parse_args(argv)

    if args.command == 'run':
        config = MvpAgentRunConfig(
            mode=args.mode, model=args.model,
            case_ids=(tuple(args.case_id) if args.case_id else None))
        bundle = run_mvp_agent(config)
        write_outputs(args.output_dir, bundle)
        sys.stdout.write(render_report_markdown(bundle['report']))
        summary = bundle['report']['summary']
        return 0 if summary['passed'] == summary['total_cases'] else 1
    if args.command == 'blind-pack':
        result = export_blind_pack(
            pack_path=Path(args.pack), map_path=Path(args.map),
            suite=build_suite(), seed=args.seed)
        sys.stdout.write(json.dumps(
            {'count': result['count'], 'pack_path': result['pack_path'],
             'map_path': result['map_path']}, ensure_ascii=False) + '\n')
        return 0
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
