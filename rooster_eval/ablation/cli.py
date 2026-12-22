"""Command-line entry: ``python -m rooster_eval.ablation {extract,run,export-panel-data}``.

``extract`` freezes the Eva 120 h scenario fixtures from the static backup
(read-only, SHA256-pinned); ``run`` executes the 3-arm ablation in
``--mode mock`` (deterministic, zero network) or ``--mode live`` (MiniMax
M3.1 Flash via ``MINIMAX_API_KEY``).

Issue #27: ``run`` streams every completed ``(scenario, arm, sample)`` unit
atomically to ``traces.jsonl`` (lock + flush + fsync), maintains a
``progress.json`` atomically, prints per-sample progress lines to stderr and
supports ``--resume`` (skip finished samples, re-run ``provider_error``
ones), ``--overwrite``, bounded ``--concurrency`` (default 3) and the
experiment fingerprint checks documented in the runner module. The final
``report.json`` / ``report.md`` are written only when ALL units finish;
there is deliberately no standalone ``report`` subcommand.

Issue #31: ``export-panel-data`` turns a finished ``traces.jsonl`` (any arms,
registry agnostic) plus the frozen fixtures into one sanitized, deterministic
``rooster-panel-v1`` JSON snapshot (ADR-0004) for the static physiology
panel -- read-only, never touching Layer 1 equations or Layer 2 gate rules,
and never embedding prompts, raw model outputs, API keys or local paths.
"""
import argparse
import json
import sys
from pathlib import Path

from .version import HARNESS_VERSION
from .arms import DEFAULT_MAX_ROUNDS
from .extractor import DEFAULT_SOURCE_SHA256, extract_fixtures
from .panel_export import export_panel_data, write_panel_data
from .provider import DEFAULT_ABLATION_MODEL
from .runner import DEFAULT_ARMS, DEFAULT_SAMPLES, RunConfig, run_ablation

DEFAULT_SCENARIO_DIR = Path(__file__).resolve().parent.parent / 'scenarios'
DEFAULT_CONCURRENCY = 3


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='python -m rooster_eval.ablation',
        description='Rooster offline ablation harness (Route 2 Slice 2A, Issue #23)')
    parser.add_argument('--version', action='version', version=HARNESS_VERSION)
    sub = parser.add_subparsers(dest='command', required=True)

    extract = sub.add_parser('extract', help='freeze Eva 120 h scenario fixtures (read-only)')
    extract.add_argument('--source-db', '--db', dest='source_db', required=True,
                         help='path to the source SQLite backup (opened read-only)')
    extract.add_argument('--expected-sha256', default=DEFAULT_SOURCE_SHA256,
                         help='required SHA256 of the source database')
    extract.add_argument('--output-dir', default=str(DEFAULT_SCENARIO_DIR))
    extract.add_argument('--user', default='Eva')
    extract.add_argument('--anchors-file', default=None,
                         help='optional JSON file with a list of anchor dicts '
                              '(default: the six canonical Eva frozen moments)')

    run = sub.add_parser('run', help='run the 3-arm ablation (streams traces + progress)')
    run.add_argument('--mode', choices=('mock', 'live'), default='mock')
    run.add_argument('--samples', type=int, default=DEFAULT_SAMPLES)
    run.add_argument('--arms', default=','.join(DEFAULT_ARMS),
                     help='comma-separated arm names (default: all three)')
    run.add_argument('--scenarios', default='all',
                     help='"all" or comma-separated scenario ids')
    run.add_argument('--max-rounds', type=int, default=DEFAULT_MAX_ROUNDS)
    run.add_argument('--model', default=None,
                     help='model id override (live default MiniMax-M3.1-Flash; mock default '
                          'mock-scheduler-deterministic-v1); part of the resume fingerprint')
    run.add_argument('--fixture-dir', default=str(DEFAULT_SCENARIO_DIR))
    run.add_argument('--output-dir', required=True)
    run.add_argument('--tail-trigger-minutes', type=float, default=30.0)
    # Issue #27 resilience flags
    run.add_argument('--resume', action='store_true',
                     help='continue an existing experiment: skip samples already completed '
                          'with a real model output, re-run samples whose latest record is '
                          'provider_error, appending new results to traces.jsonl')
    run.add_argument('--overwrite', action='store_true',
                     help='erase traces.jsonl/progress.json/report.json/report.md in the '
                          'output directory and start over (mutually exclusive with --resume)')
    run.add_argument('--skip-provider-errors', action='store_true',
                     help='with --resume: strictly skip ALL existing samples, including '
                          'provider_error ones')
    run.add_argument('--concurrency', type=int, default=DEFAULT_CONCURRENCY,
                     help='bounded workers over independent (scenario, arm, sample) units '
                          f'(default: {DEFAULT_CONCURRENCY}; 1 = strictly serial; >= 1)')
    run.add_argument('--allow-commit-mismatch', action='store_true',
                     help='with --resume: allow resuming traces written under a different '
                          'git commit (warns on stderr and records the mismatch in '
                          'report.json)')

    export = sub.add_parser(
        'export-panel-data',
        help='export a sanitized rooster-panel-v1 JSON snapshot (read-only, Issue #31)')
    export.add_argument('--traces', required=True,
                        help='path to an ablation traces.jsonl (read-only)')
    export.add_argument('--fixture-dir', default=str(DEFAULT_SCENARIO_DIR))
    export.add_argument('--output', required=True,
                        help='output JSON path (the snapshot itself never contains paths)')
    export.add_argument('--arms', default=None,
                        help='comma-separated arm filter (default: all arms in the traces)')
    export.add_argument('--samples', type=int, default=None,
                        help='number of leading samples to export (default: all)')
    export.add_argument('--scenarios', default='all',
                        help='"all" or comma-separated scenario ids')
    export.add_argument('--no-tail', action='store_true',
                        help='skip the +120 h .. +144 h Recovery Tail extension')
    export.add_argument('--indent', action='store_true', help='pretty-print the JSON')
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == 'extract':
        anchors = None
        if args.anchors_file:
            anchors = json.loads(Path(args.anchors_file).read_text(encoding='utf-8'))
        paths = extract_fixtures(args.source_db, output_dir=args.output_dir,
                                 expected_sha256=args.expected_sha256, user_id=args.user,
                                 anchors=anchors)
        for path in paths:
            print(f'wrote {path}')
        return 0

    if args.command == 'export-panel-data':
        scenario_ids = None if args.scenarios == 'all' else \
            tuple(part.strip() for part in args.scenarios.split(',') if part.strip())
        arm_filter = None if not args.arms else \
            tuple(part.strip() for part in args.arms.split(',') if part.strip())
        payload = export_panel_data(args.traces, fixture_dir=args.fixture_dir,
                                    scenario_ids=scenario_ids, arms=arm_filter,
                                    samples=(None if args.samples is None
                                             else list(range(args.samples))),
                                    include_tail=not args.no_tail)
        path = write_panel_data(payload, args.output, indent=args.indent)
        runs = sum(len(sample_list) for scenario in payload['scenarios']
                   for sample_list in scenario['runs'].values())
        grid = payload['grid']
        print(f"schema={payload['schema_version']} scenarios={len(payload['scenarios'])} "
              f"runs={runs} grids={len(payload['grids'])}")
        print(f"grid: {grid['point_count_core']} core points + "
              f"{grid['point_count_full'] - grid['point_count_core']} tail points "
              f"at {grid['step_minutes']} min steps")
        print(f'wrote {path} ({path.stat().st_size / 1024.0:.0f} KiB)')
        return 0

    scenario_ids = None if args.scenarios == 'all' else \
        tuple(part.strip() for part in args.scenarios.split(',') if part.strip())
    config = RunConfig(mode=args.mode, arms=tuple(part.strip() for part in args.arms.split(',')
                                                  if part.strip()),
                       samples=args.samples, max_rounds=args.max_rounds, model=args.model,
                       fixture_dir=args.fixture_dir, scenario_ids=scenario_ids,
                       tail_trigger_minutes=args.tail_trigger_minutes,
                       output_dir=args.output_dir, resume=args.resume,
                       overwrite=args.overwrite,
                       skip_provider_errors=args.skip_provider_errors,
                       concurrency=args.concurrency,
                       allow_commit_mismatch=args.allow_commit_mismatch)
    bundle = run_ablation(config)
    report = bundle['report']
    outputs = bundle['output']
    print(f"mode={config.mode} provider={bundle['provider']} model={bundle['model']}")
    summary = f"scenarios={len(bundle['scenarios'])} runs={len(bundle['records'])}"
    if bundle.get('resumed'):
        summary += f" (resumed; total_trace_lines={bundle['total_trace_lines']})"
    print(summary)
    for arm, row in report['views']['gate_raw_pass_rate'].items():
        print(f"gate raw pass rate {arm}: {row['passed']}/{row['total']}")
    subset = report['views']['common_valid_subset']
    print(f"common valid subset n={subset['n']}")
    print(f"traces: {outputs['trace_path']}")
    print(f"report: {outputs['report_path']} (+ report.md)")
    return 0


if __name__ == '__main__':
    sys.exit(main())
