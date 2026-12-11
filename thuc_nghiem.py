
import argparse
import csv
import hashlib
import json
from pathlib import Path

from core.environment import MAPS
from core.runner import load_agent, evaluate

ROOT = Path(__file__).resolve().parent
METRICS = ('episodes', 'success_rate', 'mean_reward',
           'mean_steps', 'mean_steps_successful')


def save_json(path, data):
    """Luu bao cao JSON, bao gom ket qua tung episode."""
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                    encoding='utf8')


def save_csv(path, rows, fields):
    """Luu bang CSV; UTF-8 BOM de Excel doc thuan tien."""
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_experiments(agents, slips, seeds, output, mode):
    """Chay cung ban do, seed, slip va gioi han buoc cho hai Agent."""
    summary = []
    details = []
    maps = list(MAPS)
    max_steps = 100
    for name, path in agents.items():
        # Chi nap code Python tin cay. Moi episode runner tao Agent moi.
        source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        agent_cls = load_agent(path)
        for slip in slips:
            print(f'Running {name} | slip={slip:g} ...', flush=True)
            report = evaluate(agent_cls, maps=maps, seeds=seeds,
                              slip_probability=slip, max_steps=max_steps)

            # Luu du lieu goc va thong tin de tai lap.
            report.update({'agent_label': name, 'agent_path': str(path),
                           'agent_sha256': source_hash, 'mode': mode,
                           'seeds': seeds, 'max_steps': max_steps})
            save_json(output / f'{name}_slip_{slip}.json', report)

            # Mot dong tong hop cho moi Agent va muc slip.
            row = {'agent': name, 'slip': slip}
            row.update({key: report[key] for key in METRICS})
            summary.append(row)

            # Mot dong chi tiet cho moi episode.
            for episode in report['results']:
                details.append({'agent': name, 'slip': slip,
                                'map': episode['map'], 'seed': episode['seed'],
                                'success': episode['success'],
                                'steps': episode['steps'],
                                'total_reward': episode['total_reward']})
            print(f"  {report['episodes']} episodes | "
                  f"success={report['success_rate']*100:.2f}% | "
                  f"reward={report['mean_reward']:.3f} | "
                  f"steps={report['mean_steps']:.2f} | "
                  f"successful_steps={report['mean_steps_successful']}")

    save_csv(output / 'summary.csv', summary, ['agent', 'slip', *METRICS])
    save_csv(output / 'episodes.csv', details,
             ['agent', 'slip', 'map', 'seed', 'success', 'steps', 'total_reward'])
    print(f'Completed: {len(details)} episodes, {len(summary)} configurations')
    print(f'Saved results in: {output}')

    # Hai dau vao Agent mau giong nhau phai cho cung ket qua.
    if mode == 'smoke':
        labels = list(agents)
        first = [{k: v for k, v in r.items() if k != 'agent'}
                 for r in details if r['agent'] == labels[0]]
        second = [{k: v for k, v in r.items() if k != 'agent'}
                  for r in details if r['agent'] == labels[1]]
        if first != second:
            raise RuntimeError('Smoke test failed: episode results differ')
        print('Smoke test PASS: identical episode results for both sample inputs.')


def main():
    parser = argparse.ArgumentParser(description='TV3 experiment runner')
    parser.add_argument('--smoke', action='store_true',
                        help='Test the tool using the original agent.py twice')
    parser.add_argument('--baseline', help='Path to A* agent.py')
    parser.add_argument('--improved', help='Path to Value Iteration agent.py')
    parser.add_argument('--seeds', type=int, default=10,
                        help='Number of seeds per map (0 to N-1)')
    parser.add_argument('--slips', type=float, nargs='+',
                        default=[0.0, 0.1, 0.2, 0.3, 0.4])
    parser.add_argument('--output', help='Directory for JSON and CSV results')
    args = parser.parse_args()

    if args.seeds < 1:
        parser.error('--seeds must be >= 1')
    if any(not 0 <= p <= 1 for p in args.slips):
        parser.error('--slips values must be between 0 and 1')
    if len(set(args.slips)) != len(args.slips):
        parser.error('--slips must not contain duplicate values')

    if args.smoke:
        if args.baseline or args.improved:
            parser.error('--smoke cannot be combined with Agent paths')
        agents = {'sample_1': ROOT / 'agent.py', 'sample_2': ROOT / 'agent.py'}
        mode = 'smoke'
    else:
        if not args.baseline or not args.improved:
            parser.error('Provide both --baseline and --improved, or use --smoke')
        agents = {'astar': Path(args.baseline).expanduser().resolve(),
                  'value_iteration': Path(args.improved).expanduser().resolve()}
        if agents['astar'] == agents['value_iteration']:
            parser.error('Use distinct Agent paths for comparison')
        mode = 'comparison'
        if args.seeds < 10 or 0.2 not in args.slips:
            print('NOTE: exploratory run; official configuration needs >=10 seeds and slip=0.2')

    for path in agents.values():
        if not path.is_file():
            parser.error(f'Agent not found: {path}')

    output = (Path(args.output).expanduser().resolve() if args.output else
              ROOT / 'results' / mode)
    # Khong ghi de ket qua cu. Chon thu muc moi de chay lai.
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error(f'Output must be an empty directory: {output}')
    output.mkdir(parents=True, exist_ok=True)
    if mode == 'smoke':
        print('SMOKE TEST ONLY - not an A* versus Value Iteration comparison.')
    run_experiments(agents, args.slips, list(range(args.seeds)), output, mode)


if __name__ == '__main__':
    main()
