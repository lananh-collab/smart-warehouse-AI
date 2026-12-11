"""TV3 - Nhiem vu 15A: phan tich ket qua thuc nghiem (Python 3.9+)."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean
from math import isfinite

METRICS = ('episodes', 'success_rate', 'mean_reward',
           'mean_steps', 'mean_steps_successful')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def save_csv(path, rows, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_episode(row):
    # CSV luu chuoi; khong dung bool('False') vi ket qua la True.
    success = row['success'].strip().lower()
    if success not in ('true', 'false'):
        raise ValueError(f'Invalid success: {success}')
    episode = dict(agent=row['agent'], slip=float(row['slip']),
                   map=row['map'], seed=int(row['seed']),
                   success=(success == 'true'), steps=int(row['steps']),
                   total_reward=float(row['total_reward']))
    if (not 0 <= episode['slip'] <= 1 or not 1 <= episode['steps'] <= 100
            or not isfinite(episode['total_reward'])):
        raise ValueError(f'Invalid episode: {episode}')
    return episode


def calculate_metrics(episodes):
    successful_steps = [r['steps'] for r in episodes if r['success']]
    return dict(episodes=len(episodes),
                success_rate=round(len(successful_steps) / len(episodes), 4),
                mean_reward=round(mean(r['total_reward'] for r in episodes), 3),
                mean_steps=round(mean(r['steps'] for r in episodes), 2),
                mean_steps_successful=round(mean(successful_steps), 2)
                if successful_steps else None)


def analyze(folder, output):
    summary = read_csv(folder / 'summary.csv')
    episodes = [parse_episode(r) for r in read_csv(folder / 'episodes.csv')]
    if not summary or not episodes:
        raise ValueError('Input CSV files must contain data')

    # Nhom du lieu theo agent, slip va theo tung map.
    by_config = defaultdict(list)
    by_map = defaultdict(list)
    seen = set()
    for r in episodes:
        key = (r['agent'], r['slip'], r['map'], r['seed'])
        if key in seen:
            raise ValueError(f'Duplicate episode: {key}')
        seen.add(key)
        by_config[key[:2]].append(r)
        by_map[key[:3]].append(r)

    # Doi chieu summary.csv voi so lieu tinh lai tu episodes.csv.
    checked = set()
    metrics = {}
    for row in summary:
        key = (row['agent'], float(row['slip']))
        if key in checked or key not in by_config:
            raise ValueError(f'Invalid summary configuration: {key}')
        checked.add(key)
        actual = calculate_metrics(by_config[key])
        for field in METRICS:
            expected = (None if row[field] == '' else
                        int(row[field]) if field == 'episodes' else float(row[field]))
            if actual[field] != expected:
                raise ValueError(f'Metric mismatch {key}: {field}, '
                                 f'CSV={expected}, calculated={actual[field]}')
        metrics[key] = actual
    if checked != set(by_config):
        raise ValueError('Summary does not cover all episode configurations')
    labels = sorted({key[0] for key in by_config})
    if set(labels) == {'astar', 'value_iteration'}:
        first, second = 'astar', 'value_iteration'
        mode = 'comparison'
    elif set(labels) == {'sample_1', 'sample_2'}:
        first, second = 'sample_1', 'sample_2'
        mode = 'smoke'
    else:
        raise ValueError(f'Unexpected agent labels: {labels}')

    # Chi so sanh khi hai Agent dung cung slip, map va seed.
    slips = sorted({key[1] for key in by_config})
    comparison = []
    for slip in slips:
        akey, bkey = (first, slip), (second, slip)
        if akey not in by_config or bkey not in by_config:
            raise ValueError(f'Missing paired configuration at slip={slip}')
        pairs = lambda key: {(r['map'], r['seed']) for r in by_config[key]}
        if pairs(akey) != pairs(bkey):
            raise ValueError(f'Map/seed sets differ at slip={slip}')
        a, b = metrics[akey], metrics[bkey]
        row = dict(slip=slip, baseline=first, improved=second)
        for field in METRICS[1:]:
            row['baseline_' + field] = a[field]
            row['improved_' + field] = b[field]
            delta = None if a[field] is None or b[field] is None else b[field] - a[field]
            row['delta_' + field] = None if delta is None else round(delta, 4)
        # Ty le thanh cong chenh lech theo diem phan tram.
        row['delta_success_pp'] = round(row['delta_success_rate'] * 100, 2)
        comparison.append(row)

    map_rows = [dict(agent=k[0], slip=k[1], map=k[2], **calculate_metrics(v))
                for k, v in sorted(by_map.items())]
    failures = sorted((r for r in episodes if not r['success']),
                      key=lambda r: (r['agent'], r['slip'], r['map'], r['seed']))
    # Neu khong co that bai, chon episode thanh cong nhieu buoc nhat
    # theo moi cau hinh lam ung vien phan tich hanh vi chua toi uu.
    slow = []
    for key, group in sorted(by_config.items()):
        successful = [r for r in group if r['success']]
        if successful:
            slow.append(max(successful, key=lambda r: r['steps']))

    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f'Output must be an empty directory: {output}')
    output.mkdir(parents=True, exist_ok=True)
    fields = ['agent', 'slip', 'map', 'seed', 'success', 'steps', 'total_reward']
    save_csv(output / 'by_map.csv', map_rows, ['agent', 'slip', 'map', *METRICS])
    save_csv(output / 'comparison.csv', comparison, list(comparison[0]))
    save_csv(output / 'failures.csv', failures, fields)
    save_csv(output / 'slow_successes.csv', slow, fields)

    if mode == 'smoke':
        print('SMOKE DATA ONLY - not an A* versus Value Iteration comparison.')
    print(f'Validation PASS: {len(episodes)} episodes, {len(checked)} configurations')
    print(f'Failed episodes: {len(failures)}')
    print('Delta = improved - baseline; success_pp is percentage points.')
    for row in comparison:
        print(f"slip={row['slip']:g}: delta_success={row['delta_success_pp']:+.2f} pp, "
              f"delta_reward={row['delta_mean_reward']:+.3f}, "
              f"delta_steps={row['delta_mean_steps']:+.2f}")
    print(f'Saved analysis to: {output}')


def main():
    parser = argparse.ArgumentParser(description='TV3 experiment data analysis')
    parser.add_argument('--input', default='results/smoke_full',
                        help='Folder containing summary.csv and episodes.csv')
    parser.add_argument('--output', help='New folder for analysis CSV files')
    args = parser.parse_args()
    folder = Path(args.input)
    output = Path(args.output) if args.output else folder / 'analysis'
    try:
        analyze(folder, output)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
