"""Nhiem vu 16: ve bieu do tu ket qua thuc nghiem."""
import argparse
import csv
from pathlib import Path
from math import isfinite, nan

import matplotlib
matplotlib.use('Agg')  # Xuat PNG, khong can mo cua so do thi.
import matplotlib.pyplot as plt

METRICS = [
    ('success_rate', 'Success rate (%)', '01_success_rate.png'),
    ('mean_reward', 'Mean reward', '02_mean_reward.png'),
    ('mean_steps', 'Mean steps', '03_mean_steps.png'),
    ('mean_steps_successful', 'Mean steps (successful)', '04_mean_steps_successful.png'),
]


def read_csv(path):
    """Doc du lieu CSV do thuc_nghiem.py va phan_tich.py tao."""
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f'Empty CSV: {path}')
    return rows


def parse_metric(row, field):
    """Ty le thanh cong doi sang %. Gia tri khong co de trong (NaN)."""
    raw = row[field].strip()
    if not raw and field == 'mean_steps_successful':
        return nan
    value = float(raw)
    if not isfinite(value):
        raise ValueError(f'Invalid {field}: {raw}')
    if field == 'success_rate':
        if not 0 <= value <= 1:
            raise ValueError(f'Invalid success rate: {value}')
        value *= 100
    return value


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('Saved:', path)


def plot_by_slip(data, agents, labels, slips, output, prefix):
    """Moi chi so la mot bieu do duong rieng."""
    for field, ylabel, filename in METRICS:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        x = [s * 100 for s in slips]
        for agent in agents:
            y = [parse_metric(data[agent, s], field) for s in slips]
            ax.plot(x, y, marker='o', linewidth=2, label=labels[agent])
        ax.set_title(prefix + ylabel + ' vs. slip probability')
        ax.set_xlabel('Slip probability (%)')
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        if field == 'success_rate':
            ax.set_ylim(0, 105)
        if field == 'mean_steps_successful':
            ax.set_ylim(bottom=0)
            ax.text(0.01, 0.02, 'Missing points = no successful episodes',
                    transform=ax.transAxes, fontsize=8)
        ax.grid(axis='y', alpha=0.25)
        ax.legend()
        save_figure(fig, output / filename)


def plot_by_map(data, agents, labels, maps, slip, output, prefix):
    """Bieu do cot ghep, so sanh success rate tren tung map."""
    fig, ax = plt.subplots(figsize=(8, 4.8))
    width = 0.35
    x = list(range(len(maps)))
    for i, agent in enumerate(agents):
        y = [parse_metric(data[agent, m], 'success_rate') for m in maps]
        bars = ax.bar([v + (i - 0.5) * width for v in x], y,
                      width, label=labels[agent])
        for bar, value in zip(bars, y):
            ax.annotate(f'{value:.1f}%',
                        (bar.get_x() + bar.get_width()/2, value),
                        xytext=(0, 3), textcoords='offset points',
                        ha='center', fontsize=9)
    ax.set_title(prefix + f'Success rate by map (slip={slip:.0%})')
    ax.set_xlabel('Warehouse map')
    ax.set_ylabel('Success rate (%)')
    ax.set_xticks(x)
    ax.set_xticklabels(maps)
    ax.set_ylim(0, 112)
    ax.grid(axis='y', alpha=0.25)
    ax.legend()
    save_figure(fig, output / '05_success_by_map.png')


def main():
    parser = argparse.ArgumentParser(description='TV3 chart generator')
    parser.add_argument('--input', default='results/comparison_v1',
                        help='Folder containing summary.csv')
    parser.add_argument('--analysis', help='Folder containing by_map.csv')
    parser.add_argument('--output', help='New folder for PNG charts')
    parser.add_argument('--slip', type=float, default=0.2,
                        help='Slip for the by-map chart (default 0.2)')
    args = parser.parse_args()
    folder = Path(args.input)
    analysis = Path(args.analysis) if args.analysis else folder / 'analysis'
    output = Path(args.output) if args.output else folder / 'charts'
    try:
        rows = read_csv(folder / 'summary.csv')
        names = {r['agent'] for r in rows}
        if names == {'astar', 'value_iteration'}:
            agents = ['astar', 'value_iteration']
            labels = dict(astar='A* Replanning', value_iteration='Value Iteration')
            prefix = ''
        elif names == {'sample_1', 'sample_2'}:
            agents = ['sample_1', 'sample_2']
            labels = dict(sample_1='Sample 1', sample_2='Sample 2')
            prefix = 'SMOKE TEST - '
        else:
            raise ValueError(f'Unexpected agent labels: {names}')
        slips = sorted({float(r['slip']) for r in rows})
        if any(not 0 <= s <= 1 for s in slips):
            raise ValueError('Invalid slip values')
        data = {(r['agent'], float(r['slip'])): r for r in rows}
        expected = {(a, s) for a in agents for s in slips}
        if len(data) != len(rows) or set(data) != expected:
            raise ValueError('Missing or duplicate summary configurations')
        if args.slip not in slips:
            raise ValueError(f'No data at slip={args.slip:g}; available: {slips}')
        map_rows = [r for r in read_csv(analysis / 'by_map.csv')
                    if float(r['slip']) == args.slip]
        maps = sorted({r['map'] for r in map_rows})
        map_data = {(r['agent'], r['map']): r for r in map_rows}
        if not maps or len(map_data) != len(map_rows) or set(map_data) != {
                (a, m) for a in agents for m in maps}:
            raise ValueError('Missing or duplicate by-map configurations')
        # Kiem tra du lieu truoc khi tao file.
        for r in rows:
            for field, _, _ in METRICS:
                parse_metric(r, field)
        for r in map_rows:
            parse_metric(r, 'success_rate')
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            raise ValueError(f'Output must be an empty directory: {output}')
        output.mkdir(parents=True, exist_ok=True)
        plot_by_slip(data, agents, labels, slips, output, prefix)
        plot_by_map(map_data, agents, labels, maps, args.slip, output, prefix)
        print('Completed: 5 PNG charts (300 dpi)')
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
