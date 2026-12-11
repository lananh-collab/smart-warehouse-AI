"""TV3 - Nhiem vu 15B: phan tich hanh vi tung episode (Python 3.9+)."""
import argparse
import json
from pathlib import Path
from collections import Counter

from core.environment import MAPS
from core.runner import load_agent, run_episode


def analyze_episode(result):
    trace = result['trajectory']

    # 1. Lay danh sach vi tri va hanh dong.
    positions = [tuple(step['position']) for step in trace]
    actions = [step['action'] for step in trace if step['action'] is not None]

    # 2. Dem so buoc dung yen (co the do slip, khong nhat thiet loi Agent).
    stationary_steps = 0
    for prev, curr in zip(positions, positions[1:]):
        if prev == curr:
            stationary_steps += 1

    # 3. Dem hanh vi A -> B -> A (khong tu dong ket luan co loi).
    oscillations = 0
    for i in range(2, len(positions)):
        if (positions[i] == positions[i - 2]
                and positions[i] != positions[i - 1]):
            oscillations += 1

    # 4. Xac dinh thoi diem nhan hang.
    pickup_step = None
    for i, step in enumerate(trace):
        if step['carrying']:
            pickup_step = i
            break

    # 5. Thong ke vi tri va hanh dong da yeu cau (khong phai huong thuc te).
    position_counts = Counter(positions)
    action_counts = Counter(actions)
    steps = result['steps']
    stationary_rate = stationary_steps / steps if steps > 0 else 0

    # 6. Phan loai trang thai ket thuc.
    if result['success']:
        status = 'DELIVERED'
    elif pickup_step is None:
        status = 'FAILED_BEFORE_PICKUP'
    else:
        status = 'FAILED_AFTER_PICKUP'

    # 7. Tong hop ket qua.
    analysis = {
        'map': result['map'],
        'seed': result['seed'],
        'success': result['success'],
        'status': status,
        'steps': steps,
        'total_reward': result['total_reward'],
        'pickup_step': pickup_step,
        'final_position': positions[-1],
        'stationary_steps': stationary_steps,
        'stationary_rate': round(stationary_rate, 4),
        'oscillations': oscillations,
        'unique_positions': len(position_counts),
        'most_visited_positions': position_counts.most_common(5),
        'action_counts': dict(action_counts)
    }
    return analysis


def main():
    parser = argparse.ArgumentParser(description='TV3 episode behavior analysis')
    parser.add_argument('--agent', default='agent.py')
    parser.add_argument('--map', choices=list(MAPS), default='warehouse_a')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--slip', type=float, default=0.2)
    parser.add_argument('--output', default='results/failure_analysis.json')
    args = parser.parse_args()

    if not 0 <= args.slip <= 1:
        parser.error('--slip must be between 0 and 1')
    output = Path(args.output)
    if output.exists():
        parser.error('Output file already exists')
    if not Path(args.agent).is_file():
        parser.error(f'Agent not found: {args.agent}')

    # Nap Agent tin cay va chay lai episode voi capture=True.
    Agent = load_agent(args.agent)
    result = run_episode(Agent, map_name=args.map, seed=args.seed,
                         slip_probability=args.slip, max_steps=100, capture=True)
    analysis = analyze_episode(result)
    analysis['agent_path'] = str(Path(args.agent).resolve())
    analysis['slip'] = args.slip
    print(json.dumps(analysis, ensure_ascii=False, indent=2))

    # Luu ca phan tong hop va lich su di chuyen.
    output.parent.mkdir(parents=True, exist_ok=True)
    data = {'analysis': analysis, 'trajectory': result['trajectory']}
    with output.open('x', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print('Saved to:', output)


if __name__ == '__main__':
    main()
