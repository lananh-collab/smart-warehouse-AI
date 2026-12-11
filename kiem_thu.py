
import argparse
import unittest
from collections import deque
from pathlib import Path
from statistics import mean

from core.environment import ACTIONS, MAPS, Warehouse, parse_grid
from core.runner import load_agent, run_episode, evaluate


def bfs_distance(grid, start, goal):
    """So buoc ngan nhat, moi buoc co chi phi bang nhau."""
    queue = deque([(start, 0)])
    visited = {start}
    while queue:
        (r, c), distance = queue.popleft()
        if (r, c) == goal:
            return distance
        for dr, dc in [(-1, 0), (0, 1), (1, 0), (0, -1)]:
            nr, nc = r + dr, c + dc
            pos = (nr, nc)
            if (0 <= nr < len(grid) and 0 <= nc < len(grid[0])
                    and grid[nr][nc] != '#' and pos not in visited):
                visited.add(pos)
                queue.append((pos, distance + 1))
    raise ValueError('No path between start and goal')


class AgentTests(unittest.TestCase):
    agent_path = Path(__file__).with_name('agent.py')
    check_astar = False

    @classmethod
    def setUpClass(cls):
        # Nap class Agent mot lan; runner tao doi tuong moi moi episode.
        cls.Agent = load_agent(cls.agent_path)

    def test_agent_protocol(self):
        # TC01-TC03: khoi tao, reset, act.
        for name in MAPS:
            with self.subTest(map=name):
                agent = self.Agent()
                env = Warehouse(name)
                obs = env.reset()
                agent.reset(obs)
                self.assertIn(agent.act(obs), ACTIONS)

    def test_trajectory(self):
        # TC04-TC10: kiem tra lich su tren 3 map, 2 muc slip.
        for name, grid in MAPS.items():
            start, pickup, goal = parse_grid(grid)
            for slip in (0.0, 0.2):
                with self.subTest(map=name, slip=slip):
                    result = run_episode(self.Agent, map_name=name,
                                         seed=0, slip_probability=slip,
                                         capture=True)
                    trace = result['trajectory']
                    self.assertTrue(1 <= result['steps'] <= 100)
                    self.assertEqual(len(trace), result['steps'] + 1)
                    self.assertEqual(tuple(trace[0]['position']), start)
                    self.assertFalse(trace[0]['carrying'])
                    self.assertIsNone(trace[0]['action'])
                    self.assertFalse(trace[0]['success'])

                    for prev, curr in zip(trace, trace[1:]):
                        r, c = curr['position']
                        pr, pc = prev['position']
                        self.assertIn(curr['action'], ACTIONS)
                        self.assertTrue(0 <= r < len(grid))
                        self.assertTrue(0 <= c < len(grid[0]))
                        self.assertNotEqual(grid[r][c], '#')
                        self.assertLessEqual(abs(r-pr) + abs(c-pc), 1)
                        expected_cargo = prev['carrying'] or (r, c) == pickup
                        self.assertEqual(curr['carrying'], expected_cargo)
                        expected_success = curr['carrying'] and (r, c) == goal
                        self.assertEqual(curr['success'], expected_success)

                    self.assertFalse(any(s['success'] for s in trace[:-1]))
                    self.assertEqual(result['success'], trace[-1]['success'])
                    if not result['success']:
                        self.assertEqual(result['steps'], 100)

    def test_delivery_without_slip(self):
        # TC11: giao hang khi khong co truot.
        for name in MAPS:
            with self.subTest(map=name):
                result = run_episode(self.Agent, map_name=name, seed=0,
                                     slip_probability=0)
                self.assertTrue(result['success'], 'Robot did not deliver')

    def test_astar_optimality(self):
        # TC12: chi kiem tra A* co chi phi moi buoc bang nhau.
        if not self.check_astar:
            self.skipTest('Enable --astar for shortest-path test')
        for name, grid in MAPS.items():
            with self.subTest(map=name):
                start, pickup, goal = parse_grid(grid)
                shortest = (bfs_distance(grid, start, pickup)
                            + bfs_distance(grid, pickup, goal))
                result = run_episode(self.Agent, map_name=name, seed=0,
                                     slip_probability=0)
                self.assertTrue(result['success'], 'Robot did not deliver')
                self.assertEqual(result['steps'], shortest)

    def test_reproducibility(self):
        # TC14: danh cho Agent co cach chon hanh dong xac dinh.
        for name in MAPS:
            with self.subTest(map=name):
                settings = dict(map_name=name, seed=123, slip_probability=0.2,
                                capture=True)
                first = run_episode(self.Agent, **settings)
                second = run_episode(self.Agent, **settings)
                self.assertEqual(first, second)

    def test_stochastic_and_metrics(self):
        # TC13, TC15: chay 30 episode va kiem tra 4 chi so.
        maps = list(MAPS)
        seeds = list(range(10))
        report = evaluate(self.Agent, maps=maps, seeds=seeds,
                          slip_probability=0.2)
        results = report['results']
        self.assertEqual(report['episodes'], len(maps) * len(seeds))
        self.assertEqual(len(results), report['episodes'])
        self.assertEqual(report['maps'], maps)
        self.assertAlmostEqual(report['slip_probability'], 0.2)
        self.assertCountEqual([(r['map'], r['seed']) for r in results],
                              [(m, s) for m in maps for s in seeds])
        for r in results:
            self.assertIsInstance(r['success'], bool)
            self.assertTrue(1 <= r['steps'] <= 100)
            if not r['success']:
                self.assertEqual(r['steps'], 100)

        n = len(results)
        successful_steps = [r['steps'] for r in results if r['success']]
        self.assertAlmostEqual(report['success_rate'],
                               round(len(successful_steps) / n, 4))
        self.assertAlmostEqual(report['mean_reward'],
                               round(mean(r['total_reward'] for r in results), 3))
        self.assertAlmostEqual(report['mean_steps'],
                               round(mean(r['steps'] for r in results), 2))
        if successful_steps:
            self.assertAlmostEqual(report['mean_steps_successful'],
                                   round(mean(successful_steps), 2))
        else:
            self.assertIsNone(report['mean_steps_successful'])
        # Khong ap dat nguong success 100% khi co truot.
        print('\nMetrics:', {k: report[k] for k in (
            'episodes', 'success_rate', 'mean_reward', 'mean_steps',
            'mean_steps_successful')}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='TV3 Agent tests')
    parser.add_argument('--agent', default=str(AgentTests.agent_path),
                        help='Path to trusted agent.py')
    parser.add_argument('--astar', action='store_true',
                        help='Enable shortest-path test for A* only')
    args = parser.parse_args()
    AgentTests.agent_path = args.agent
    AgentTests.check_astar = args.astar
    unittest.main(argv=[__file__], verbosity=2)
