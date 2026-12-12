"""SMART WAREHOUSE AI CHALLENGE — STUDENT SUBMISSION

Submit this file only. You may use ANY AI algorithm or combination of algorithms.
Do not change the public class and method names below.

Interface:
    agent = Agent()
    agent.reset(obs)          # called at the beginning of EVERY evaluation episode
    action = agent.act(obs)   # called each turn; must return one of ACTIONS

Actions: 'UP', 'RIGHT', 'DOWN', 'LEFT'. Standard library is sufficient.
Do not alter core/ or use unknown future random outcomes or evaluation seeds.

Observation keys (documented by core/environment.py):
  grid, position, carrying, pickup, goal, step, steps_remaining,
  slip_probability, rewards, actions, map_name

IMPORTANT: Evaluation creates a NEW Agent for each episode. If you need training,
perform it inside your agent (e.g. in __init__/reset) using permitted information,
without inspecting future random draws or altering evaluation environments.
"""

ACTIONS = ('UP', 'RIGHT', 'DOWN', 'LEFT')
DELTAS = {'UP': (-1, 0), 'RIGHT': (0, 1), 'DOWN': (1, 0), 'LEFT': (0, -1)}
LEFT_OF = {'UP': 'LEFT', 'RIGHT': 'UP', 'DOWN': 'RIGHT', 'LEFT': 'DOWN'}
RIGHT_OF = {'UP': 'RIGHT', 'RIGHT': 'DOWN', 'DOWN': 'LEFT', 'LEFT': 'UP'}

GAMMA = 1.0

class Agent:
    """Replace the placeholder logic with your team's chosen AI solution."""

    def __init__(self):
        self.gamma = GAMMA
        self.grid = ()
        self.height = 0
        self.width = 0
        self.pickup = None
        self.goal = None
        self.rewards = {}
        self.slip = 0.0
        self.states = []
        self.transitions = {}
        self.policies = [{}]
        self.horizon = 0
        
    def reset(self, obs):
        """Initialize the agent for a new episode (obs: dict)."""
        self.grid = tuple(obs['grid'])
        self.height = len(self.grid)
        self.width = len(self.grid[0])
        self.pickup = tuple(obs['pickup'])
        self.goal = tuple(obs['goal'])
        self.slip = float(obs['slip_probability'])
        self.rewards = dict(obs['rewards'])
        self.last_observation = obs

        self.states = [
            (r, c, carrying)
            for r in range(self.height)
            for c in range(self.width)
            if self.grid[r][c] != '#'
            for carrying in (False, True)
        ]

        self.transitions = {}
        self._build_transitions()

        self.horizon = max(1, int(obs['steps_remaining']))
        self.policies = self._compute_policies(self.horizon)

    def act(self, obs):
        """Choose the next action based on the CURRENT observation.

        Return exactly one of: UP, RIGHT, DOWN, LEFT.
        The environment will apply the slip probability automatically.
        """
        state = (int(obs['position'][0]), int(obs['position'][1]),
                 bool(obs['carrying']))
        remaining = int(obs.get('steps_remaining', self.horizon))
        remaining = max(1, min(remaining, len(self.policies) - 1))
        action = self.policies[remaining].get(state)
        if action is None:
            action = self._greedy_action(state)
        return action
    
    def _is_terminal(self, state):
        return bool(state[2]) and (state[0], state[1]) == self.goal

    def _move(self, state, direction):
        """One real movement direction -> (next_state, reward, terminal)."""
        r, c, carrying = state
        dr, dc = DELTAS[direction]
        nr, nc = r + dr, c + dc

        hit_wall = (nr < 0 or nr >= self.height or nc < 0 or nc >= self.width
                    or self.grid[nr][nc] == '#')
        if hit_wall:
            nr, nc = r, c

        new_carrying = carrying or (nr, nc) == self.pickup
        next_state = (nr, nc, new_carrying)

        target_before = self.goal if carrying else self.pickup
        target_after = self.goal if new_carrying else self.pickup
        before = abs(r - target_before[0]) + abs(c - target_before[1])
        after = abs(nr - target_after[0]) + abs(nc - target_after[1])

        reward = self.rewards['step']
        if hit_wall:
            reward += self.rewards['collision']
        if not carrying and new_carrying:
            reward += self.rewards['pickup']
        terminal = self._is_terminal(next_state)
        if terminal:
            reward += self.rewards['delivery']
        if new_carrying == carrying:  # no shaping on the pickup step
            reward += self.rewards['shaping_weight'] * (before - after)

        return next_state, reward, terminal

    def _outcomes(self, state, action):
        """Merged outcomes: list of (probability, next_state, reward, terminal)."""
        if self._is_terminal(state):
            return [(1.0, state, 0.0, True)]

        p = self.slip
        merged = {}
        for direction, prob in ((action, 1.0 - p),
                                (LEFT_OF[action], p / 2.0),
                                (RIGHT_OF[action], p / 2.0)):
            if prob <= 0.0:
                continue
            ns, reward, terminal = self._move(state, direction)
            key = (ns, reward, terminal)
            merged[key] = merged.get(key, 0.0) + prob

        return [(prob, ns, reward, terminal)
                for (ns, reward, terminal), prob in merged.items()]

    def _build_transitions(self):
        for state in self.states:
            for action in ACTIONS:
                self.transitions[(state, action)] = self._outcomes(state, action)

    def _q_value(self, state, action, values):
        total = 0.0
        for prob, ns, reward, terminal in self.transitions[(state, action)]:
            future = 0.0 if terminal else values.get(ns, 0.0)
            total += prob * (reward + self.gamma * future)
        return total

    def _compute_policies(self, horizon):
        """policies[k][state] = best action when k steps remain."""
        values = {s: 0.0 for s in self.states}  # V_0 = 0
        policies = [{}]

        for _ in range(1, horizon + 1):
            new_values = {}
            policy = {}
            for state in self.states:
                if self._is_terminal(state):
                    new_values[state] = 0.0
                    continue
                best_action, best_value = ACTIONS[0], float('-inf')
                for action in ACTIONS:
                    q = self._q_value(state, action, values)
                    if q > best_value + 1e-12:
                        best_value, best_action = q, action
                new_values[state] = best_value
                policy[state] = best_action
            values = new_values
            policies.append(policy)

        return policies

    def _greedy_action(self, state):
        """Fallback for a state that is not in the table."""
        target = self.goal if state[2] else self.pickup
        dr, dc = target[0] - state[0], target[1] - state[1]
        if abs(dr) >= abs(dc) and dr != 0:
            return 'DOWN' if dr > 0 else 'UP'
        if dc != 0:
            return 'RIGHT' if dc > 0 else 'LEFT'
        return 'UP'

    def value_iteration_convergence(self, gamma=0.95, theta=1e-6, max_iterations=10000):
            """Optional infinite-horizon comparison; run after reset().
    
            Returns (values, policy, info). Requires 0 <= gamma < 1. This does not
            replace the finite-horizon policy used by act() and does not model
            the environment's step limit. info['converged'] states whether the
            stopping condition was met before the iteration limit.
            """
            if not self.transitions:
                raise RuntimeError('Call reset(obs) before value iteration.')
            if not 0 <= gamma < 1:
                raise ValueError('Infinite-horizon iteration requires 0 <= gamma < 1.')
            if theta <= 0 or max_iterations < 1:
                raise ValueError('theta and max_iterations must be positive.')
    
            def action_value(state, action, values):
                return sum(prob * (reward + gamma * (0.0 if terminal else values[ns]))
                           for prob, ns, reward, terminal
                           in self.transitions[(state, action)])
    
            values = {state: 0.0 for state in self.states}
            for iteration in range(1, max_iterations + 1):
                updated = {}
                for state in self.states:
                    updated[state] = (0.0 if self._is_terminal(state) else
                                      max(action_value(state, action, values)
                                          for action in ACTIONS))
                delta = max(abs(updated[state] - values[state]) for state in self.states)
                values = updated
                if delta < theta:
                    break
            policy = {state: max(ACTIONS, key=lambda action: action_value(state, action, values))
                      for state in self.states if not self._is_terminal(state)}
            return values, policy, {'iterations': iteration, 'delta': delta,
                                    'converged': delta < theta, 'gamma': gamma}