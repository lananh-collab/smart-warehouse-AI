"""A* agent with observation-based replanning for Smart Warehouse.

The agent plans from its CURRENT observed position on every call to act().
This makes it robust to stochastic slips without predicting future outcomes.
"""

import heapq

ACTIONS = ("UP", "RIGHT", "DOWN", "LEFT")
DIRECTIONS = {
    "UP": (-1, 0),
    "RIGHT": (0, 1),
    "DOWN": (1, 0),
    "LEFT": (0, -1),
}


class Agent:
    def __init__(self):
        self.grid = None
        self.pickup = None
        self.goal = None
        self.current_path = []
        self.expected_position = None
        self.last_position = None
        self.replanning_count = 0
        self.unexpected_move_count = 0
        # Thống kê các tình huống phải dùng hành động dự phòng.
        self.no_path_count = 0
        self.fallback_count = 0
        self.blocked_fallback_count = 0

    @staticmethod
    def manhattan_distance(cell_a, cell_b):
        """Khoảng cách Manhattan: số bước tối thiểu nếu không có vật cản."""
        return abs(cell_a[0] - cell_b[0]) + abs(cell_a[1] - cell_b[1])

    @staticmethod
    def is_valid_cell(grid, position):
        """Kiểm tra ô nằm trong bản đồ và không phải vật cản."""
        row, col = position
        return (
            0 <= row < len(grid)
            and 0 <= col < len(grid[row])
            and grid[row][col] != "#"
        )

    def get_neighbors(self, grid, position):
        """Lấy các ô có thể đi tới từ một ô theo 4 hướng."""
        row, col = position
        neighbors = []
        for action in ACTIONS:
            dr, dc = DIRECTIONS[action]
            neighbor = (row + dr, col + dc)
            if self.is_valid_cell(grid, neighbor):
                neighbors.append(neighbor)
        return neighbors

    def a_star(self, grid, start, goal):
        """Trả về danh sách [start, ..., goal], hoặc None nếu không có đường."""
        if not self.is_valid_cell(grid, start):
            return None
        if not self.is_valid_cell(grid, goal):
            return None
        if start == goal:
            return [start]

        # Heap lưu (f, g, vị trí); f = g + h.
        open_heap = []
        heapq.heappush(
            open_heap,
            (self.manhattan_distance(start, goal), 0, start)
        )

        g_score = {start: 0}
        came_from = {}

        while open_heap:
            _f, current_g, current = heapq.heappop(open_heap)

            # Bỏ qua phần tử cũ nếu ô này đã có đường tốt hơn.
            if current_g != g_score.get(current):
                continue

            if current == goal:
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                path.reverse()
                return path

            for neighbor in self.get_neighbors(grid, current):
                tentative_g = current_g + 1
                if tentative_g < g_score.get(neighbor, float("inf")):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    h = self.manhattan_distance(neighbor, goal)
                    heapq.heappush(
                        open_heap,
                        (tentative_g + h, tentative_g, neighbor)
                    )

        return None

    def reset(self, obs):
        """Khởi tạo lại dữ liệu khi bắt đầu một lượt chơi mới."""
        self.grid = [list(row) for row in obs["grid"]]
        self.pickup = tuple(obs["pickup"])
        self.goal = tuple(obs["goal"])
        self.current_path = []
        self.expected_position = None
        self.last_position = tuple(obs["position"])
        self.replanning_count = 0
        self.unexpected_move_count = 0
        self.no_path_count = 0
        self.fallback_count = 0
        self.blocked_fallback_count = 0

    def _fallback_action(self, position, target, previous_position=None):
        """
        Chọn một bước dự phòng khi không có đường A*.

        Ưu tiên ô hợp lệ gần đích nhất; nếu bằng khoảng cách thì ưu tiên
        không quay ngược ngay về vị trí vừa đứng. Đây chỉ là best-effort:
        nếu đích bị tách khỏi robot bởi tường thì fallback không thể bảo
        đảm tìm được đường đến đích.
        """
        self.fallback_count += 1
        candidates = []

        for order, action in enumerate(ACTIONS):
            dr, dc = DIRECTIONS[action]
            nxt = (position[0] + dr, position[1] + dc)

            if self.is_valid_cell(self.grid, nxt):
                distance = self.manhattan_distance(nxt, target)
                immediate_backtrack = (nxt == previous_position)
                candidates.append(
                    (distance, immediate_backtrack, order, action)
                )

        if not candidates:
            # Không có bước đi an toàn theo bản đồ. API chỉ cho phép
            # UP/RIGHT/DOWN/LEFT, không có hành động đứng yên (WAIT).
            self.blocked_fallback_count += 1
            return "UP"

        candidates.sort()
        return candidates[0][3]

    def act(self, obs):
        """Chọn một hành động dựa trên vị trí thực tế vừa quan sát."""
        # Dùng thông tin quan sát mới nhất, không đoán kết quả slip.
        position = tuple(obs["position"])
        previous_position = self.last_position
        carrying = bool(obs["carrying"])
        target = self.goal if carrying else self.pickup

        # Phát hiện robot không đến vị trí dự kiến ở lượt trước.
        if (
            self.expected_position is not None
            and position != self.expected_position
        ):
            self.unexpected_move_count += 1

        # Replanning: luôn tìm đường từ vị trí hiện tại đến mục tiêu hiện tại.
        self.current_path = self.a_star(self.grid, position, target)
        self.replanning_count += 1
        self.last_position = position

        if self.current_path is None:
            self.no_path_count += 1
            self.expected_position = None
            return self._fallback_action(
                position, target, previous_position
            )

        # Đã ở mục tiêu hiện tại; thông thường môi trường đã đổi carrying
        # ngay khi robot bước vào P, nên trường hợp này chỉ là dự phòng.
        if len(self.current_path) < 2:
            self.expected_position = position
            return self._fallback_action(
                position, target, previous_position
            )

        next_position = self.current_path[1]
        delta = (
            next_position[0] - position[0],
            next_position[1] - position[1]
        )

        for action, direction in DIRECTIONS.items():
            if direction == delta:
                self.expected_position = next_position
                return action

        # Dự phòng an toàn nếu đường đi có dữ liệu bất thường.
        self.expected_position = None
        return self._fallback_action(
            position, target, previous_position
        )
