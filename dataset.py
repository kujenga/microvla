"""Grid world environment + BFS expert data generation."""

import random
from collections import deque

# Actions: 0=up, 1=down, 2=left, 3=right
ACTION_NAMES = ["up", "down", "left", "right"]
ACTION_DELTAS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
ACTION_TOKENS = ["k", "j", "h", "l"]  # vim: k=up, j=down, h=left, l=right

# Pixel token encoding (6 distinct cell types)
PIXEL_TOKENS = {
    "empty": ".",
    "wall": "#",
    "red": "R",
    "green": "G",
    "yellow": "Y",
    "agent": "B",
}

# Interior cells (rows/cols 1-6) and wall set
INTERIOR = [(r, c) for r in range(1, 7) for c in range(1, 7)]
WALLS = {
    (r, c) for r in range(8) for c in range(8) if r == 0 or r == 7 or c == 0 or c == 7
}


def make_grid_tokens(agent_pos, targets):
    """Render an 8x8 grid as a 64-character string."""
    pixels = []
    for r in range(8):
        for c in range(8):
            if (r, c) == agent_pos:
                pixels.append(PIXEL_TOKENS["agent"])
            elif (r, c) in WALLS:
                pixels.append(PIXEL_TOKENS["wall"])
            else:
                found = False
                for color_name, pos in targets.items():
                    if (r, c) == pos:
                        pixels.append(PIXEL_TOKENS[color_name])
                        found = True
                        break
                if not found:
                    pixels.append(PIXEL_TOKENS["empty"])
    return "".join(pixels)


def bfs(start, goal, walls):
    """BFS shortest path, returns list of action indices or None."""
    queue = deque([(start, [])])
    visited = {start}
    while queue:
        pos, path = queue.popleft()
        if pos == goal:
            return path
        for action, (dr, dc) in enumerate(ACTION_DELTAS):
            npos = (pos[0] + dr, pos[1] + dc)
            if npos not in visited and npos not in walls:
                visited.add(npos)
                queue.append((npos, path + [action]))
    return None


def generate_demo():
    """Generate one expert demonstration line: image|instruction|actions."""
    positions = random.sample(INTERIOR, 4)
    agent_pos = positions[0]
    color_names = ["red", "green", "yellow"]
    targets = {color_names[i]: positions[i + 1] for i in range(3)}

    goal_color = random.choice(color_names)
    instruction = f"go to {goal_color}"

    grid = make_grid_tokens(agent_pos, targets)
    actions = bfs(agent_pos, targets[goal_color], WALLS)
    if actions is None or len(actions) == 0:
        return None
    action_str = "".join(ACTION_TOKENS[a] for a in actions)
    return f"{grid}|{instruction}|{action_str}"


def generate_dataset(n=3000, seed=42):
    """Generate n expert demonstration lines."""
    random.seed(seed)
    lines = []
    while len(lines) < n:
        line = generate_demo()
        if line is not None:
            lines.append(line)
    return lines


if __name__ == "__main__":
    dataset = generate_dataset()
    actions_per = [len(line.split("|")[2]) for line in dataset]
    print(f"Generated {len(dataset)} demonstrations")
    print(
        f"Action lengths: min={min(actions_per)}, max={max(actions_per)}, "
        f"mean={sum(actions_per) / len(actions_per):.1f}"
    )
    print(f"\nSample:\n{dataset[0]}")

    path = "dataset.txt"
    with open(path, "w") as f:
        f.write("\n".join(dataset))
    print(f"\nSaved to {path}")
