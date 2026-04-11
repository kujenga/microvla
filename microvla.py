"""microVLA: A from-scratch Vision-Language-Action model with scalar autograd."""

import math
import random
from typing import Callable, NamedTuple, TypedDict, cast

# --- Constants ---

D_MODEL = 16
N_HEADS = 2
HEAD_DIM = D_MODEL // N_HEADS
N_LAYERS = 1
BLOCK_SIZE = 8  # 4 vision + 1 instruction + 3 actions
FFN_HIDDEN = 32
N_ACTIONS = 4
MAX_ACTIONS = 3
LR = 3e-3
BATCH_SIZE = 4
TRAIN_STEPS = 2000
WARMUP_STEPS = 100

ENTITY_ORDER = ["B", "R", "G", "Y"]  # agent, red, green, yellow
COLOR_MAP = {"red": 0, "green": 1, "yellow": 2}
ACTION_MAP = {"h": 0, "j": 1, "k": 2, "l": 3}
IDX_TO_ACTION = {0: "h", 1: "j", 2: "k", 3: "l"}
ACTION_DELTAS = {"k": (-1, 0), "j": (1, 0), "h": (0, -1), "l": (0, 1)}


class Value:
    """A scalar value with autograd support."""

    __slots__ = ("data", "grad", "_backward", "_prev")

    def __init__(self, data, _children=(), _op=""):
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __radd__(self, other):
        return self.__add__(other)

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __rmul__(self, other):
        return self.__mul__(other)

    def __pow__(self, other):
        assert isinstance(other, (int, float))
        out = Value(self.data**other, (self,), f"**{other}")

        def _backward():
            self.grad += other * (self.data ** (other - 1)) * out.grad

        out._backward = _backward
        return out

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return (-self) + other

    def __truediv__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return self * other**-1

    def __rtruediv__(self, other):
        return Value(other) * self**-1

    def relu(self):
        out = Value(max(0, self.data), (self,), "relu")

        def _backward():
            self.grad += (self.data > 0) * out.grad

        out._backward = _backward
        return out

    def exp(self):
        x = max(min(self.data, 80), -80)
        e = math.exp(x)
        out = Value(e, (self,), "exp")

        def _backward():
            self.grad += out.data * out.grad

        out._backward = _backward
        return out

    def log(self):
        x = max(self.data, 1e-12)
        out = Value(math.log(x), (self,), "log")

        def _backward():
            self.grad += out.grad / max(self.data, 1e-12)

        out._backward = _backward
        return out

    def backward(self):
        # Iterative topological sort (avoids recursion overhead on 30K+ node graphs)
        topo = []
        visited = set()
        stack = [(self, False)]
        while stack:
            v, processed = stack.pop()
            if processed:
                topo.append(v)
                continue
            vid = id(v)
            if vid in visited:
                continue
            visited.add(vid)
            stack.append((v, True))
            for child in v._prev:
                if id(child) not in visited:
                    stack.append((child, False))
        self.grad = 1.0
        for v in reversed(topo):
            v._backward()


# Data Loading

type Entities = list[tuple[float, float]]


def grid_to_entities(grid_str: str) -> Entities:
    """Extract entity positions from grid as normalized (row, col) pairs.
    Returns 4 entities: [agent, red, green, yellow], each [row, col] in [0,1]."""
    positions: dict[str, tuple[float, float]] = {}
    for r in range(8):
        for c in range(8):
            ch = grid_str[r * 8 + c]
            if ch in ENTITY_ORDER:
                positions[ch] = (r / 7.0, c / 7.0)
    return [positions.get(e, (0.0, 0.0)) for e in ENTITY_ORDER]


class Example(NamedTuple):
    entities: Entities
    color: int
    action_indices: list[int]
    grid_str: str


def load_dataset(
    path="dataset.txt",
) -> list[Example]:
    """Load dataset, filter to sequences with <= MAX_ACTIONS actions."""
    data: list[Example] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("|")
            if len(parts) != 3:
                continue
            grid_str, instruction, actions_str = parts
            if len(actions_str) > MAX_ACTIONS:
                continue
            entities = grid_to_entities(grid_str)
            color = instruction.replace("go to ", "")
            if color not in COLOR_MAP:
                continue
            action_indices = [ACTION_MAP[a] for a in actions_str]
            data.append(Example(entities, COLOR_MAP[color], action_indices, grid_str))
    return data


def print_grid(grid_str: str, label: str = ""):
    """Pretty-print an 8x8 grid."""
    if label:
        print(label)
    for r in range(8):
        print(grid_str[r * 8 : (r + 1) * 8])
    print()


# Model Helpers


def dot(xs: list[Value], ys: list[Value]) -> Value:
    """Fused dot product: sum(x*y for x,y in zip(xs,ys)). Creates fewer intermediate nodes."""
    children = list(xs) + list(ys)
    data = sum(x.data * y.data for x, y in zip(xs, ys))
    out = Value(data, tuple(children), "dot")

    def _backward():
        for x, y in zip(xs, ys):
            x.grad += y.data * out.grad
            y.grad += x.data * out.grad

    out._backward = _backward
    return out


def linear(x: list[Value], W: list[list[Value]], b: list[Value]) -> list[Value]:
    """x: [in], W: [out][in], b: [out] -> [out], all Value lists."""
    return [dot(x, W[i]) + b[i] for i in range(len(W))]


def softmax(logits: list[Value]) -> list[Value]:
    """logits: [n] Values -> [n] Values."""
    max_val = max(v.data for v in logits)
    exps = [(v - max_val).exp() for v in logits]
    total = exps[0]
    for e in exps[1:]:
        total = total + e
    return [e / total for e in exps]


def rmsnorm(x: list[Value], gamma: list[Value]) -> list[Value]:
    """RMSNorm: x: [d] Values, gamma: [d] Values -> [d] Values."""
    sq_mean = x[0] * x[0]
    for v in x[1:]:
        sq_mean = sq_mean + v * v
    sq_mean = sq_mean / len(x)
    rms = (sq_mean + 1e-8) ** 0.5
    return [gamma[i] * x[i] / rms for i in range(len(x))]


def cross_entropy_loss(logits: list[Value], target_idx: int) -> Value:
    """logits: [n] Values, target: int -> scalar Value loss."""
    max_val = max(v.data for v in logits)
    shifted = [v - max_val for v in logits]
    exp_sum = shifted[0].exp()
    for s in shifted[1:]:
        exp_sum = exp_sum + s.exp()
    log_sum_exp = exp_sum.log()
    return -(shifted[target_idx] - log_sum_exp)


# Tokenizer & Sequence Assembly


class Params(TypedDict):
    # Vision encoder
    vis_W: list[list[Value]]
    vis_b: list[Value]
    entity_emb: list[list[Value]]
    # Token embeddings
    instr_emb: list[list[Value]]
    act_emb: list[list[Value]]
    pos_emb: list[list[Value]]
    mod_emb: list[list[Value]]
    # Attention
    Wq: list[list[Value]]
    Wk: list[list[Value]]
    Wv: list[list[Value]]
    Wo: list[list[Value]]
    bq: list[Value]
    bk: list[Value]
    bv: list[Value]
    bo: list[Value]
    # Transformer block norms
    norm1: list[Value]
    norm2: list[Value]
    # FFN
    ffn_W1: list[list[Value]]
    ffn_b1: list[Value]
    ffn_W2: list[list[Value]]
    ffn_b2: list[Value]
    # Output head
    head_W: list[list[Value]]
    head_b: list[Value]


def make_sequence(
    entities: Entities,
    instruction_idx: int,
    action_indices: list[int],
    params: Params,
) -> list[list[Value]]:
    """
    Build token sequence: 4 vision + 1 instruction + N action tokens.

    :param entities: List of 4 entity positions (agent, R, G, Y)
    :param instruction_idx: Index of the instruction token
    :param action_indices: List of action token indices
    :param params: Model parameters
    :return: List of token sequences
    """
    tokens: list[list[Value]] = []

    # Vision tokens: 4 entities (agent, R, G, Y), each (row, col) -> linear(2, d_model)
    for i, entity in enumerate(entities):
        x = [Value(v) for v in entity]
        tok = linear(x, params["vis_W"], params["vis_b"])
        # Add entity type embedding
        tok = [tok[d] + params["entity_emb"][i][d] for d in range(D_MODEL)]
        tokens.append(tok)

    # Instruction token
    tokens.append([params["instr_emb"][instruction_idx][d] for d in range(D_MODEL)])

    # Action tokens
    for ai in action_indices:
        tokens.append([params["act_emb"][ai][d] for d in range(D_MODEL)])

    # Add positional and modality embeddings
    seq: list[list[Value]] = []
    for i, tok in enumerate(tokens):
        if i < 4:
            mod = 0  # vision
        elif i == 4:
            mod = 1  # instruction
        else:
            mod = 2  # action
        out = [
            tok[d] + params["pos_emb"][i][d] + params["mod_emb"][mod][d]
            for d in range(D_MODEL)
        ]
        seq.append(out)
    return seq


# Attention & Transformer


def attention(seq: list[list[Value]], params: Params) -> list[list[Value]]:
    """Multi-head causal self-attention. seq: [T][d_model] -> [T][d_model]."""
    T = len(seq)
    Wq, Wk, Wv, Wo = params["Wq"], params["Wk"], params["Wv"], params["Wo"]
    bq, bk, bv, bo = params["bq"], params["bk"], params["bv"], params["bo"]

    Q = [linear(seq[t], Wq, bq) for t in range(T)]
    K = [linear(seq[t], Wk, bk) for t in range(T)]
    V = [linear(seq[t], Wv, bv) for t in range(T)]

    scale = HEAD_DIM**0.5
    head_outs = [[] for _ in range(T)]

    for h in range(N_HEADS):
        hd = h * HEAD_DIM
        for i in range(T):
            # Attention scores via fused dot product
            q_head = Q[i][hd : hd + HEAD_DIM]
            scores = [
                dot(q_head, K[j][hd : hd + HEAD_DIM]) / scale for j in range(i + 1)
            ]
            weights = softmax(scores)
            # Weighted sum of values
            head_out = [weights[0] * V[0][hd + dd] for dd in range(HEAD_DIM)]
            for j in range(1, len(weights)):
                for dd in range(HEAD_DIM):
                    head_out[dd] = head_out[dd] + weights[j] * V[j][hd + dd]
            head_outs[i].extend(head_out)

    return [linear(head_outs[t], Wo, bo) for t in range(T)]


def ffn(
    x: list[Value],
    W1: list[list[Value]],
    b1: list[Value],
    W2: list[list[Value]],
    b2: list[Value],
) -> list[Value]:
    """FFN: linear -> relu -> linear."""
    hidden = linear(x, W1, b1)
    hidden = [h.relu() for h in hidden]
    return linear(hidden, W2, b2)


def transformer_block(seq: list[list[Value]], params: Params) -> list[list[Value]]:
    """Pre-norm transformer: rmsnorm -> attn -> residual -> rmsnorm -> ffn -> residual."""
    T = len(seq)

    normed = [rmsnorm(seq[t], params["norm1"]) for t in range(T)]
    attn_out = attention(normed, params)

    mid = [[seq[t][d] + attn_out[t][d] for d in range(D_MODEL)] for t in range(T)]

    out = []
    for t in range(T):
        normed_t = rmsnorm(mid[t], params["norm2"])
        ffn_out = ffn(
            normed_t,
            params["ffn_W1"],
            params["ffn_b1"],
            params["ffn_W2"],
            params["ffn_b2"],
        )
        out.append([mid[t][d] + ffn_out[d] for d in range(D_MODEL)])

    return out


# Forward Pass


def forward(
    entities: Entities,
    instruction_idx: int,
    action_indices: list[int],
    params: Params,
) -> tuple[Value, list[list[Value]]]:
    """Full forward pass. Returns (loss, logits_list)."""
    seq = make_sequence(entities, instruction_idx, action_indices, params)
    seq = transformer_block(seq, params)

    n_actions = len(action_indices)
    total_loss = Value(0.0)
    logits_list = []

    for i in range(n_actions):
        pos = 4 + i
        logits = linear(seq[pos], params["head_W"], params["head_b"])
        logits_list.append(logits)
        total_loss = total_loss + cross_entropy_loss(logits, action_indices[i])

    total_loss = total_loss / n_actions
    return total_loss, logits_list


# Parameter Initialization


def make_matrix(
    rows: int, cols: int, init_fn: Callable[[], float]
) -> list[list[Value]]:
    return [[Value(init_fn()) for _ in range(cols)] for _ in range(rows)]


def make_vec(size: int, val: float = 0.0) -> list[Value]:
    return [Value(val) for _ in range(size)]


def init_params() -> Params:
    """Initialize all model parameters."""
    xavier_vis = math.sqrt(2.0 / (2 + D_MODEL))
    xavier_attn = math.sqrt(2.0 / (D_MODEL + D_MODEL))
    he_ffn = math.sqrt(2.0 / D_MODEL)
    xavier_ffn = math.sqrt(2.0 / (FFN_HIDDEN + D_MODEL))
    xavier_head = math.sqrt(2.0 / (D_MODEL + N_ACTIONS))

    return Params(
        # Vision encoder
        vis_W=make_matrix(D_MODEL, 2, lambda: random.gauss(0, xavier_vis)),
        vis_b=make_vec(D_MODEL),
        entity_emb=make_matrix(4, D_MODEL, lambda: random.gauss(0, 0.1)),
        # Token embeddings
        instr_emb=make_matrix(3, D_MODEL, lambda: random.gauss(0, 0.1)),
        act_emb=make_matrix(N_ACTIONS, D_MODEL, lambda: random.gauss(0, 0.1)),
        pos_emb=make_matrix(BLOCK_SIZE, D_MODEL, lambda: random.gauss(0, 0.1)),
        mod_emb=make_matrix(3, D_MODEL, lambda: random.gauss(0, 0.1)),
        # Attention
        Wq=make_matrix(D_MODEL, D_MODEL, lambda: random.gauss(0, xavier_attn)),
        Wk=make_matrix(D_MODEL, D_MODEL, lambda: random.gauss(0, xavier_attn)),
        Wv=make_matrix(D_MODEL, D_MODEL, lambda: random.gauss(0, xavier_attn)),
        Wo=make_matrix(D_MODEL, D_MODEL, lambda: random.gauss(0, xavier_attn)),
        bq=make_vec(D_MODEL),
        bk=make_vec(D_MODEL),
        bv=make_vec(D_MODEL),
        bo=make_vec(D_MODEL),
        # Transformer block norms
        norm1=make_vec(D_MODEL, 1.0),
        norm2=make_vec(D_MODEL, 1.0),
        # FFN
        ffn_W1=make_matrix(FFN_HIDDEN, D_MODEL, lambda: random.gauss(0, he_ffn)),
        ffn_b1=make_vec(FFN_HIDDEN),
        ffn_W2=make_matrix(D_MODEL, FFN_HIDDEN, lambda: random.gauss(0, xavier_ffn)),
        ffn_b2=make_vec(D_MODEL),
        # Output head
        head_W=make_matrix(N_ACTIONS, D_MODEL, lambda: random.gauss(0, xavier_head)),
        head_b=make_vec(N_ACTIONS),
    )


def get_all_params(params: Params) -> list[Value]:
    """Flatten all parameters into a single list."""
    all_p: list[Value] = []
    for val in params.values():
        assert isinstance(val, list)
        if isinstance(val[0], list):
            for row in val:
                assert isinstance(row, list)
                all_p.extend(cast(list[Value], row))
        else:
            all_p.extend(cast(list[Value], val))
    return all_p


# Adam Optimizer


class Adam:
    def __init__(
        self,
        params: list[Value],
        lr: float = 3e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        warmup_steps: int = 0,
        total_steps: int = 1,
    ):
        self.params = params
        self.base_lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.m = [0.0] * len(params)
        self.v = [0.0] * len(params)

    def _get_lr(self) -> float:
        if self.t < self.warmup_steps:
            return self.base_lr * self.t / max(1, self.warmup_steps)
        # Cosine decay from base_lr to base_lr/10
        progress = (self.t - self.warmup_steps) / max(
            1, self.total_steps - self.warmup_steps
        )
        progress = min(progress, 1.0)
        return self.base_lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))

    def step(self):
        self.t += 1
        lr = self._get_lr()
        for i, p in enumerate(self.params):
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * p.grad
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * p.grad**2
            m_hat = self.m[i] / (1 - self.beta1**self.t)
            v_hat = self.v[i] / (1 - self.beta2**self.t)
            p.data -= lr * m_hat / (math.sqrt(v_hat) + self.eps)
            p.grad = 0.0


# Training


def evaluate(data: list[Example], params: Params, n: int = 100) -> tuple[float, float]:
    """Evaluate with teacher forcing. Returns (first_action_acc, full_seq_acc)."""
    first_correct = 0
    full_correct = 0
    n = min(n, len(data))
    for i in range(n):
        entities, instr, actions, _ = data[i]
        _, logits_list = forward(entities, instr, actions, params)
        predicted = [
            max(range(N_ACTIONS), key=lambda a: lg[a].data) for lg in logits_list
        ]
        if predicted[0] == actions[0]:
            first_correct += 1
        if predicted == actions:
            full_correct += 1
    return first_correct / n, full_correct / n


def evaluate_autoregressive(data: list[Example], params: Params, n: int = 50) -> float:
    """Evaluate autoregressively (matches inference). Returns full_seq_acc."""
    correct = 0
    n = min(n, len(data))
    for i in range(n):
        entities, instr, actions, _grid = data[i]
        predicted = []
        for step in range(len(actions)):
            seq = make_sequence(entities, instr, predicted, params)
            seq = transformer_block(seq, params)
            pos = 4 + step
            logits = linear(seq[pos], params["head_W"], params["head_b"])
            action = max(range(N_ACTIONS), key=lambda a: logits[a].data)
            predicted.append(action)
        if predicted == actions:
            correct += 1
    return correct / n


def train(
    params: Params, train_data: list[Example], eval_data: list[Example]
) -> Params:
    """Train for TRAIN_STEPS steps with mini-batch gradient accumulation."""
    all_params = get_all_params(params)
    optimizer = Adam(
        all_params, lr=LR, warmup_steps=WARMUP_STEPS, total_steps=TRAIN_STEPS
    )

    print(f"Parameters: {len(all_params)}")
    print(f"Training examples: {len(train_data)}, eval examples: {len(eval_data)}")
    print(
        f"Batch size: {BATCH_SIZE}, LR: {LR} (warmup {WARMUP_STEPS} steps, cosine decay)"
    )
    print()

    for step in range(TRAIN_STEPS):
        batch_loss = 0.0
        batch = random.choices(train_data, k=BATCH_SIZE)
        for entities, instr, actions, _ in batch:
            loss, _ = forward(entities, instr, actions, params)
            loss.backward()
            batch_loss += loss.data
        for p in all_params:
            p.grad /= BATCH_SIZE
        optimizer.step()
        batch_loss /= BATCH_SIZE

        if step % 250 == 0 or step == TRAIN_STEPS - 1:
            first_acc, full_acc = evaluate(eval_data, params)
            msg = (
                f"step {step:4d} | loss {batch_loss:.4f} | "
                f"first {first_acc:.2f} | full(tf) {full_acc:.2f}"
            )
            if step % 500 == 0 or step == TRAIN_STEPS - 1:
                ar_acc = evaluate_autoregressive(eval_data, params)
                msg += f" | full(ar) {ar_acc:.2f}"
            print(msg)

    return params


# Inference & Demo


def predict_actions(
    grid_str: str, instruction: str, params: Params, max_steps: int = MAX_ACTIONS
) -> list[int]:
    """Autoregressively predict actions."""
    entities = grid_to_entities(grid_str)
    color = instruction.replace("go to ", "")
    instr_idx = COLOR_MAP[color]

    predicted = []
    for step in range(max_steps):
        seq = make_sequence(entities, instr_idx, predicted, params)
        seq = transformer_block(seq, params)
        pos = 4 + step
        logits = linear(seq[pos], params["head_W"], params["head_b"])
        action = max(range(N_ACTIONS), key=lambda a: logits[a].data)
        predicted.append(action)

    return predicted


def step_grid(
    grid_str: str, pos: tuple[int, int], action_char: str
) -> tuple[str, tuple[int, int]]:
    """Move agent on grid, return new grid string and new position."""
    dr, dc = ACTION_DELTAS[action_char]
    nr, nc = pos[0] + dr, pos[1] + dc
    if nr <= 0 or nr >= 7 or nc <= 0 or nc >= 7:
        return grid_str, pos
    if grid_str[nr * 8 + nc] == "#":
        return grid_str, pos
    cells = list(grid_str)
    cells[pos[0] * 8 + pos[1]] = "."
    cells[nr * 8 + nc] = "B"
    return "".join(cells), (nr, nc)


def find_agent(grid_str: str) -> tuple[int, int]:
    """Find agent position in grid string."""
    idx = grid_str.index("B")
    return (idx // 8, idx % 8)


def demo(params: Params):
    """Run inference on a few examples and visualize."""
    print("\n" + "=" * 40)
    print("INFERENCE DEMO")
    print("=" * 40)

    random.seed(999)
    interior = [(r, c) for r in range(1, 7) for c in range(1, 7)]
    color_names = ["red", "green", "yellow"]
    color_chars = {"red": "R", "green": "G", "yellow": "Y"}
    walls = {
        (r, c)
        for r in range(8)
        for c in range(8)
        if r == 0 or r == 7 or c == 0 or c == 7
    }

    for trial in range(3):
        positions = random.sample(interior, 4)
        agent_pos = positions[0]
        targets = {color_names[i]: positions[i + 1] for i in range(3)}
        goal_color = random.choice(color_names)
        instruction = f"go to {goal_color}"

        cells = []
        for r in range(8):
            for c in range(8):
                if (r, c) == agent_pos:
                    cells.append("B")
                elif (r, c) in walls:
                    cells.append("#")
                else:
                    found = False
                    for cn, cp in targets.items():
                        if (r, c) == cp:
                            cells.append(color_chars[cn])
                            found = True
                            break
                    if not found:
                        cells.append(".")
        grid_str = "".join(cells)

        print(f"\n--- Trial {trial + 1} ---")
        print(f"Instruction: {instruction}")
        print_grid(grid_str, "Initial grid:")

        actions = predict_actions(grid_str, instruction, params)
        action_str = "".join(IDX_TO_ACTION[a] for a in actions)
        print(f"Predicted actions: {action_str}")

        pos = agent_pos
        current_grid = grid_str
        goal_pos = targets[goal_color]
        for a in actions:
            ac = IDX_TO_ACTION[a]
            current_grid, pos = step_grid(current_grid, pos, ac)

        reached = pos == goal_pos
        print(f"Final position: {pos}, Goal: {goal_pos}")
        print(f"{'SUCCESS' if reached else 'FAILURE'}")
        print_grid(current_grid, "Final grid:")


def main():
    random.seed(42)
    print("microVLA: Vision-Language-Action model with scalar autograd")
    print()

    data = load_dataset()
    print(f"Loaded {len(data)} examples (filtered to <= {MAX_ACTIONS} actions)")

    random.shuffle(data)
    split = int(len(data) * 0.8)
    train_data = data[:split]
    eval_data = data[split:]

    params = init_params()
    train(params, train_data, eval_data)
    demo(params)


if __name__ == "__main__":
    main()
