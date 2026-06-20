"""Neuralese router v5 — two-phase: task routing (97.5%) + file/func hints + toolsets."""
import torch, torch.nn as nn, json
from pathlib import Path
from sentence_transformers import SentenceTransformer

EMBED_DIM = 384
LATENT_DIM = 16
HIDDEN = 128
N_TASKS = 8
N_FILES = 50
N_FUNCS = 32
TASK_TYPES = ['fix_bug', 'add_feature', 'refactor', 'write_test', 'review_code', 'optimize', 'document', 'debug']
FILES = ['src/m0.py','src/m1.py','src/m2.py','src/m3.py','src/m4.py','lib/m0.py','lib/m1.py','lib/m2.py','lib/m3.py','lib/m4.py','tools/m0.py','tools/m1.py','tools/m2.py','tools/m3.py','tools/m4.py','agent/m0.py','agent/m1.py','agent/m2.py','agent/m3.py','agent/m4.py','api/m0.py','api/m1.py','api/m2.py','api/m3.py','api/m4.py','tests/m0.py','tests/m1.py','tests/m2.py','tests/m3.py','tests/m4.py','utils/m0.py','utils/m1.py','utils/m2.py','utils/m3.py','utils/m4.py','cli/m0.py','cli/m1.py','cli/m2.py','cli/m3.py','cli/m4.py','models/m0.py','models/m1.py','models/m2.py','models/m3.py','models/m4.py','handlers/m0.py','handlers/m1.py','handlers/m2.py','handlers/m3.py','handlers/m4.py']
FUNCS = ['process','handle','validate','transform','load','save','compute','fetch','parse','format','execute','delegate','search','patch','merge','filter','sort','cache','log','route','serialize','deserialize','normalize','optimize','train','evaluate','forward','backward','encode','decode','compress','decompress']

TASK_TOOLSETS = {
    'fix_bug':      ['terminal', 'file', 'search'],
    'add_feature':  ['terminal', 'file', 'browser'],
    'refactor':     ['terminal', 'file'],
    'write_test':   ['terminal', 'file'],
    'review_code':  ['terminal', 'file', 'search'],
    'optimize':     ['terminal', 'file'],
    'document':     ['terminal', 'file', 'search'],
    'debug':        ['terminal', 'file', 'search', 'browser'],
}

CONFIDENCE_THRESHOLD = 0.95
AMBIGUITY_MARGIN = 0.15  # top-1 vs top-2 gap below this = ambiguous

# ── Keyword booster: per-class signal words ──
KEYWORD_SIGNALS = {
    'fix_bug':      ['fix', 'bug', 'error', 'crash', 'broken', 'exception', 'traceback',
                     'null', 'nullpointer', 'segfault', 'memory leak', 'wrong result',
                     'returns wrong', 'incorrect', 'fails when', 'broke after'],
    'add_feature':  ['add', 'feature', 'implement', 'new', 'support for', 'build a',
                     'create', 'users want', 'we need', 'request', 'enhancement',
                     'please add', 'extend to support'],
    'refactor':     ['refactor', 'clean up', 'split', 'extract', 'restructure', 'dry',
                     'duplication', 'too many lines', 'too much', 'break down',
                     'reorganize', 'separate', 'decouple'],
    'write_test':   ['test', 'pytest', 'coverage', 'unit test', 'integration test',
                     'test suite', 'test coverage', 'no tests', 'write test',
                     'add test', 'spec'],
    'review_code':  ['review', 'pr ', 'pull request', 'diff', 'audit', 'check',
                     'look at my change', 'look over', 'code review', 'inspect'],
    'optimize':     ['optimize', 'speed', 'slow', 'bottleneck', 'faster', 'performance',
                     'profile', 'latency', 'takes .* seconds', 'timeout', 'too slow',
                     'reduce memory', 'memory usage', 'n+1'],
    'document':     ['document', 'docstring', 'readme', 'docs', 'comment', 'explain',
                     'migration guide', 'api documentation', 'usage example',
                     'write down', 'documentation'],
    'debug':        ['debug', 'investigate', 'trace', 'why', 'intermittent', 'sometimes',
                     'random', 'works in dev', 'fails in prod', 'figure out',
                     'what causes', 'find the cause', 'root cause', 'strange'],
}

def _keyword_score(text_lower):
    """Score each task type by keyword overlap. Returns dict of task→score."""
    scores = {}
    for task, keywords in KEYWORD_SIGNALS.items():
        score = 0
        for kw in keywords:
            if kw in text_lower:
                score += 1
        scores[task] = score
    return scores

class Sender(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(EMBED_DIM, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, LATENT_DIM), nn.LayerNorm(LATENT_DIM))
    def forward(self, x): return self.net(x)

class TaskRouter(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(LATENT_DIM, HIDDEN//2), nn.ReLU(), nn.Linear(HIDDEN//2, N_TASKS))
    def forward(self, z): return self.net(z)

class FileDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(LATENT_DIM, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, N_FILES))
    def forward(self, z): return self.net(z)

class FuncDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(LATENT_DIM, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, N_FUNCS))
    def forward(self, z): return self.net(z)

_MODEL_DIR = Path(__file__).parent
_sender = _router = _file_dec = _func_dec = _embedder = None

def _load():
    global _sender, _router, _file_dec, _func_dec, _embedder
    if _sender is None:
        _sender = Sender()
        _sender.load_state_dict(torch.load(_MODEL_DIR / 'sender.pt', weights_only=True))
        _sender.eval()
        _router = TaskRouter()
        _router.load_state_dict(torch.load(_MODEL_DIR / 'router.pt', weights_only=True))
        _router.eval()
        _file_dec = FileDecoder()
        _file_dec.load_state_dict(torch.load(_MODEL_DIR / 'file_decoder.pt', weights_only=True))
        _file_dec.eval()
        _func_dec = FuncDecoder()
        _func_dec.load_state_dict(torch.load(_MODEL_DIR / 'func_decoder.pt', weights_only=True))
        _func_dec.eval()
        _embedder = SentenceTransformer('all-MiniLM-L6-v2')


def classify(text):
    """Classify task type (97.5% acc). Returns (task_type, confidence, all_probs)."""
    _load()
    emb = _embedder.encode(text, convert_to_tensor=True).unsqueeze(0)
    with torch.no_grad():
        z = _sender(emb)
        logits = _router(z)
        probs = torch.softmax(logits, -1)[0]
    idx = probs.argmax().item()
    return (TASK_TYPES[idx], probs[idx].item(),
            {TASK_TYPES[i]: probs[i].item() for i in range(N_TASKS)})


def decode_file(text, top_k=3):
    """Decode likely file path from 16D vector. ~7% top-1, ~20% top-3."""
    _load()
    emb = _embedder.encode(text, convert_to_tensor=True).unsqueeze(0)
    with torch.no_grad():
        z = _sender(emb)
        logits = _file_dec(z)[0]
        probs = torch.softmax(logits, -1)
    top = probs.topk(min(top_k, N_FILES))
    return [(FILES[i.item()], probs[i].item()) for i in top.indices]


def decode_func(text, top_k=3):
    """Decode likely function name from 16D vector. ~24% top-1, ~50% top-3."""
    _load()
    emb = _embedder.encode(text, convert_to_tensor=True).unsqueeze(0)
    with torch.no_grad():
        z = _sender(emb)
        logits = _func_dec(z)[0]
        probs = torch.softmax(logits, -1)
    top = probs.topk(min(top_k, N_FUNCS))
    return [(FUNCS[i.item()], probs[i].item()) for i in top.indices]


def route(text):
    """Full routing with keyword booster + top-2 ambiguity detection.

    Decision logic:
    1. Neural model classifies → task, confidence, all_probs
    2. Keyword booster checks for signal words
    3. If keyword agrees with neural AND neural confidence > 0.7 → BOOST confidence
    4. If top-2 gap < AMBIGUITY_MARGIN → ambiguous, defer
    5. If keyword disagrees with neural AND neural below threshold → defer
    6. Otherwise → gate at CONFIDENCE_THRESHOLD
    """
    task, conf, all_probs = classify(text)

    # ── Keyword booster ──
    text_lower = text.lower()
    kw_scores = _keyword_score(text_lower)
    kw_top = max(kw_scores, key=kw_scores.get)
    kw_top_score = kw_scores[kw_top]
    kw_agrees = (kw_top == task and kw_top_score > 0)

    # ── Top-2 ambiguity ──
    sorted_probs = sorted(all_probs.values(), reverse=True)
    top2_gap = sorted_probs[0] - sorted_probs[1] if len(sorted_probs) > 1 else 1.0
    ambiguous = top2_gap < AMBIGUITY_MARGIN

    # ── Decision ──
    if kw_agrees and conf > 0.70:
        # Keyword confirms neural — boost confidence
        conf = max(conf, 0.96)  # effectively gated

    # Keyword override: strong keyword signal disagrees with neural
    if kw_top_score >= 1 and kw_top != task:
        # Keyword signal for a different class — neural may be wrong
        if conf >= 0.95:
            # Neural is confidently wrong — demote below threshold
            conf = min(conf, 0.94)
        elif kw_scores.get(task, 0) == 0:
            # Zero keyword support for neural's prediction — demote
            conf = min(conf, 0.90)

    if kw_top_score > 0 and kw_top != task and conf < CONFIDENCE_THRESHOLD:
        # Keyword disagrees with uncertain neural — defer to LLM
        conf = min(conf, 0.90)  # ensure not gated

    gated = conf >= CONFIDENCE_THRESHOLD and not ambiguous

    toolsets = TASK_TOOLSETS.get(task, ['terminal', 'file'])
    file_hints = decode_file(text, top_k=3)
    func_hints = decode_func(text, top_k=3)

    return {
        'task_type': task,
        'confidence': round(conf, 4),
        'gated': gated,
        'ambiguous': ambiguous,
        'kw_agrees': kw_agrees,
        'kw_top': kw_top,
        'toolsets': toolsets,
        'file_hints': [(f, round(p, 4)) for f, p in file_hints],
        'func_hints': [(f, round(p, 4)) for f, p in func_hints],
    }
