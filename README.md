# Neuralese Router — Zero-Token Task Classification for Hermes Agent

A Hermes Agent plugin that intercepts `delegate_task` calls and classifies
the task type (fix_bug / add_feature / refactor / write_test / review_code /
optimize / document / debug) using a trained 16D Neuralese bottleneck —
**zero LLM tokens**.

## How It Works

```
delegate_task("Fix TypeError in parser.py:128...")
    │
    ▼
MiniLM embedding (384D) → Neuralese Sender (16D) → Task Router (8 classes)
    │
    ▼
fix_bug (99.9%) → injects toolsets: terminal+file+search
```

The classification runs locally in ~15ms using sentence-transformers
(all-MiniLM-L6-v2, ~80MB) and a 67K-parameter neural compressor.

## Architecture

- **Sender**: 384D → 16D bottleneck (67,888 params)
- **Task Router**: 16D → 8 task types (1,608 params)
- **File Decoder**: 16D → 50 file types (~7% top-1)
- **Func Decoder**: 16D → 32 function types (~24% top-1)
- **Embedder**: all-MiniLM-L6-v2 via sentence-transformers

## Reliability Features

| Feature | What It Does |
|---------|-------------|
| **Confidence Gate** | Only acts above 95% confidence |
| **Keyword Booster** | Cross-checks neural prediction against keyword signals |
| **Keyword Override** | Demotes confident-but-wrong predictions when keywords disagree |
| **Top-2 Ambiguity** | Defers when top-2 classes are within 15% of each other |
| **Fail-Open** | Never blocks `delegate_task` — errors fall through to LLM |

## Accuracy

- **85%** overall on 26 realistic delegate_task prompts
- **100% precision** on gated decisions (19/19 correct)
- **73% of calls** routed without LLM tokens
- **27% fall through** to LLM for ambiguous cases

## Installation

```bash
# Clone into Hermes plugins directory
git clone https://github.com/lesterppo/neuralese-router.git ~/.hermes/plugins/neuralese-router

# Install dependency
pip install sentence-transformers torch
```

The plugin auto-registers via Hermes plugin discovery. No configuration needed.

## Token Savings

Per `delegate_task` call where classification gates through:
- **Neuralese**: 0 tokens (local inference, ~15ms)
- **LLM**: ~85 tokens (NVIDIA Llama 3.1 8B, ~500ms)

At 50 delegate operations/day: ~4,250 tokens saved daily from routing alone.
Additional savings from correct toolsets injection (subagent doesn't need to
discover which tools it needs).

## Files

```
neuralese-router/
├── plugin.yaml          # Hermes manifest
├── __init__.py          # pre_tool_call hook
├── neuralese_router.py  # classify(), route(), keyword booster
├── sender.pt            # 384D→16D compressor (67K params)
├── router.pt            # 16D→8 task types (1.6K params)
├── file_decoder.pt      # 16D→50 files
├── func_decoder.pt      # 16D→32 functions
└── vocab.json           # Task/file/function labels
```

## License

MIT
