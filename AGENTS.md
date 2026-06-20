# Neuralese Router — Development Guide

A Hermes Agent plugin for zero-token task classification via Neuralese bottleneck.

## Architecture

Two-phase training:
1. **Phase 1**: Sender + TaskRouter trained on 3000 synthetic tasks (2000 epochs)
2. **Phase 2**: FileDecoder + FuncDecoder trained on 4000 tasks with frozen Sender (3000 epochs)

Embedding: all-MiniLM-L6-v2 (384D) → Sender (16D) → Router/Decoders.

## Key Design Decisions

- **Confidence gate at 95%**: never act on uncertain classifications
- **Keyword booster**: 8-class signal word list acts as second opinion
- **Keyword override**: demotes confident-but-wrong neural predictions when keywords disagree
- **Top-2 ambiguity**: defers when (prob_1 - prob_2) < 0.15
- **Fail-open**: errors never block delegate_task — always fall through to LLM

## Retraining

```bash
python3 /tmp/retrain_v5_style.py  # or train_router_v3.py for task-only
```

## Testing

```bash
python3 /tmp/benchmark_v6.py  # 26 realistic prompts
python3 /tmp/nvidia_routing_test.py  # Cross-model comparison
```

## Pitfalls

- MiniLM embedding captures general semantics, not code-specific. File/func decoding is weak (~5-27% top-1).
- Keyword booster only helps when text contains recognizable signal words.
- Template-generated training data may not match real delegate_task prompts.
- The 16D bottleneck is the fundamental limit — can't encode 50+ file types reliably.

## Dependencies

- sentence-transformers (all-MiniLM-L6-v2)
- torch (model inference)
- Hermes Agent plugin system (pre_tool_call hook)
