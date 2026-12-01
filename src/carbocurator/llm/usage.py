"""Token (and optional cost) accounting across calls, per node and per model."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict

from carbocurator.llm.metadata import InvocationMetadata


@dataclass
class _Tally:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    total_tokens: int = 0
    seconds: float = 0.0


@dataclass
class UsageMeter:
    """Sums token counts per node and per model. `cost_per_1k_tokens` maps model -> price (default 0)."""
    cost_per_1k_tokens: Dict[str, float] = field(default_factory=dict)
    by_node: Dict[str, _Tally] = field(default_factory=lambda: defaultdict(_Tally))
    by_model: Dict[str, _Tally] = field(default_factory=lambda: defaultdict(_Tally))

    def record(self, node: str, meta: InvocationMetadata) -> None:
        for tally in (self.by_node[node], self.by_model[meta.model or "?"]):
            tally.calls += 1
            tally.input_tokens += meta.input_tokens or 0
            tally.output_tokens += meta.output_tokens or 0
            tally.thinking_tokens += meta.thinking_tokens or 0
            tally.total_tokens += meta.total_tokens or 0
            tally.seconds += meta.total_duration_seconds or 0.0

    def total(self) -> _Tally:
        out = _Tally()
        for t in self.by_model.values():
            out.calls += t.calls
            out.input_tokens += t.input_tokens
            out.output_tokens += t.output_tokens
            out.thinking_tokens += t.thinking_tokens
            out.total_tokens += t.total_tokens
            out.seconds += t.seconds
        return out

    def cost(self) -> float:
        return sum(t.total_tokens / 1000.0 * self.cost_per_1k_tokens.get(m, 0.0) for m, t in self.by_model.items())

    def summary(self) -> str:
        t = self.total()
        return (f"LLM calls: {t.calls} | tokens total={t.total_tokens} (in={t.input_tokens} "
                f"out={t.output_tokens} think~{t.thinking_tokens}) | model time {t.seconds:.0f}s | "
                f"cost {self.cost():.4f}")

    def reset(self) -> None:
        self.by_node.clear()
        self.by_model.clear()


# Process-wide meter used by clients that are not given one.
DEFAULT_METER: UsageMeter = UsageMeter()
