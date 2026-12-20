"""Token and cost measurement for assistant calls."""

import math
from dataclasses import dataclass, field
from typing import List

# Reference pricing (USD per 1M tokens, e.g., Gemini 2.5 Flash tier).
INPUT_COST_PER_1M = 0.15
OUTPUT_COST_PER_1M = 0.60


def estimate_tokens(text: str) -> int:
    """Estimate token count (~4 characters per token) when API metadata is absent."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def compute_cost_usd(input_tokens: int, output_tokens: int) -> float:
    """Calculate estimated USD cost from input and output token counts."""
    return (input_tokens * INPUT_COST_PER_1M + output_tokens * OUTPUT_COST_PER_1M) / 1_000_000.0


@dataclass(frozen=True)
class UsageRecord:
    """Token and cost metrics for a single assistant request."""

    input_tokens: int
    output_tokens: int
    total_tokens: int
    cost_usd: float


@dataclass
class UsageTracker:
    """Aggregates token and cost metrics across requests."""

    records: List[UsageRecord] = field(default_factory=list)

    def record(self, input_tokens: int, output_tokens: int) -> UsageRecord:
        entry = UsageRecord(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
            cost_usd=compute_cost_usd(input_tokens, output_tokens),
        )
        self.records.append(entry)
        return entry

    @property
    def total_input_tokens(self) -> int:
        return sum(r.input_tokens for r in self.records)

    @property
    def total_output_tokens(self) -> int:
        return sum(r.output_tokens for r in self.records)

    @property
    def total_tokens(self) -> int:
        return sum(r.total_tokens for r in self.records)

    @property
    def total_cost_usd(self) -> float:
        return sum(r.cost_usd for r in self.records)
