"""Frozen MiniCPM5 official sample parameter inventory."""
from dataclasses import dataclass

from perf_agent.ir.base import sha256_obj


@dataclass(frozen=True)
class MiniCPM5Topology:
    hidden: int = 2048
    vocab: int = 130560
    layers: int = 28
    experts: int = 160
    top_k: int = 16
    expert_intermediate: int = 512
    dense_intermediate: int = 8192
    query_heads: int = 32
    kv_heads: int = 2
    head_dim: int = 128

    def parameter_groups(self, *, active: bool = False) -> dict[str, int]:
        h = self.hidden
        return {
            "embedding": 0 if active else self.vocab * h,
            "lm_head": self.vocab * h,
            "attention": self.layers * h * self.head_dim * (3 * self.query_heads + 2 * self.kv_heads),
            "dense": 3 * h * self.dense_intermediate,
            "shared": (self.layers - 1) * 3 * h * self.expert_intermediate,
            "routed": (self.layers - 1) * (self.top_k if active else self.experts) * 3 * h * self.expert_intermediate,
            "router": (self.layers - 1) * h * self.experts,
            "norm": (2 * self.layers + 1) * h,
        }

    def weight_bytes(self, *, active: bool = False) -> float:
        return sum(count * (2 if name in {"router", "norm"} else 0.515625)
                   for name, count in self.parameter_groups(active=active).items())

    @property
    def config_hash(self) -> str:
        return sha256_obj(self)


def load_minicpm5_topology() -> MiniCPM5Topology:
    topology = MiniCPM5Topology()
    if sum(topology.parameter_groups().values()) != 15002552320:
        raise ValueError("Total parameter conservation failed")
    if sum(topology.parameter_groups(active=True).values()) != 2504574976:
        raise ValueError("Active parameter conservation failed")
    return topology
