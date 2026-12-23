"""Accounting for the six reported training schedules, without training models."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Budget:
    updates: int
    source_uses: int
    target_uses: int
    source_views: int
    target_views: int

    @property
    def views(self) -> int:
        return self.source_views + self.target_views


def comparison_budgets(source_size: int, support_size: int) -> dict[str, Budget]:
    """Count successive batches, including the last incomplete batch on each pass."""
    if min(source_size, support_size) <= 0:
        raise ValueError("both pools must be nonempty")
    batch = 64

    def uses(size, steps):
        passes, extra = divmod(steps, (size + batch - 1) // batch)
        return passes * size + batch * extra

    source_steps = (source_size + batch - 1) // batch
    base_steps = 50 * (source_steps + (support_size + batch - 1) // batch)
    bridge_steps = 20 * source_steps
    total = base_steps + bridge_steps
    source = 50 * source_size
    target = 50 * support_size
    bridge_s, bridge_t = 20 * source_size, uses(support_size, bridge_steps)
    joint_s, joint_t = uses(source_size, total), uses(support_size, total)
    staged = Budget(total, source + bridge_s, target + bridge_t,
                    2 * source + bridge_s, 2 * target + bridge_t)
    return {
        "FMWF": Budget(base_steps, source, target, source, target),
        "FMWF+Aug": Budget(base_steps, source, target, 2 * source, 2 * target),
        "FMWF+Aug-U": Budget(total, source, target + bridge_t, 2 * source, 2 * (target + bridge_t)),
        "Joint-Robust": Budget(total, joint_s, joint_t, 2 * joint_s, 2 * joint_t),
        "Fixed-Weight Bridging": staged,
        "MSAWF": staged,
    }
