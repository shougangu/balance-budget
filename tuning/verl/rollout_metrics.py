# ABOUTME: Summarises one GRPO step's scored rollouts: the share of prompt groups whose samples all scored the
# ABOUTME: same (no advantage signal), split into all-correct and all-wrong, and which samples to show in a table.

from collections import defaultdict


def _members(uids):
    members = defaultdict(list)
    for index, uid in enumerate(uids):
        members[uid].append(index)
    return members


def group_outcome_fractions(uids, scores):
    """A group is all-correct when every sample earned the same positive reward and
    all-wrong when every sample earned the same non-positive reward."""
    groups = [{float(scores[i]) for i in indices} for indices in _members(uids).values()]
    flat = [values.pop() for values in groups if len(values) == 1]
    return {
        "batch/frac_groups_zero_std": len(flat) / len(groups),
        "batch/frac_groups_all_correct": sum(value > 0 for value in flat) / len(groups),
        "batch/frac_groups_all_wrong": sum(value <= 0 for value in flat) / len(groups),
    }


def sample_indices(uids, scores, groups, per_group):
    """Indices of up to `per_group` samples from each of `groups` prompt groups. Groups
    whose samples disagree come first, since those are the ones the update learns from,
    and each group contributes its best and worst scoring samples."""
    members = _members(uids)

    def is_flat(uid):
        return len({float(scores[i]) for i in members[uid]}) == 1

    chosen = []
    for uid in sorted(members, key=is_flat)[:groups]:
        ranked = sorted(members[uid], key=lambda i: -float(scores[i]))
        if len(ranked) <= per_group:
            chosen += ranked
        else:
            best = (per_group + 1) // 2
            chosen += ranked[:best] + ranked[len(ranked) - (per_group - best):]
    return chosen
