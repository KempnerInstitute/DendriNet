"""Count-conserving DeepST rewiring, shared by networks and standalone layers."""
from dataclasses import dataclass

import torch
from torch.nn.functional import pad

from dendritic_modeling.networks.utils.weight_transforms import inverse_weight_transform


MODES = ("global", "local", "constant_branch")


class RewiringState:
    """Serialize immutable budgets and layout under the owning module's state key.

    A CPU integer tensor in state_dict keeps the metadata compatible with
    weights-only loads. No device synchronization is needed to read it per step.
    """

    def _capture_rewiring_state(self, layout, budgets):
        self._rewiring_layout = tuple(layout)
        self._budgets = tuple(budgets)
        self.step_counter = 0

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        if self._budgets is not None:
            destination[prefix + "rewiring_state"] = torch.tensor(
                [1, self.step_counter, *self._rewiring_layout, *self._budgets],
                dtype=torch.long, device="cpu",
            )

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        state = state_dict.pop(prefix + "rewiring_state", None)
        if state is None:
            # Legacy models may be evaluated, but never infer a training
            # budget from the (potentially inflated) saved mask.
            self._budgets = None
        else:
            data = state.tolist()
            end = 2 + len(self._rewiring_layout)
            if (state.dtype != torch.long or state.ndim != 1 or len(data) < end
                    or data[0] != 1 or data[1] < 0
                    or tuple(data[2:end]) != self._rewiring_layout):
                raise RuntimeError(f"{prefix}incompatible rewiring layout or mode")
            self._check_saved_budgets(data[end:])
            self.step_counter = data[1]
            self._budgets = tuple(data[end:])
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _check_layout(self, layout, name):
        if self._budgets is None:
            raise RuntimeError(f"{name}: missing rewiring budget, legacy checkpoint is evaluation-only")
        if tuple(layout) != self._rewiring_layout:
            raise RuntimeError(f"{name}: changed rewiring mode or pool layout")


def validate(mask, budget, name):
    rows = mask.sum(dim=1)
    actual = int(rows.sum())
    if actual != budget or not rows.all():
        empty = (rows == 0).nonzero().flatten().tolist()
        raise RuntimeError(f"{name}: expected {budget}, actual {actual}, empty rows {empty}, "
                           f"row counts {rows.tolist()}")


def propose_rewiring(mask, prune, budget, *, widths=None, name="DeepST"):
    """Return proposed mask and births for one pool without modifying inputs.

    Empty rows take priority. Conditional on those reservations, sample
    uniformly without replacement among all remaining post-prune slots.
    This is not uniform over final masks. Padding never participates.
    """
    if mask.dtype != torch.bool or prune.dtype != torch.bool or mask.shape != prune.shape:
        raise ValueError(f"{name}: expected matching Boolean masks")
    validate(mask, budget, name)
    if (prune & ~mask).any():
        raise ValueError(f"{name}: pruning inactive synapses")
    count = int(prune.sum())
    if not count:
        return mask, prune
    survivors = mask & ~prune
    births = torch.zeros_like(mask)
    empty = (~survivors.any(dim=1)).nonzero().flatten()
    device = mask.device
    if len(empty):
        if widths is None:
            cols = torch.randint(mask.size(1), (len(empty),), device=device)
        else:
            cols = torch.stack([torch.randint(w, (), device=device)
                                for w in widths[empty].tolist()])
        births[empty, cols] = True
    remaining = count - len(empty)
    if remaining:
        available = ~(survivors | births)
        if widths is not None:
            available &= torch.arange(mask.size(1), device=device) < widths[:, None]
        slots = available.flatten().nonzero().flatten()
        picks = torch.randperm(len(slots), device=device)[:remaining]
        births.view(-1)[slots[picks]] = True
    proposed = survivors | births
    validate(proposed, budget, name)
    if int(births.sum()) != count or (births & survivors).any():
        raise RuntimeError(f"{name}: invalid allocation for {count} removals")
    return proposed, births


@dataclass
class Update:
    layer: torch.nn.Module
    mask: torch.Tensor
    births: torch.Tensor
    value: torch.Tensor | None
    clamp: int | None


@torch.no_grad()
def commit(updates):
    """Only called after all participating pools have validated."""
    for update in updates:
        layer = update.layer
        if update.clamp is not None:
            layer.pre_w.clamp_(-update.clamp, update.clamp)
        if update.value is not None:
            layer.pre_w.masked_fill_(update.births, update.value)
        layer.mask.copy_(update.mask)


@torch.no_grad()
def prepare_pool(layers, budgets, name, *, frozen=False, standalone=False):
    """One budget per group. Contiguous row groups correspond to neurons,
    or to individual branches for constant/standalone row-local rewiring.
    """
    groups = len(budgets)
    active, fixed = [], []
    for layer in layers:
        layer._check_layout(layer._layout(), name)
        if frozen or layer.freeze_connectivity:
            fixed.append(layer)
        else:
            active.append(layer)

    mutable = list(budgets)
    if fixed:
        for layer in fixed:
            counts = layer.mask.sum(1).reshape(groups, -1)
            if not counts.all():
                raise RuntimeError(f"{name}: frozen empty rows {(counts.flatten() == 0).nonzero().tolist()}")
            mutable = [b - c for b, c in zip(mutable, counts.sum(1).tolist())]
    if not active:
        if any(mutable):
            raise RuntimeError(f"{name}: frozen budget mismatch, expected {budgets}, residual {mutable}")
        return []

    width = max(l.in_features for l in active)
    lengths = [l.out_features // groups for l in active]
    widths = None
    if any(l.in_features != width for l in active):
        widths = torch.tensor([l.in_features for l, n in zip(active, lengths)
                               for _ in range(n)], device=active[0].mask.device)

    def packed(tensors):
        parts = [t.reshape(groups, n, -1) for t, n in zip(tensors, lengths)]
        if widths is not None:
            parts = [pad(t, (0, width - t.size(-1))) for t in parts]
        return torch.cat(parts, dim=1)

    masks = packed([l.mask for l in active])
    pruned = []
    for layer in active:
        weights = layer.weight()
        if layer.use_noise:
            weights = weights + torch.randn_like(weights) * layer.sigma
        pruned.append((weights <= layer.weight_threshold) & layer.mask)
    pruning = packed(pruned)
    proposals, replacements = [], []
    for g, budget in enumerate(mutable):
        proposed, births = propose_rewiring(masks[g], pruning[g], budget, widths=widths,
                                             name=f"{name} group {g}")
        proposals.append(proposed)
        replacements.append(births)

    updates = []
    start = 0
    for layer, n in zip(active, lengths):
        def unpack(parts):
            return torch.cat([p[start:start+n, :layer.in_features] for p in parts])
        mask, births = unpack(proposals), unpack(replacements)
        start += n
        value = None
        if births.any():
            value = inverse_weight_transform(layer.pre_w.new_tensor(float(layer.weight_init)),
                                             layer.weight_transform)
            if layer.weight_init <= 0 or not value.isfinite():
                raise ValueError(f"{name}: invalid newborn weight {layer.weight_init}")
        clamp = {"log": 10, "presigmoid": 5}.get(layer.param_space) if standalone else None
        updates.append(Update(layer, mask, births, value, clamp))
    return updates
