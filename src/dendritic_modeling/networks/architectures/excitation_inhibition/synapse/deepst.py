"""
DeepST Linear Layer for Dendritic Networks.

This module implements a dynamic sparse training (DeepST) linear layer
with Brownian motion-like weight evolution and dynamic rewiring.
"""

import math

import torch
import torch.nn as nn

from dendritic_modeling.networks.architectures.excitation_inhibition.synapse.topk import (
    TOPK_INIT_METHODS,
)
from dendritic_modeling.networks.utils.weight_transforms import (
    apply_weight_transform,
    WeightTransformType,
)
from .rewiring import MODES, RewiringState, commit, prepare_pool, validate


class DeepstLinear(RewiringState, nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        target_density=0.1,
        sigma=0.05,  # Noise amplitude for the random walk
        use_noise=True,  # Whether to apply Gaussian noise
        rewiring_mode="global",  # 'local', 'global', or 'constant_branch'
        synapses_per_branch=None,  # Required for 'constant_branch' mode
        param_space="log",  # 'log' or 'presigmoid' for weight parameterization
        weight_init_range=None,
        init_method=None,  # Add initialization method parameter
        freeze_connectivity=False,  # New: flag to freeze synapse locations
        weight_threshold=1e-6,  # New: threshold for weight pruning
        weight_init=0.01,
        weight_transform: WeightTransformType = "exp",
        input_noise=0,
        pathway="DeepstLinear",
    ):
        super().__init__()

        self.pathway = pathway
        if rewiring_mode not in MODES:
            raise ValueError(f"{pathway}: unsupported rewiring mode {rewiring_mode}")
        if any(type(n) is not int or n < 1 for n in (in_features, out_features)):
            raise ValueError(f"{pathway}: invalid dimensions {out_features} x {in_features}")
        if (not isinstance(target_density, (int, float))
                or not math.isfinite(target_density) or not 0 < target_density <= 1):
            raise ValueError(f"{pathway}: invalid requested density {target_density}, minimum {out_features} slots")
        if rewiring_mode == "constant_branch" and (
                type(synapses_per_branch) is not int or not 1 <= synapses_per_branch <= in_features):
            raise ValueError(f"{pathway}: requested {synapses_per_branch} per branch, require 1..{in_features}")
        self.in_features = in_features
        self.out_features = out_features
        self.target_density = target_density
        self.sigma = sigma
        self.use_noise = use_noise
        self.rewiring_mode = rewiring_mode
        self.param_space = param_space
        self.init_method = init_method
        self.weight_transform = weight_transform
        self.input_noise = input_noise

        # Add K attribute for compatibility with initialize_dendritic_branch_layer
        self.K = (synapses_per_branch if rewiring_mode == "constant_branch"
                  else int(target_density * in_features))

        # Default initialization ranges
        if weight_init_range is None:
            if param_space == "log":
                weight_init_range = (-2.1, -2.0)  # Default for log parameterization
            elif param_space == "presigmoid":
                weight_init_range = (-0.1, 0.1)  # Default for presigmoid
            elif param_space == "uniform":
                weight_init_range = (0.25, 0.75)  # Default for uniform
        # Store weight initialization range
        self.weight_init_range = weight_init_range
        self.freeze_connectivity = freeze_connectivity
        self.weight_threshold = weight_threshold
        self.weight_init = weight_init

        self.synapses_per_branch = synapses_per_branch

        # Total number of possible connections
        self.total_connections = out_features * in_features

        # Target number of active connections based on density
        if rewiring_mode == "constant_branch":
            self.target_connections = out_features * synapses_per_branch
        else:
            self.target_connections = int(self.total_connections * target_density)

        if self.target_connections < out_features:
            raise ValueError(f"{pathway}: requested {self.target_connections}, minimum {out_features} active slots")

        # Initialize weights parameter
        if self.init_method is not None and self.init_method in TOPK_INIT_METHODS:
            # Initialize using PyTorch's initialization methods
            self.pre_w = nn.Parameter(
                torch.zeros((out_features, in_features)), requires_grad=True
            )
            # Apply initialization to a temporary tensor (correct shape for initialization)
            temp_weight = torch.zeros((out_features, in_features))
            TOPK_INIT_METHODS[self.init_method](temp_weight)
            # Reshape to our desired shape
            self.pre_w.data = temp_weight.reshape(out_features, in_features)

            # If using log or presigmoid parameterization, transform the weights accordingly
            if param_space == "log":
                # For log parameterization, ensure weights are positive then take log
                self.pre_w.data = torch.abs(self.pre_w.data).clamp(min=1e-6)
                self.pre_w.data = torch.log(self.pre_w.data)
            elif param_space == "presigmoid":
                # For presigmoid, pass through inverse sigmoid (logit)
                self.pre_w.data = torch.clamp(self.pre_w.data, min=1e-6, max=1 - 1e-6)
                self.pre_w.data = torch.log(self.pre_w.data / (1 - self.pre_w.data))
            elif param_space == "uniform":
                # For uniform, pass through uniform initialization
                self.pre_w.data = torch.empty(out_features, in_features).uniform_(
                    self.weight_init_range[0], self.weight_init_range[1]
                )
        else:
            # Use uniform initialization with specified range
            self.pre_w = nn.Parameter(
                torch.zeros((out_features, in_features)).uniform_(
                    self.weight_init_range[0], self.weight_init_range[1]
                ),
                requires_grad=True,
            )

        # Initialize mask
        mask = torch.zeros_like(self.pre_w, dtype=torch.bool)
        # Register it as a buffer to ensure it moves with the model
        self.mask: torch.Tensor
        self.register_buffer("mask", mask)

        # Initialize connectivity
        self._initialize_connectivity()

        validate(self.mask, self.target_connections, pathway)
        self._capture_rewiring_state(self._layout(), self.mask.sum(1).tolist())

    def _layout(self):
        if self.rewiring_mode == "constant_branch" and self.synapses_per_branch != self.K:
            raise RuntimeError(f"{self.pathway}: changed constant branch size")
        return (MODES.index(self.rewiring_mode), self.in_features, self.out_features,
                self.target_connections, *self.mask.shape)

    def _check_saved_budgets(self, counts):
        if (len(counts) != self.out_features or sum(counts) != self.target_connections
                or min(counts) < 1 or max(counts) > self.in_features
                or (self.rewiring_mode == "constant_branch" and set(counts) != {self.synapses_per_branch})):
            raise RuntimeError(f"{self.pathway}: incompatible saved row budgets")

    def _initialize_connectivity(self):
        if self.rewiring_mode == "constant_branch":
            # Initialize with constant number of connections per branch
            for neuron_idx in range(self.out_features):
                # Randomly select synapses_per_branch input connections
                input_indices = torch.randperm(self.in_features, device=self.mask.device)[
                    : self.synapses_per_branch
                ]
                self.mask[neuron_idx, input_indices] = True
        else:
            # One per row, then uniform sampling over unoccupied slots.
            for row in range(self.out_features):
                self.mask[row, torch.randint(self.in_features, (1,), device=self.mask.device)] = True
            remaining = self.target_connections - self.out_features
            if remaining:
                slots = (~self.mask).flatten().nonzero().flatten()
                chosen = torch.randperm(len(slots), device=self.mask.device)[:remaining]
                self.mask.view(-1)[slots[chosen]] = True

    def weight(self):
        """Return the actual weight values (after transformation)"""
        return apply_weight_transform(self.pre_w, self.weight_transform)

    def weight_mask(self):
        """Return the current mask"""
        return self.mask

    def pruned_weight(self):
        """Return masked weights"""
        return self.weight() * self.mask

    def forward(self, x):
        # Apply mask and sum across dendritic locations
        if self.input_noise > 0:
            x = x + torch.randn_like(x) * self.input_noise
            x = torch.clamp(x, min=0)
        return torch.matmul(x, self.pruned_weight().t())

    def weighted_synapses(self, cell_weights, prune=False):
        """Apply cell weights to synapses (compatibility with DendriNet)"""
        if prune:
            synapse_weights = self.pruned_weight()
        else:
            synapse_weights = self.weight()

        weighted_synapses = cell_weights[:, None, None] * synapse_weights
        return weighted_synapses.sum(dim=0)

    def prepare_rewiring(self, *, frozen=False):
        self._check_layout(self._layout(), self.pathway)
        budgets = (sum(self._budgets),) if self.rewiring_mode == "global" else self._budgets
        return prepare_pool([self], budgets, self.pathway, frozen=frozen, standalone=True)

    def apply_noise_and_enforce_constraints(self):
        commit(self.prepare_rewiring())

    def get_connectivity_stats(self):
        """
        Return statistics about the network connectivity
        """
        active_connections = self.mask.sum().item()
        density = active_connections / self.total_connections

        # Per-branch stats for constant_branch mode
        branch_stats = {}
        if self.rewiring_mode == "constant_branch":
            branch_counts = torch.sum(self.mask, dim=1)  # Sum over input dimension
            branch_stats = {
                "min_per_branch": branch_counts.min().item(),
                "max_per_branch": branch_counts.max().item(),
                "mean_per_branch": branch_counts.float().mean().item(),
                "target_per_branch": self.synapses_per_branch,
            }

        return {
            "active_connections": active_connections,
            "total_connections": self.total_connections,
            "density": density,
            "target_density": self.target_density,
            "branch_stats": branch_stats,
        }

    def decay_weights(self, weight_decay=0.1, weight_boost=False):
        """
        Apply weight decay to active synaptic connections.

        Args:
            weight_decay: float, weight decay rate (default: 0.1)
        """


__all__ = ["DeepstLinear"]
