"""
DendriNet architectures for dendritic neural networks.

This module implements the DendriNet and DendriNetWithOutputs classes
which generate linear layers of neurons with sequential dendritic branches.
"""

import torch
import torch.nn as nn
from copy import deepcopy

from dendritic_modeling.networks.architectures.excitation_inhibition.dendritic.branch_layer import DendriticBranchLayer
from ..synapse.deepst import DeepstLinear
from ..synapse.rewiring import MODES, RewiringState, commit, prepare_pool


class DeepstNet(RewiringState, nn.Module):
    """
    Generates a linear layer of neurons, each of which consists of a sequential
    structure of dendritic branches and inhibitory/excitatory inputs.

    This network models the complex interactions between excitatory and
    inhibitory inputs across multiple dendritic branches, simulating dendritic
    processing in biological neurons.
    """

    def __init__(
        self,
        n_soma,
        branch_factors,
        excitatory_input_dim,
        excitatory_synapses_per_branch,
        inhibitory_input_dim=None,
        inhibitory_synapses_per_branch=None,
        reactivate=False,
        somatic_synapses=True,
        topk_init_method="xavier_normal",
        topk_noise_level=0.0,
        topk_type="standard",  # New parameter for TopK strategy
        weight_transform="exp",  # Weight transformation for positive weights
        topk_temperature=0.5,  # For stochastic TopK
        topk_ultrafast=False,  # For much faster stochastic TopK
        topk_strategy="none",
        use_shunting=True,
        reactivation_type="param_tanh",
        reactivation_strategy="none",
        blocklinear_strategy="none",
        print_hooks=False,
        reactivation_init_m = 1,
        reactivation_init_b = 0.5,
        dbl_init_method="analytical_expectation",
        # DEEPST specific parameters, clean up later
        excitatory_target_density=0.1,
        inhibitory_target_density=0.1,
        use_noise=True,
        sigma=0.05,
        rewiring_mode='global',
        rewire_frequency=1,
        synapses_per_branch=None,
        efficient_blocklinear: bool = False,
        freeze_excitatory_connectivity=False,
        freeze_inhibitory_connectivity=False,
        freeze_all_connectivity=False,
        init_method=None,
        weight_threshold=1e-6,
        weight_init=0.01,
        input_noise=0,
        adaptive_initialization=True,  # Add adaptive initialization parameter
        **kwargs,
    ):
        super(DeepstNet, self).__init__()

        if not isinstance(n_soma, int):
            raise TypeError("n_soma must be an integer")
        if n_soma < 1:
            raise ValueError("n_soma must be >= 1")

        layer_sizes = [n_soma]

        for bf in branch_factors:
            if not isinstance(bf, int):
                raise TypeError("branch_factors must be integers")
            if bf < 1:
                raise ValueError("branch_factors must be >= 1")
        
        # Store branch factors for network-aware initialization
        self.branch_factors = deepcopy(branch_factors)

        if (
            inhibitory_input_dim is not None
            and inhibitory_synapses_per_branch is not None
        ):
            if not isinstance(inhibitory_synapses_per_branch, int):
                raise TypeError("inhibitory_synapses_per_branch must be int")
            # if inhibitory_synapses_per_branch < 1:
            #     raise ValueError("inhibitory_synapses_per_branch must be >= 1")

        if (
            excitatory_input_dim is not None
            and excitatory_synapses_per_branch is not None
        ):
            if not isinstance(excitatory_synapses_per_branch, int):
                raise TypeError("excitatory_synapses_per_branch must be int")
            if excitatory_synapses_per_branch < 1:
                raise ValueError("excitatory_synapses_per_branch must be >= 1")

        branch_factors: list = deepcopy(branch_factors)
        self.n_branch_layers = len(branch_factors)
        for i in range(self.n_branch_layers):
            layer_sizes.append(layer_sizes[i] * branch_factors[i])
        layer_sizes.reverse()
        branch_factors.reverse()
        branch_factors.insert(0, None)
        branch_layers = []
        for i in range(self.n_branch_layers):
            lyr = DendriticBranchLayer(
                output_dim=layer_sizes[i],
                excitatory_input_dim=excitatory_input_dim,
                excitatory_synapses_per_branch=excitatory_synapses_per_branch,
                inhibitory_input_dim=inhibitory_input_dim,
                inhibitory_synapses_per_branch=inhibitory_synapses_per_branch,
                input_branch_factor=branch_factors[i],
                topk_init_method=topk_init_method,
                topk_noise_level=topk_noise_level,
                topk_type=topk_type,  # Pass the parameter
                weight_transform=weight_transform,
                topk_temperature=topk_temperature,  # Pass the temperature
                topk_ultrafast=topk_ultrafast,  # Pass the ultrafast flag
                topk_strategy=topk_strategy,
                use_shunting=use_shunting,
                reactivate=reactivate,
                reactivation_init_m=reactivation_init_m,
                reactivation_init_b=reactivation_init_b,
                dbl_init_method=dbl_init_method,
                reactivation_type=reactivation_type,
                reactivation_strategy=reactivation_strategy,
                blocklinear_strategy=blocklinear_strategy,
                efficient_blocklinear=efficient_blocklinear,
                layer_idx=self.n_branch_layers - i,
                print_hooks=print_hooks,
                use_noise=use_noise,
                sigma=sigma,
                rewiring_mode=rewiring_mode,
                rewire_frequency=rewire_frequency,
                synapses_per_branch=synapses_per_branch,
                excitatory_target_density=excitatory_target_density,
                inhibitory_target_density=inhibitory_target_density,
                freeze_excitatory_connectivity=freeze_excitatory_connectivity,
                freeze_inhibitory_connectivity=freeze_inhibitory_connectivity,
                init_method=init_method,
                weight_threshold=weight_threshold,
                weight_init=weight_init,
                input_noise=input_noise,
                adaptive_initialization=adaptive_initialization,
                branch_factors=self.branch_factors,  # Pass branch_factors
                **kwargs
            )
            branch_layers.append(lyr)

        if somatic_synapses:
            branch_layers.append(
                DendriticBranchLayer(
                    output_dim=n_soma,
                    excitatory_input_dim=excitatory_input_dim,
                    excitatory_synapses_per_branch=excitatory_synapses_per_branch,
                    inhibitory_input_dim=inhibitory_input_dim,
                    inhibitory_synapses_per_branch=inhibitory_synapses_per_branch,
                    input_branch_factor=branch_factors[-1],
                    topk_init_method=topk_init_method,
                    topk_noise_level=topk_noise_level,
                    topk_type=topk_type,  # Pass the parameter
                    weight_transform=weight_transform,
                    topk_temperature=topk_temperature,  # Pass the temperature
                    topk_ultrafast=topk_ultrafast,  # Pass the ultrafast flag
                    topk_strategy=topk_strategy,
                    use_shunting=use_shunting,
                    reactivate=reactivate,
                    reactivation_init_m=reactivation_init_m,
                    reactivation_init_b=reactivation_init_b,
                    dbl_init_method=dbl_init_method,
                    reactivation_type=reactivation_type,
                    reactivation_strategy=reactivation_strategy,
                    blocklinear_strategy=blocklinear_strategy,
                    efficient_blocklinear=efficient_blocklinear,
                    layer_idx=0,
                    print_hooks=print_hooks,
                    use_noise=use_noise,
                    sigma=sigma,
                    rewiring_mode=rewiring_mode,
                    rewire_frequency=rewire_frequency,
                    synapses_per_branch=synapses_per_branch,
                    excitatory_target_density=excitatory_target_density,
                    inhibitory_target_density=inhibitory_target_density,
                    freeze_excitatory_connectivity=freeze_excitatory_connectivity,
                    freeze_inhibitory_connectivity=freeze_inhibitory_connectivity,
                    init_method=init_method,
                    weight_threshold=weight_threshold,
                    weight_init=weight_init,
                    input_noise=input_noise,
                    adaptive_initialization=adaptive_initialization,
                    branch_factors=self.branch_factors,  # Pass branch_factors
                    **kwargs
                )
            )
        else:
            branch_layers.append(
                DendriticBranchLayer(
                    output_dim=n_soma,
                    excitatory_input_dim=None,
                    excitatory_synapses_per_branch=None,
                    inhibitory_input_dim=None,
                    inhibitory_synapses_per_branch=None,
                    input_branch_factor=branch_factors[-1],
                    topk_init_method=topk_init_method,
                    topk_noise_level=topk_noise_level,
                    topk_type=topk_type,  # Pass the parameter
                    weight_transform=weight_transform,
                    topk_temperature=topk_temperature,  # Pass the temperature
                    topk_ultrafast=topk_ultrafast,  # Pass the ultrafast flag
                    topk_strategy=topk_strategy,
                    use_shunting=use_shunting,
                    reactivate=reactivate,
                    reactivation_init_m=reactivation_init_m,
                    reactivation_init_b=reactivation_init_b,
                    dbl_init_method=dbl_init_method,
                    reactivation_type=reactivation_type,
                    reactivation_strategy=reactivation_strategy,
                    blocklinear_strategy=blocklinear_strategy,
                    efficient_blocklinear=efficient_blocklinear,
                    layer_idx=0,
                    print_hooks=print_hooks,
                    use_noise=use_noise,
                    sigma=sigma,
                    rewiring_mode=rewiring_mode,
                    rewire_frequency=rewire_frequency,
                    synapses_per_branch=synapses_per_branch,
                    excitatory_target_density=excitatory_target_density,
                    inhibitory_target_density=inhibitory_target_density,
                    freeze_excitatory_connectivity=freeze_excitatory_connectivity,
                    freeze_inhibitory_connectivity=freeze_inhibitory_connectivity,
                    init_method=init_method,
                    weight_threshold=weight_threshold,
                    weight_init=weight_init,
                    input_noise=input_noise,
                    adaptive_initialization=adaptive_initialization,
                    branch_factors=self.branch_factors,  # Pass branch_factors
                    **kwargs
                )
            )

        self.branch_layers = nn.ModuleList(branch_layers)

        self.reactivate = reactivate
        self.layer_sizes = layer_sizes
        self.input_inhibitory = inhibitory_input_dim is not None
        self.n_soma = n_soma
        self.somatic_synapses = somatic_synapses
        self.efficient_blocklinear = efficient_blocklinear
        
        # Network-level rewiring parameters
        self.rewiring_mode = rewiring_mode
        self.rewire_frequency = rewire_frequency
        self.step_counter = 0
        self.freeze_all_connectivity = freeze_all_connectivity
        
        if type(rewire_frequency) is not int or rewire_frequency < 1:
            raise ValueError("rewire_frequency must be a positive integer")
        self.deepst_layers = []
        self.layer_types = []
        for kind, layer in self._connections():
            self.deepst_layers.append(layer)
            self.layer_types.append(kind)
        # Per-layer initialization rows are persisted on each child. Sum
        # them by owner at runtime, never use current masks as the baseline.
        self._capture_rewiring_state(self._layout(), ())

    def _connections(self):
        for branch in self.branch_layers:
            for kind, layer in (("excitatory", branch.branch_excitation),
                                ("inhibitory", branch.branch_inhibition)):
                if isinstance(layer, DeepstLinear):
                    yield kind, layer

    def _layout(self):
        return (MODES.index(self.rewiring_mode), self.rewire_frequency, self.n_soma,
                int(self.somatic_synapses), len(self.branch_factors), *self.branch_factors,
                *[v for kind, layer in self._connections()
                  for v in (int(kind == "inhibitory"), layer.out_features, layer.in_features)])

    def _check_saved_budgets(self, counts):
        if counts:
            raise RuntimeError("unexpected network budget metadata")

    def _separate_layers_by_type(self):
        return tuple([l for t, l in zip(self.layer_types, self.deepst_layers) if t == kind]
                     for kind in ("excitatory", "inhibitory"))

    def apply_rewiring(self, *, pending=None):
        """Validate every pool before changing any masks or newborn weights."""
        step = self.step_counter + 1
        name = f"DeepstNet step {step}"
        self._check_layout(self._layout(), name)
        if list(self._connections()) != list(zip(self.layer_types, self.deepst_layers)):
            raise RuntimeError(f"{name}: changed pool membership")
        frozen = self.freeze_all_connectivity or step % self.rewire_frequency != 0
        updates = []
        for kind, layers in zip(("E", "I"), self._separate_layers_by_type()):
            if not layers:
                continue
            pool = f"{name} {kind}"
            for layer in layers:
                layer._check_layout(layer._layout(), pool)
            if self.rewiring_mode == "constant_branch":
                for layer in layers:
                    updates.extend(layer.prepare_rewiring(frozen=frozen))
                continue
            groups = self.n_soma if self.rewiring_mode == "local" else 1
            budgets = [0] * groups
            for layer in layers:
                n = layer.out_features // groups
                for g in range(groups):
                    budgets[g] += sum(layer._budgets[g*n:(g+1)*n])
            updates.extend(prepare_pool(layers, budgets, pool, frozen=frozen))

        if pending is None:
            commit(updates)
            self.step_counter = step
        else:
            pending.append((self, updates))

    def decay_weights(self, weight_decay, weight_boosting=False):
        for branch_layer in self.branch_layers:
            branch_layer.decay_weights(weight_decay, weight_boosting)

    def forward(self, x, inhibitory_input=None):
        output = None
        for i in range(self.n_branch_layers + 1):
            # Store excitatory and inhibitory inputs for visualization if needed
            # The excitatory input for the current layer is always x
            if hasattr(self.branch_layers[i], "excitatory_input"):
                self.branch_layers[i].excitatory_input = x

            # The inhibitory input is whatever was passed in or None
            if hasattr(self.branch_layers[i], "inhibitory_input"):
                self.branch_layers[i].inhibitory_input = inhibitory_input

            output = self.branch_layers[i](x, inhibitory_input, output)
        return output

    def sum_weights(self, pruned=False):
        exc_total = 0
        if self.input_inhibitory:
            inh_total = 0

        n_layers = self.n_branch_layers + 1
        for i in range(n_layers):
            layer: DendriticBranchLayer = self.branch_layers[i]

            if layer.input_inhibitory and layer.input_excitatory:
                exc, inh = layer.get_pruned_weights() if pruned else layer.get_weights()
                exc_chunk = exc.chunk(self.n_soma, dim=0)
                inh_chunk = inh.chunk(self.n_soma, dim=0)

                exc_total = exc_total + torch.stack(
                    [chunk.sum(0) for chunk in exc_chunk], dim=0
                )
                inh_total = inh_total + torch.stack(
                    [chunk.sum(0) for chunk in inh_chunk], dim=0
                )

            elif layer.input_excitatory:
                exc = layer.get_pruned_weights() if pruned else layer.get_weights()
                exc_chunk = exc.chunk(self.n_soma, dim=0)
                exc_total = exc_total + torch.stack(
                    [chunk.sum(0) for chunk in exc_chunk], dim=0
                )

        if self.input_inhibitory:
            return exc_total, inh_total
        else:
            return exc_total

    def log_sum_weights(self, pruned=False):
        if self.input_inhibitory:
            exc_total, inh_total = self.sum_weights(pruned=pruned)
            return (exc_total + 1e-8).log(), (inh_total + 1e-8).log()
        else:
            exc_total = self.sum_weights(pruned=pruned)
            return (exc_total + 1e-8).log()


__all__ = ["DeepstNet"] 