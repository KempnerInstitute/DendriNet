"""Compare terminal learning signals on three inputs to the same dendritic tree."""

import math

import torch

from dendritic_modeling.networks.architectures.excitation_inhibition.dendritic.dendrinet import (
    DendriNet,
)
from dendritic_modeling.networks.architectures.excitation_inhibition.dendritic.dendrinet_config import (
    DendriNetConfig,
)
from dendritic_modeling.networks.architectures.excitation_inhibition.dendritic.reinitialization import (
    LogNormalReinitialization,
    LogOffset,
)
from dendritic_modeling.training.local_delivery import (
    activation_slope,
    coupling_ratios,
    expand_to_children,
    relative_resistance,
)


def example_tree():
    """Sixteen somata, four tanh parents per soma, two terminals per parent."""
    cues = list(range(16, 20))
    config = DendriNetConfig.from_kwargs(
        {
            "n_soma": 16,
            "branch_factors": [4, 2],
            "excitatory_input_dim": 20,
            "excitatory_synapses_per_branch": 20,
            "inhibitory_input_dim": 20,
            "inhibitory_synapses_per_branch": 20,
            "reactivate": False,
            "somatic_synapses": False,
            "use_shunting": True,
            "weight_transform": "exp",
            "use_noise": False,
            "topk_noise_level": 0.0,
            "topk_strategy": "none",
            "blocklinear_strategy": "none",
            "epsilon": 0.0,
            "level_overrides": [
                {
                    "depth": 2,
                    "excitatory_contacts": [[i, i + 8, *cues] for i in range(8)],
                    "inhibitory_contacts": [[i, i + 8] for i in range(8)],
                },
                {
                    "depth": 1,
                    "excitatory": False,
                    "inhibitory_contacts": [[i] for i in cues],
                    "activation": "tanh",
                },
            ],
        }
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(21)
        tree = DendriNet(config=config).double()
        tree.reinitialize(
            LogNormalReinitialization(
                synapse_log_sd=0.4,
                coupling_log_sd=0.25,
                log_offsets=[LogOffset(1, "inhibitory", math.log(3.0))],
            )
        )
    tree.branch_layers[1].set_branch_diagnostics(True)
    return tree


def example_inputs():
    """Change the sensory features or the selected parent from the first input."""
    z = torch.zeros(3, 8, dtype=torch.float64)
    z[1, 0], z[1, 1] = 1.75, -1.25
    cues = torch.eye(4, dtype=z.dtype)[[0, 0, 1]]
    sensory = torch.cat((z.exp(), (-z).exp()), dim=1)
    return torch.cat((sensory, cues), dim=1), torch.cat(
        (sensory, 4 * (1 - cues)), dim=1
    )


def terminal_signals(tree, excitation, inhibition):
    """Return the signal per terminal for a unit teaching signal at every soma."""
    terminals, _, somata = tree.forward_levels(excitation, inhibition)
    parent, soma = tree.branch_layers[1:]
    h = expand_to_children(relative_resistance(parent, inhibition), 2)
    slope = expand_to_children(activation_slope(parent), 2)
    coupling = coupling_ratios(parent).flatten() * expand_to_children(
        coupling_ratios(soma).flatten(), 2
    )
    exact = torch.autograd.grad(somata.sum(), terminals)[0]
    return {
        "broadcast": torch.ones_like(h),
        "resistance": h,
        "parent_slope": slope,
        "resistance_times_slope": h * slope,
        "full_path": coupling * h * slope,
        "autograd": exact.detach(),
    }


def main():
    signals = terminal_signals(example_tree(), *example_inputs())
    torch.testing.assert_close(
        signals["full_path"], signals["autograd"], rtol=1e-12, atol=1e-14
    )
    print("First terminal of the first neuron, with a unit somatic teaching signal")
    print(
        "input                 broadcast    h      slope    h*slope    full path    autograd"
    )
    for row, name in enumerate(("reference input", "changed features", "changed cue")):
        values = "  ".join(
            f"{signal[row, 0].item():8.5f}" for signal in signals.values()
        )
        print(f"{name:19s}{values}")
    print(
        f"Full path agrees with autograd for all {signals['autograd'].numel()} terminal signals."
    )


if __name__ == "__main__":
    main()
