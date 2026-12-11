# Local learning in branched neurons

These examples accompany *Shunting Inhibition and Dendritic Branching Shape Local
Credit Assignment*. They address three questions. How close does a teaching signal
shared within each neuron come to exact path credit on MNIST? How do inhibition
and nonlinear integration change the teaching signal assigned to a terminal
compartment? At a fixed number of updates, does it matter whether two perturbed
terminals share a parent?

Use the [DendriNet v0.4.0 source release](https://github.com/KempnerInstitute/DendriNet/releases/tag/v0.4.0)
for the experiments. The original analysis environment used Python 3.10,
PyTorch 2.9.1 and NumPy 2.2.6. Install DendriNet from its tag in a separate
environment and run the following commands from this directory or from the
unpacked example bundle.

```sh
python -m pip install 'git+https://github.com/KempnerInstitute/DendriNet.git@v0.4.0'
```

## A teaching signal shared within each neuron

Each MNIST configuration trains 128 neurons with shunting inhibition and a
two-level dendritic tree. In one condition each neuron broadcasts its own
somatic error to its compartments. The other weights that error by the
derivatives along each dendritic path. Both configurations use the same seed
(50300), initial model and validation-selected learning-rate multiplier.
Only the input and output directories have been changed from the saved runs.
Each command trains one model for 180 epochs.

```sh
dendritic-train configs/mnist_neuron_shared.yaml
dendritic-train configs/mnist_exact_path.yaml
```

To use an existing MNIST cache, pass `--data_dir /path/to/data-root`.
DendriNet reads the raw files in `/path/to/data-root/datasets/mnist/MNIST/raw/`.
Add `--validate-only` to construct the model, data loaders and trainer.
To recover the two plotted means over ten seeds from the saved test
accuracies, run the replay below.

## What inhibition and the parent response contribute

```sh
python analysis/branch_delivery.py
```

The demonstration uses the study's four-parent tree with two terminal
compartments per parent. Three inputs change either the sensory features or
the cue selecting the branch. Giving each soma a teaching signal of one
makes the signal assigned to each terminal equal to its delivery gain.
The script prints the resistance ratio left by inhibition (`h`), the slope
of the parent's voltage-to-output function, and their product. It then
includes both dendritic coupling factors and compares the result with the
autograd derivative at every terminal. This fixed-input calculation checks
the mechanism at initialization. The learning curves in the paper come
from separate trained populations.

## Do the perturbed terminals share a parent?

```sh
python analysis/replay.py local-learning-example-data.zip
```

The replay reads replicate-level measurements from the accompanying data ZIP.
It first recovers the arithmetic mean MNIST test accuracy for each rule. It
then uses the library to build two dictionaries of 64 orthonormal directions
on 128 terminals. Each direction perturbs two terminals of one neuron.
Within-parent pairs are (0, 1), (2, 3), (4, 5) and (6, 7). Moving the
pairing by one terminal gives the cross-parent control, including (7, 0).

For each probe budget, the script pairs the two trained conditions by
evaluation seed and computes their geometric-mean test error ratio and
a 95% paired bootstrap interval. Error is mean squared prediction error
normalized by target variance (NMSE). A ratio above one favors sibling
pairs. Four and sixteen draws are the perturbation conditions. The
exact-projection comparison uses the same two dictionaries with access
to the exact terminal gradient. All three comparisons used 4,096 updates,
and the proximal, somatic and readout parameters received exact updates.
The analysis uses the selected-rate policy once per seed. The common-rate
rows in these source tables refer to the same fits.

The [source manifest](reproducibility/sources.json) identifies the input
tables, original MNIST runs, generation software and file checksums. The
standalone example ZIP includes the small data ZIP. When using a source
checkout, pass the data ZIP's path to the replay command.
