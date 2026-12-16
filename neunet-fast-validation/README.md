# NEUNET Fast Validation 2.0.0

Targeted validation of the corrected neuron-sensitivity framework. This is a standalone research companion, not a replacement for the existing annstat package. It does not retrain ImageNet, BERT, or deep networks. Its fixed-feature, multi-output regression has an analytically known population sensitivity and diagonal Hessian; results cannot be interpreted as full-parameter neural-network IFB or proof of general FDR validity.

## Install and run

```bash
python -m pip install -e .
neunet-fast --mode self-test
neunet-fast --mode audit --n 5000 --K 2000 --B 4999 --reps 10 --out runs/audit
neunet-fast --mode scaling --n 1000 --B 4999 --reps 3 --out runs/scaling
```

On Kaggle, choose two CUDA GPUs and enable Internet for cloning this public repository. Existing Kaggle PyTorch installation can be used. From the repository's `neunet-fast-validation` directory, install with `python -m pip install -e .`, then run:

```bash
neunet-fast --mode dual --n 5000 --K 2000 --B 4999 --reps 10 --out /kaggle/working/neunet_fast
```

GPU 0 executes the oracle audit (Multinomial IFB, Gaussian multiplier IFB, normal IFB, direct-score bootstrap); GPU 1 measures scaling for K=100,500,1000,1500,2000, with 3 independent repetitions per size. GPU calculations use FP64. CPU data preparation is shared by the operating system, not synchronized across workers. CUDA execution has not been tested locally. A longer run can use `--reps 30` or `--B 9999`. CPU and GPU random streams need not match bitwise. No time guarantee. No external datasets or pretrained weights required.

Run independent scenarios by varying `--rho` (0, 0.3, 0.7), `--effect` (0.15, 0.3, 0.5), and `--seed`, using different output directories. Each replicate is saved in CSV. The summary contains replicate means and Monte Carlo standard errors; FDP_mean estimates FDR. Wald coverage is marginal for valid units, not simultaneous coverage. Both directions use separate BY families; they are not a combined guarantee. A nonzero Monte Carlo p-value floor does not itself prove calibration. The metadata includes the minimum feasible BY rejection rank. Do not select thresholds after viewing results and then claim pre-specified error control.

The synthetic model uses iid rows with dependent coordinates, known unit-level estimands, and a fitted diagonal-Hessian head. For a unit, H is a bounded scalar feature with E[H^2]=1; Y=H w+noise with independent centered uniform noise of variance 1. Under half squared loss, normalized sensitivity is w^2. The full influence function accounts for fitted w, unlike the direct-score comparator. All units share resampling weights. The bootstrap uses a fixed original studentizer. It is not exact retraining or nested prepivoting.

Outputs: `replicates.csv`, `summary.csv`, `timing.csv`, `metadata.json`, plus worker logs/status for dual mode. CPU memory is sampled process RSS (10 ms, may miss brief peaks); CUDA memory is peak allocated tensors, not total device usage. Measurements are specific to hardware and code. Runs overwrite files in their output subdirectory; choose new directories for independent runs. Do not interpret an incomplete run as a finished experiment.

See `COMPLEXITY.md` for analytical operation counts and why expensive experiments are excluded. These arguments justify a computationally motivated scope, not the empirical validity of omitted experiments. The earlier conditional CNN/ResNet experiments remain optional in the original validation package; this standalone fast edition deliberately excludes them. No publication or journal acceptance guarantee.
