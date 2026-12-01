# Approximate Bayesian inversion from geophysical data using flow maps

This code trains a flow map on synthetic 2D acoustic impedance fields and uses the learned prior in two inverse problems. The linear experiment conditions on impedance along a vertical well and an inclined well. The nonlinear experiment conditions on seven seismic traces through a reflectivity and wavelet-convolution forward model. The analytical comparison scripts examine velocity and impedance trajectories for the linear problem.

## Environment

Training uses PyTorch, CUDA and the NCCL distributed backend. Install a CUDA-enabled build of PyTorch and a matching torchvision build for your system. Install the remaining Python packages with

```bash
python -m pip install numpy scipy matplotlib einops tqdm scikit-image
```

The model wrappers initialize a CUDA random-number generator. Use a visible NVIDIA GPU for model execution. Some experiment scripts explicitly select the second or third visible GPU. Check the `device` assignment before running those scripts on a single GPU.

## Input files

Paths below are relative to the directory containing this README. The archive contains source code. Supply the impedance tensors, model weights and experiment-specific auxiliary tensors separately.

| Location | Contents expected by the code |
| --- | --- |
| `data/synthetic_data_new/Univariate_TI/TI/` | One normalized impedance tensor per file. |
| `data/compare/` | Prior covariance (`covariance_TI.pt`) and training mean (`X_mean_training_data_1024.pt`) loaded by the linear comparison scripts. |
| `data/lr2_epoch545/` | Experiment-specific error covariance and bias tables.|
| `output/checkpoints/` | Saved model. |

The loaders accept a tensor of shape `[64, 64]` or `[1, 64, 64]` and cast it to float32. Inputs must already be normalized. Use tensors prepared with the scaling of the selected checkpoint.

## Train the impedance prior

From the project root, with the 4,500 training tensors in place, run on one GPU with

```bash
torchrun --standalone --nproc_per_node=1 driver_inversion_FMM.py
```

For four visible GPUs, use

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 driver_inversion_FMM.py
```

The driver uses a fixed split of 4,275 training and 225 validation samples, AdamW, a learning rate of `2e-4`, a batch size of 16, and 2,000 epochs. It records the objective, validation histogram KL divergence and spatial mean/standard-deviation errors.

## Evaluate and sample

| Entry point | Experiment and prerequisites |
| --- | --- |
| `evaluate_compare_fmm_unconditional.py` | Evaluates unconditional samples from checkpoints. Generates initial noise internally and writes a table of means and standard deviations next to the checkpoints. |
| `sample_FMM_linear.py` | Runs the epoch-545 experiment with two wells under linear conditioning. |
| `sample_FMM_nonlinear.py` | Seismic likelihood guidance at zero-based trace indices 0, 10, 20, 30, 40, 50 and 60 under nonlinear conditioning. |
| `sample_FMM_linear_analytical.py` | Compare to linear analytical sampling. |
| `sample_FMM_unconditional_linear_analytical.py` |  Compare to unconditional analytical sampling. |

For a short evaluation of one available comparison checkpoint, run

```bash
python evaluate_compare_fmm_unconditional.py --limit 1 --num-samples 8 --batch-size 1 --device cuda:0
```

Before running the nonlinear experiment, match the error model and sample stesps. The default table filenames indicate 31 time points. Several research scripts contain the expected existing figure directories. These scripts need attention before unattended reproduction.

## Code layout

- `DiffSeg/` contains the U-Net, flow-map training objective and sampling routines.
- `utils_sr/` contains tensor loaders, the seismic forward operator, analytical comparisons, posterior metrics and plotting functions.
- `practice/` contains supplementary plotting and checkpoint-comparison scripts.

The original repository credits [flow_map_matching](https://github.com/nmboffi/flow_map_matching_public) as a code base.
Currently, the training dataset for the Diffusion model are available under request (contact me at zhoulin_geo@126.com)
