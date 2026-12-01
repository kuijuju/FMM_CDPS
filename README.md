# Approximate Bayesian inversion from geophysical data using flow maps

This code trains a flow map on synthetic 2-D acoustic impedance fields and uses the learned prior in two inverse problems. The linear experiment conditions on impedance along a vertical well and an inclined well. The nonlinear experiment conditions on seven seismic traces through a reflectivity and wavelet-convolution forward model. The analytical comparison scripts examine velocity and impedance trajectories for the linear problem.

## Environment

Training uses PyTorch, CUDA and the NCCL distributed backend. Install a CUDA-enabled build of PyTorch and a matching torchvision build for your system. Install the remaining Python packages with

```bash
python -m pip install numpy scipy matplotlib einops tqdm scikit-image ipdb
```

The model wrappers initialize a CUDA random-number generator. Use a visible NVIDIA GPU for model execution. Some experiment scripts explicitly select the second or third visible GPU. Check the `device` assignment before running those scripts on a single GPU.

## Input files

Paths below are relative to the directory containing this README. The archive contains source code. Supply the impedance tensors, model weights and experiment-specific auxiliary tensors separately.

| Location | Contents expected by the code |
| --- | --- |
| `data/synthetic_data_new/Univariate_TI/TI/` | One normalized impedance tensor per file. Training uses `0.pt` through `4499.pt`. The test reference is `4500.pt`. The sampling helper also reads training indices from 0 through 255. |
| `data/compare/` | Prior covariance (`covariance_TI.pt`) and training mean (`X_mean_training_data_1024.pt`) loaded by the linear comparison scripts. |
| `data/` | Initial noise (`noise_100_1_64_64.pt`), analytical reference tensors and, for some experiments, auxiliary tensors loaded directly from this directory. |
| `data/lr25_epoch545/`, `data/lr2_test_epoch49/`, `data/original_fmm_compare/` | Experiment-specific error covariance and bias tables. Some comparison scripts also load previously computed predictions. See the file names in the selected script. |
| `output/checkpoints/FMM_inversion/` | Model state dictionaries. Each sampling script specifies its expected checkpoint subdirectory and filename. |

The loaders accept a tensor of shape `[64, 64]` or `[1, 64, 64]` and cast it to float32. Inputs must already be normalized. The sampling scripts generally convert normalized impedance back to physical units as `Ip = x * 1.0271311 + 8.1403867`. Use tensors prepared with the scaling of the selected checkpoint.

## Train the impedance prior

From the project root, with the 4,500 training tensors in place, run on one GPU with

```bash
torchrun --standalone --nproc_per_node=1 driver_inversion_FMM.py
```

For four visible GPUs, use

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 driver_inversion_FMM.py
```

The driver uses a fixed split of 4,275 training and 225 validation samples, AdamW, a learning rate of `2e-4`, a batch size of 16 **per process**, and 2,000 epochs. It records the objective, validation histogram KL divergence and spatial mean/standard-deviation errors after each epoch. Training metrics and loss plots go to `RESULT_DIR`. The driver saves `final_model_epoch_2000.pth` in `CHECKPOINT_DIR` after training. Both directories are defined near the top of the driver. Sampling defaults reference separate experimental checkpoints.

## Evaluate and sample

| Entry point | Experiment and prerequisites |
| --- | --- |
| `evaluate_compare_fmm_unconditional.py` | Evaluates unconditional samples from checkpoints matching `output/checkpoints/FMM_inversion/compare_fmm/fmm_model_epoch_*.pth`. Generates initial noise internally and writes a table of means and standard deviations next to the checkpoints. |
| `sample_FMM_linear_new_analytical_bt_xt.py` | Compares learned and analytical velocity and impedance trajectories under two-well conditioning. Uses the epoch-545 checkpoint, prior statistics, initial noise and the 31-point error tables. Can replot a saved trajectory file with `--trajectory-data`. |
| `sample_FMM_linear.py` | Runs the epoch-1000 comparison with two wells and a 101-point time grid. |
| `sample_FMM_linear_analytical.py` | Earlier two-well experiment for the epoch-545 checkpoint, including velocity and well-statistic plots. |
| `sample_FMM_nonlinear.py` | Seismic likelihood guidance at zero-based trace indices 0, 10, 20, 30, 40, 50 and 60. The driver currently requests 500 realizations on 31 time points (30 updates). |
| `sample_FMM_unconditional_linear_analytical.py` | Earlier unconditional sampling and analytical plotting script. Its semivariogram routine is an external dependency and several plotting blocks require repair. |

For a short evaluation of one available comparison checkpoint, run

```bash
python evaluate_compare_fmm_unconditional.py --limit 1 --num-samples 8 --batch-size 1 --device cuda:0
```

Before running the nonlinear experiment, match the error tables to the model and time grid and provide at least one initial noise field per realization. The default table filenames indicate 21 time points, and the noise filename indicates 100 fields. Several research scripts contain interactive `ipdb.set_trace()` calls and expect existing figure directories. These scripts need attention before unattended reproduction.

## Code layout

- `DiffSeg/` contains the U-Net, flow-map training objective and sampling routines.
- `utils_sr/` contains tensor loaders, the seismic forward operator, analytical comparisons, posterior metrics and plotting functions.
- `practice/` contains supplementary plotting and checkpoint-comparison scripts.

The original repository credits [flow_map_matching](https://github.com/nmboffi/flow_map_matching_public) as a code base.
Currently, the training dataset for the Diffusion model are available under request (contact me at zhoulin_geo@126.com)
