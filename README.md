# Self-Supervised Uncertainty Estimation For Super-Resolution of Satellite Images

**Zhe Zheng · Valéry Dewil · Pablo Arias**  
UAI 2026 · [Paper](https://proceedings.mlr.press/v337/zheng26a.html) · [PDF](https://raw.githubusercontent.com/mlresearch/v337/main/assets/zheng26a/zheng26a.pdf)  · [Poster](assets/UAI_Poster_self_supervised_uncertainty.pdf) · [Pretrained Model](#data-and-pretrained-models) [Evaluation](#evaluate-a-checkpoint) · [Citation](#citation)

**Can we learn where a super-resolved image is likely to be wrong without ever seeing a high-resolution target in the self-supervised training setting?**

Given a burst of noisy, low-resolution satellite images of the same scene, our method reconstructs a **2× super-resolved image** and estimates **pixel-wise uncertainty**. 
During training, one frame is held out as a self-supervised target for learning both the reconstruction and its uncertainty.

![Four low-resolution observations, self-supervised and supervised reconstructions with uncertainty maps, ground truth, reconstruction error, and a coverage plot.](assets/skysat-synthetic.png)

*Figure 1 from the paper. The lower row compares the predicted uncertainty maps with the error of the self-supervised reconstruction. The plot tests calibration across the dataset. For example, a 90% interval should contain the true pixel value about 90% of the time.*

**Using this code.** This repository covers synthetic bursts generated from SkySat L1B imagery. With a compatible checkpoint and test arrays, you can save reconstructions and uncertainty maps as TIFF files and compute PSNR. The real SkySat L1A experiments and the coverage tests are described in the paper.

## How it works

<p align="center">
  <img src="assets/training.png" width="600" alt="The network fuses the non-reference frames. A random shift selects the high-resolution pixels compared with the reference frame in the Gaussian loss.">
</p>

1. **Hold out a frame.** We use the first frame as the reference for motion estimation and as the training target. The reconstruction network fuses information from the remaining frames.
2. **Vary the sampling grid.** At 2× super-resolution, a fixed downsampling grid would supervise just one pixel in each 2×2 block. A random shift lets all four positions receive supervision over training.
3. **Learn the reconstruction and its uncertainty together.** We project the predicted mean and variance onto the reference grid. A Gaussian negative log-likelihood compares the prediction with the held-out observation, accounting for its noise variance.

Under the observation model in the paper, the expected loss is minimized by the posterior mean and pixel-wise posterior variance. The implementation predicts the high-frequency detail component and its log variance. The full image is reconstructed by adding to the predicted detail component an aligned and upsampled base component (which is not done by network).

## Results on synthetic SkySat bursts

The self-supervised model comes within 0.2 dB of supervised training under both noise models. The supervised model has lower expected calibration error (ECE) in both cases.

| Observation noise | Training | PSNR (dB) ↑ | Variance RMSE (×10⁻⁵) ↓ | ECE ↓ |
| --- | --- | ---: | ---: | ---: |
| Additive white Gaussian | Self-supervised | 54.05 | 2.50 | 0.040 |
| Additive white Gaussian | Supervised | 54.24 | 2.51 | 0.020 |
| Signal-dependent | Self-supervised | 54.69 | 1.53 | 0.040 |
| Signal-dependent | Supervised | 54.67 | 1.86 | 0.019 |

*Results from [Table 1 of the paper](https://proceedings.mlr.press/v337/zheng26a.html). The example below runs on five bursts and computes PSNR only.*

## Setup

From the repository root, install the Python dependencies in a fresh environment and check that the evaluation script imports successfully.

### Install dependencies
```bash
python -m pip install -r requirements.txt
python -m pip check
python eval_simulated.py --help
python simulated_data_self_uncer.py --help
```

### Troubleshooting: macOS (Apple Silicon)
The scripts use [iio](https://pypi.org/project/iio/) for read/write images. 
It requires several native image libraries. If the installation fails with
missing headers such as `png.h`, install the dependencies `libpng jpeg-turbo libtiff webp`.

Then specify the Homebrew include and library paths during installation:

```bash
env CPPFLAGS="-I/opt/homebrew/include" \
    LDFLAGS="-L/opt/homebrew/lib" \
    python -m pip install -r requirements.txt
```

## Data and pretrained models

The synthetic dataset is not included in this repository.

We provide a pretrained model for self-supervised multi-image
super-resolution with uncertainty estimation under
signal-dependent noise.


To download the checkpoint, run the following commands from the
repository root:

```bash
mkdir -p checkpoints/self_signal_dependent

curl -fL https://github.com/d-zhe/self-supervised-misr-with-uncertainty/releases/download/v0.1.0/self_signal_dependent.pth.tar \
    -o checkpoints/self_signal_dependent/best_checkpoint.pth.tar
```

## Evaluate a checkpoint

Place the checkpoint at `checkpoints/awgn/best_checkpoint.pth.tar` and the test files in `data/test/`. You can change both locations in the command below.

| File in `data/test/` | Contents |
| --- | --- |
| `testLR_ME.npy` | Clean low-resolution bursts, shape `[B, T, H, W]` |
| `testHR_ME.npy` | High-resolution references, shape `[B, 2H, 2W]` |
| `testshift_ME.npy` | Frame shifts, shape `[B, T, 2]` |
| `test_expojit.npy` | Exposure factors, typically `[B, T, 1, 1]` |
| `test_numim.npy` | Number of valid frames in each burst |

Here `B` is the number of bursts and `T` is the maximum number of frames. The loader divides both image arrays by 3400. High-resolution references are required for this evaluation script, including its intensity correction and PSNR calculation.

Run the first five bursts on CPU with artifical signal dependent noise.

```bash
python eval_simulated.py \
  --checkpoint_path checkpoints \
  --folder_name self_signal_dependent \
  --test_datapath data/test \
  --noise_model signal_dependent \
  --device cpu \
  --max_bursts 5 \
  --output-dir outputs/signal_dependent_5
```

### Key evaluation arguments

| Argument | Description |
| --- | --- |
| `--checkpoint_path` and `--folder_name` | The evaluator loads `<checkpoint_path>/<folder_name>/best_checkpoint.pth.tar`. Here, `awgn` is the checkpoint subdirectory. |
| `--noise_model` | Choose `awgn` or `signal_dependent` to add noise to clean observations. Use `precomputed` to read noisy observations from `testLR_ME_noisy.npy` instead. |
| `--noise_level` | AWGN standard deviation in the original intensity units. Omit this argument for other noise models. |
| `--max_bursts` | Evaluate only the first N bursts. Omit this argument to evaluate the full test set. |

Choose a checkpoint trained for the noise model you want to evaluate. Run `python eval_simulated.py --help` for all options.

### Reading the outputs

| File in `outputs/awgn_5/` | Contents |
| --- | --- |
| `img_*.tif` | Super-resolved image after intensity correction |
| `uncer_*.tif` | Predicted **standard deviation** of the detail component |
| `PSNR_expojit.npy` | One PSNR value per burst |
| `metric.txt` | Mean PSNR appended for each run |

The evaluator crops a four-pixel border and rescales the reconstruction to match the total intensity of the cropped high-resolution reference before saving it and computing PSNR. The uncertainty map stays on the original normalized scale. Account for this difference when comparing the saved maps with reconstruction errors.

## Synthetic training

The training script uses a pretrained motion estimator (`FNet`) and jointly optimizes the motion estimator, encoder, and decoder. It supports AWGN and signal-dependent noise.

Place the training and validation arrays in the same directory (`--data_path`). Use disjoint sets of bursts for the two splits.

| Array | Training | Validation |
| --- | --- | --- |
| Low-resolution bursts | `trainLR_ME.npy` | `valLR_ME.npy` |
| Frame shifts | `trainshift_ME.npy` | `valshift_ME.npy` |
| Exposure factors | `traincoeff_ME.npy` | `val_expojit.npy` |
| Valid frame counts | Unused | `val_numim.npy` |

Training samples 4–15 frames from the first 15 frames of each burst. In this AWGN example, the noise level varies across training batches and stays fixed during validation.

```bash
python simulated_data_self_uncer.py \
  --data_path data/synthetic \
  --FNet_pretrained checkpoints/fnet.pth.tar \
  --pretrained_checkpoint checkpoints/pretrained_checkpoint.pth.tar \
  --run_id awgn_example \
  --noise_model awgn \
  --noise_range 5 18 \
  --val_noise_level 10  \
  --decoder_only 0
```

### Key training arguments

| Argument | Description |
| --- | --- |
| `--run_id` | Use a new ID for each experiment. If the run already has a `latest_checkpoint.pth.tar`, training resumes automatically. |
| `--FNet_pretrained` | Path to the weights used to initialize the motion estimator for a new joint training run. The parser requires this argument in both training modes. |
| `--decoder_only` | By default (`0`), train FNet, the encoder, and the decoder jointly. Set to `1` to freeze FNet and the encoder and train only the decoder. |
| `--pretrained_checkpoint` | For a new decoder-only run, load both FNet and encoder weights from this checkpoint. The joint training example above ignores this argument. |
| `--noise_range` | Sample one AWGN standard deviation uniformly per training batch, between 2 and 15 in this example. |
| `--val_noise_level` | Fix the AWGN standard deviation during validation, here at 10. |

Both noise settings use the original image intensity units. Run `python simulated_data_self_uncer.py --help` for all options.

## Citation

```bibtex
@inproceedings{pmlr-v337-zheng26a,
  title     = {Self-Supervised Uncertainty Estimation For Super-Resolution of Satellite Images},
  author    = {Zheng, Zhe and Dewil, Val\'{e}ry and Arias, Pablo},
  booktitle = {Proceedings of the 42nd Conference on Uncertainty in Artificial Intelligence},
  series    = {Proceedings of Machine Learning Research},
  volume    = {337},
  pages     = {8238--8252},
  year      = {2026},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v337/zheng26a.html}
}
```
