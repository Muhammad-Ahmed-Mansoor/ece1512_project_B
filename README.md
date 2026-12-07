# ECE1512 Project B: JPEG Restoration and Learned Image Compression

This project looks at two ways of getting better images out of fewer bits, using histopathology patches from the
ADPPatches dataset.

- **JPEG restoration** (`jpeg_restoration_notebook/`). We keep JPEG as it is and train a small residual CNN that
  cleans up the decoded image. The JPEG file doesn't change, so any gain in quality comes at no extra bitrate.
- **Learned compression** (`dnn_compression_notebook/`). We replace JPEG with a convolutional autoencoder whose
  latent is vector-quantized against a learned codebook, and then entropy-coded into a real, decodable bitstream.
  We compare it with JPEG on the same crops and run a set of ablations to see which design choices matter.

The compression notebook also brings the two parts together by applying the restoration CNN to JPEG on the
compression test crops, which gives a "JPEG + CNN" baseline to compare the learned codec against.

## Reproducing the Results

### Setup

We used Python 3.13 with a CUDA GPU (an NVIDIA RTX A1000 with 6 GB). From this folder:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install torchmetrics==1.4.1
```

The SSIM protocol we follow comes from the course's starter code. One part of it is that the five pixels around
the border of each image are left out before the SSIM map is averaged. The starter compression notebook checks our
SSIM against a reference implementation from torchmetrics, so torchmetrics needs to be installed, but it isn't
used for any of the numbers we report. Those all come from the notebooks' own PyTorch code.

We pin torchmetrics to version 1.4.1 because it's the newest release that still leaves out the border. From
version 1.4.2 onwards, torchmetrics pads each image and averages over the whole map, so the starter's check would
no longer agree with an implementation that follows the course protocol.

For reference, the other versions we used were torch 2.15.0, torchvision 0.29.2, numpy 2.5.5, Pillow 13.0.0,
pandas 3.1.2 and matplotlib 3.11.2.

### Data

Download the `data_1um_bicubic` folder of the ADPPatches dataset
(<https://huggingface.co/datasets/LeonYe/ADPPatches>) and place it next to the two notebook folders, as
`data_1um_bicubic/{train,val,test}/`. It comes with predefined splits of 12,616 training, 1,576 validation and
1,576 test RGB images, all 272×272. The restoration notebook checks that no image appears in two splits.

### Running the Notebooks

Run the two notebooks in order, each with **Run All** and with its own folder as the working directory (the
default in Jupyter and VS Code):

1. **`jpeg_restoration_notebook/JPEG_Restoration_Student.ipynb`** trains the restoration CNN, evaluates it on the
   test split and saves the tables and figures. It also writes `runs/spatial_only/best.pt`, which the compression
   notebook needs. This took about 27 minutes on our GPU.
2. **`dnn_compression_notebook/DNN_Compression_Student.ipynb`** trains and evaluates the baseline, then each
   ablation in turn, then runs the JPEG + CNN comparison, the summary of all models and the final figures. This
   took about 85 minutes.

All choices of settings and checkpoints were made on the validation split, and each model was evaluated once on
the test split. The restoration results reproduce exactly. Compression training on the GPU isn't fully
deterministic, so a rerun gives slightly different models (in our reruns, by up to about 0.5 dB in test PSNR).

## Results at a Glance

The full tables and figures are in the notebooks, so here we only go over the main findings. All the numbers
below are on the test split.

**JPEG restoration.** Across the five test qualities (Q 10, 15, 20, 25 and 30), the CNN improves on plain JPEG by
1.86 to 2.01 dB in PSNR and 0.040 to 0.060 in SSIM. Q15 and Q25 weren't used in training, and the gains there are
just as large, so the CNN carries over well to qualities it hasn't seen.

**Learned compression.** On 256 fixed 64×64 test crops, the baseline reaches 31.58 dB and an SSIM of 0.9106 at
1.09 bpp. How it compares with JPEG depends a lot on how the bits are counted:

- The starter's comparison counts the whole JPEG file, but its 625-byte header alone is 1.22 bpp on a crop this
  small. Under that rule every model looks far better than JPEG, which says more about the header than the codec.
- When we count only the compressed data on both sides, the baseline sits next to JPEG Q30 (1.06 bpp, 30.86 dB,
  SSIM 0.8640). At matched bitrates, every model is still above JPEG in both PSNR and SSIM.
- JPEG + CNN is a much tougher baseline. At matched bitrates it beats 7 of the 8 models in PSNR (32.64 dB against
  the baseline's 31.58 dB), and only the most compressed model is ahead. The learned codec still wins on SSIM
  for all 8 models.

| Model (one change from the baseline) | Test PSNR (dB) | Test SSIM | Payload bpp |
|---|---|---|---|
| baseline (rate weight 1e-4, straight-through, 256 codewords) | 31.58 | 0.9106 | 1.091 |
| rate weight 0 | 31.66 | 0.9114 | 1.088 |
| rate weight 0.001 | 31.60 | 0.9102 | 1.040 |
| rate weight 0.01 | 30.82 | 0.9022 | 0.789 |
| rate weight 0.03 | 29.49 | 0.8912 | 0.650 |
| rate weight 0.1 | 27.54 | 0.8593 | 0.465 |
| fully soft training (no straight-through) | 30.97 | 0.8996 | 0.947 |
| 64 codewords | 30.62 | 0.9001 | 0.842 |

What the ablations tell us:

- **Entropy coder.** For the baseline, keeping the best of zlib and context-based arithmetic coding for each image
  brings the rate down to 1.09 bpp, from 1.29 bpp with zlib alone. The model's own estimate (1.94 bpp) is far
  above what the real coder achieves.
- **Rate weight.** Raising λ trades quality for bits smoothly, from 1.09 bpp at 31.6 dB down to 0.46 bpp at
  27.5 dB, and the model uses fewer and fewer codewords (219 of 256 for the baseline, 43 at λ = 0.1). Between
  λ = 0 and the baseline's 1e-4 the differences are within run-to-run noise.
- **Quantization strategy.** Training fully soft lowers the bitrate but loses 0.6 dB against the baseline, and it
  falls below the curve traced by the rate-weight runs. The gap to that curve is consistent with the training
  curves, though small enough to be within run-to-run noise.
- **Codebook size.** Shrinking the codebook to 64 codewords also lowers the bitrate, but again lands below the
  rate-weight curve. This suggests that letting λ steer the model towards cheaper codewords works better than
  simply having fewer of them, although with a single run per setting the gap is within run-to-run noise.

The main figures are `dnn_compression_notebook/results/rate_rules_psnr_ssim.png` (quality against bitrate under
both rules), `dnn_compression_notebook/results/ablation_reconstructions.png` (what each model's reconstructions
look like) and `jpeg_restoration_notebook/runs/results/quality_curves.png`.

## More Details

### Folder Layout

| Path | Contents |
|---|---|
| `jpeg_restoration_notebook/JPEG_Restoration_Student.ipynb` | The restoration notebook |
| `jpeg_restoration_notebook/runs/spatial_only/` | The trained CNN (`best.pt`), its configuration and training history |
| `jpeg_restoration_notebook/runs/results/` | Restoration tables (CSV) and figures (PNG) |
| `dnn_compression_notebook/DNN_Compression_Student.ipynb` | The compression notebook: baseline, ablations, JPEG + CNN and the summary |
| `dnn_compression_notebook/runs/solution_<name>_<time>/` | One folder per model: `best.pt`, `best_arithmetic.pt`, training history, test metrics and the starter JPEG comparison |
| `dnn_compression_notebook/results/` | Compression tables (CSV) and figures (PNG) for all models |

### Metrics

Both notebooks compute PSNR and SSIM in plain PyTorch, on RGB images with values between 0 and 1. PSNR is
computed for each image and then averaged over the images. For SSIM we follow the protocol from the course's
starter code. It uses an 11×11 Gaussian window with σ = 1.5, the constants C1 = 0.01² and C2 = 0.03², and
population moments. Only the valid region of each image is used, which means the five pixels around the border
are left out. The SSIM map is averaged over the channels and pixels of each image, and then over the images.

### Restoration Settings

| Setting | Value |
|---|---|
| Model | A residual CNN with 32 channels and depth 5, which has 29,507 parameters. Its output is the JPEG image plus a predicted correction. |
| Training | L1 loss with AdamW at a learning rate of 2e-4 and a weight decay of 1e-4, a cosine schedule and mixed precision, for 3 epochs with a batch size of 16 |
| Crops | Random 256×256 crops with flips for training, and the centre 256×256 crop for validation and testing |
| JPEG | Pillow with 4:4:4 chroma (`subsampling=0`) and `optimize=False` |
| Qualities | Training uses Q 10, 20, 30, 40 and 50, with one chosen at random for each image. Testing uses Q 10, 15, 20, 25 and 30. |
| Checkpoint | The epoch with the highest restored validation PSNR |
| Seed | 42, with cuDNN in deterministic mode |

The qualitative figures use three test crops picked from the clean images by their pixel gradients. These are the
smoothest one, the busiest one, and one with a strong edge on a fairly calm background.

### Compression Settings

| Setting | Baseline value |
|---|---|
| Model | Width 64 and latent dimension 16, with one down-sampling level, so a 64×64 crop becomes a 32×32 grid of indices. The model has 195,987 parameters. |
| Codebook | 256 codewords of dimension 16, trained with straight-through quantization, which uses the hard codewords in the forward pass and the soft gradients in the backward pass |
| Warm start | 8 epochs of the continuous autoencoder, then a k-means initialization of the codebook and a temperature schedule set from the data |
| Training | The loss is the MSE plus the rate weight times the estimated bpp, with a rate weight of 1e-4. We use Adam at a learning rate of 2e-4, for 40 epochs with a batch size of 32. |
| Data | Seed 1512, with 1,024 training and 128 validation images cut into 64×64 crops, and 256 fixed test crops |
| Checkpoint | The epoch with the lowest validation loss, using hard quantization |
| JPEG | Pillow with 4:4:4 chroma and `optimize=False`, at Q 1, 10, 20, 30, 50, 70 and 90 on the same crops |

Each ablation copies the baseline settings, changes exactly one of them, resets the seed and goes through every
step the baseline did:

| Run name | Setting changed | Value |
|---|---|---|
| `rate_weight_0`, `rate_weight_0.001`, `rate_weight_0.01`, `rate_weight_0.03`, `rate_weight_0.1` | `rate_weight` | 0, 0.001, 0.01, 0.03, 0.1 |
| `straight_through_false` | `straight_through` | False |
| `codebook_64` | `codebook_size` | 64 |

### Entropy Coding and the Decoding Check

After training, the notebook counts how often each codeword index follows its left and upper neighbours, using
the training images only, and saves these tables with the weights as `best_arithmetic.pt`. Each image's `.ecvq`
file then stores whichever is smallest: zlib on the raw indices, or arithmetic coding with the left or the upper
context. To make sure the bitstream really works, every test image is compressed and decompressed, and the result
must equal the model's own reconstruction. The arithmetic streams must also decode back to exactly the indices
that were encoded.

### The Two Rate Rules

- **Starter rule** (`runs/solution_<name>_*/jpeg_comparison/summary.json`). The learned codec is charged for its
  compressed indices only, and JPEG for the complete file, headers included.
- **Payload rule** (`results/rate_rules_<name>.csv`). Both sides are charged for compressed data only, meaning the
  learned codec's indices and JPEG's entropy-coded scan data (the bytes after the start-of-scan segment, without
  the end-of-image marker). The JPEG files are the same as in the starter comparison, so only the bpp changes.

In both cases, bpp is 8 × total bytes divided by total pixels over the 256 test crops, and the shared model weights
aren't counted.

### JPEG + CNN

The compression notebook applies the restoration CNN to the decoded JPEG of every compression test crop, at the
same qualities and settings. The JPEG file is unchanged, so JPEG + CNN has exactly JPEG's bitrate under both
rules. As a check, its JPEG-only numbers must match the baseline's JPEG comparison. The CNN was trained on Q 10 to
50 and on 256×256 crops, so the results at Q1, Q70 and Q90 are outside its training range, and its zero-padded
borders matter more on 64×64 crops.

### Compression Outputs

| File | Contents |
|---|---|
| `runs/solution_<name>_*/test_metrics.json` | Test MSE, PSNR, SSIM and estimated bpp |
| `runs/solution_<name>_*/jpeg_comparison/` | The starter JPEG comparison: `summary.json`, per-image results, rate plots and a decoded example |
| `results/rate_rules_<name>.csv` | PSNR, SSIM and bpp under both rules, for the model and each JPEG quality |
| `results/entropy_coders_<name>.csv` | Estimated, zlib, arithmetic and final bpp for the same reconstructions |
| `results/codeword_usage_<name>.png` | How often each codeword is used over the test set |
| `results/jpeg_plus_cnn.csv` | JPEG and JPEG + CNN at each quality, with the bitrate under both rules |
| `results/model_test_metrics.csv` | One row per model: settings, selected epoch, metrics, rates, codewords used, and JPEG + CNN at the model's bitrate |
| `results/rate_rules_psnr_ssim.png` | PSNR and SSIM against bpp under both rules, for JPEG, JPEG + CNN and every model |
| `results/ablation_reconstructions.png` | Three test crops decoded by every model, beside the original and JPEG |
| `results/soft_vs_straight_through_curves.png` | Soft training loss and hard validation loss for the baseline and the fully soft run |
