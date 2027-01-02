# Changes from `main`

**Encoding models** ([`encoding/`](../encoding/README.md))

- End-to-end training reads the training recordings of all 16,540 images. On `main`, a debugging setting was left in, which loaded the test recordings of 200 images instead.
- EEG and time axis are aligned before the 60–500 ms window is taken, and channels are matched by name. On `main`, the 300-point time axis was applied to 250-point recordings, which shifted the window.
- Correlations are averaged over 100 random splits of the test repetitions instead of 10.
- `--pretrained True` now loads the pretrained weights of CORnet-S. The released end-to-end CORnet-S encoders all started from random weights, also those in the folders `pretrained-True`. Table 1 uses the linearizing encoders and is not affected.
- New: scripts for Table 1 with fixed weights, noise ceilings and checks ([`encoding/table1_reproduction/`](../encoding/table1_reproduction)).

**Closed loop** ([`experiments/`](../experiments))

- The score table of Algorithms 1 and 2 is implemented in one place, [`value_table.py`](../experiments/value_table.py), and used by interactive search, generation and benchmarks. On `main`, the generation script drew the parents by the rewards of the last round only.
- Pool retrieval returns the images it selected. On `main`, the generation script did not map the index back after removing used images, and loaded other images.
- With EEG guidance, pool retrieval starts from the current parents. In the benchmark scripts on `main`, it started from the target image, which the method must not know.
- Crossover no longer overwrites its parents.
- Generation runs, the notebook and the real-time server no longer stop early. On `main`, a run stopped when the best reward rose by less than 0.0001, but continued when it did not rise at all.
- Benchmark: BO and CMA-ES search over embeddings of realistic length and use the given seed; DDPO samples with noise, which its gradient needs.
- Benchmark: DPOK and D3PO now run. The penalty of DPOK follows the [authors' code](https://github.com/google-research/google-research/tree/master/dpok); the image pairs and the loss of D3PO follow [its code](https://github.com/yk7333/d3po). Sampling, LoRA and update steps are shared with DDPO.
- New option: `--generator turbo` generates images with SDXL-Turbo, in the generation script and the real-time server. SDXL-Lightning stays the default ([details](generation.md#image-generator)).
- Benchmark: the images of each target are averaged first, so the reported standard deviations are across targets. The means do not change.
- New: [`image_metrics.py`](../experiments/image_metrics.py) computes the image metrics of Table 2.
- Removed: three early notebooks (`exp-heuristic_generation_eeg_latent`, `_image_latent` and `_psd_feature`), which need unpublished files (`diffusion_prior.py` and local data), and some unused functions and layer files. The notebooks are still on `main`.

**Setup and real-time experiment**

- [`prepare_assets.py`](../experiments/prepare_assets.py) downloads and prepares all inputs. The packages are listed in [`requirements.txt`](../requirements.txt).
- Server and client take their settings from the command line, start without errors and also run without EEG hardware.
- The real-time server no longer stops with an error when guidance starts, after 50 images.
- The real-time server does not show the images of the first round again. It still draws the parents by the rewards of the current round, not by the score table.

**Channel selection in the real-time experiment** ([`server/server_utils.py`](../server/server_utils.py), `convert_eeg`)

- What was wrong: to compute the semantic feature, the server passes 17 of the 64 recorded channels to ATM. On `main`, every channel index was one too high, so each input came from the next row of the recording. For example, O2 was read from the ECG row.
- What is fixed: the channels are now picked by name. P1 and P2 are not in the montage of the Neuracle cap, so PO5 and PO6 take their places.
- What it affects: the semantic feature of the mental-matching task. The sessions in the paper were recorded before this fix, so their similarity scores may be lower than with the correct channels. The PSD feature uses all 59 EEG channels, and the emotion task uses the ratings, so neither changes. The simulations do not use this code.

**New simulations** ([`rerun_v4/`](../rerun_v4/README.md)): encoders trained from scratch, the same number of images for every method, and a second encoder that scores the results independently.
