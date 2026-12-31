# Weights and data

The script below downloads the Subject 1 weights and the 200 THINGS-EEG2 test images, and computes the EEG feature of each target image:

```bash
python experiments/prepare_assets.py
```

If you already have the THINGS-EEG2 image set, add `--images /path/to/images_set` (folder, `.zip` or `.tar.gz`) to skip the 778 MB image download.

| Created | Content |
|:--------|:--------|
| `checkpoints/encoding/sub-01/alexnet/model_state_dict.pt` | Image-to-EEG encoder (end-to-end fine-tuned AlexNet) |
| `checkpoints/eeg_encoder/sub-01/ATM_S_reconstruction_scale_0_1000_40.pth` | ATM-S, EEG to CLIP-space feature |
| `test_images/` | 200 test images in one folder |
| `data/clip_embed/` | Target EEG feature of each test image |

The generation scripts also fetch SDXL, SDXL-Lightning, IP-Adapter and OpenCLIP ViT-H-14 from Hugging Face on their first run (about 20 GB in total). `--generator turbo` fetches another 5 GB.
Set `HF_ENDPOINT` to use a mirror for all of these downloads.

Weights for the other subjects are in the same dataset, 🤗 [LidongYang/Mindpilot](https://huggingface.co/datasets/LidongYang/Mindpilot).

**Linear encoder.** The released encoder is a pretrained AlexNet with a linear output layer, fine-tuned as a whole. It is not the linearizing AlexNet of Table 1, whose network is fixed. To use the latter, train it with [`rerun_v4/`](../rerun_v4/README.md), replace the two checkpoints above by links to `<output_dir>/models/encoder/sub-01_alexnet_linear.pt` and `<output_dir>/models/atms/sub-01_alexnet_linear.pt`, delete `data/clip_embed/` and run `prepare_assets.py` again. The scripts detect the encoder type. It needs 7 GB more GPU memory.

## External datasets

| Dataset | Description | Download |
|:-------:|:------------|:---------|
| **THINGS-EEG2** | Natural images with EEG responses | [OSF](https://osf.io/3jk45/) |
| **ArtPhoto** | Artistic photographs with emotion ratings | [ImageEmotion](https://www.imageemotion.org) |
| **GAPED** | Geneva Affective Picture Database | [UNIGE](https://www.unige.ch/cisa/research/materials-and-online-research/research-material/) |
| **EmoSet** | Large-scale emotion dataset | [VCC Tech](https://vcc.tech/EmoSet) |
