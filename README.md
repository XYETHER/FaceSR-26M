# FaceSR 26M ✨

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/XYETHER/FaceSR-26M/blob/main/notebooks/FaceSR-26M-T4.ipynb)
![Tesla T4](https://img.shields.io/badge/Tesla-T4-76B900)
![2x Upscaling](https://img.shields.io/badge/upscaling-2x-7c3aed)
![safetensors](https://img.shields.io/badge/weights-safetensors-2563eb)
![Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)

2x upscaling and restoration for damaged live-action faces.

![Severe damage and FaceSR 26M reconstruction](previews/face-restoration-preview.jpg)

*Damaged input and final FaceSR 26M output. The model reconstructs plausible face details; some details are hallucinated, not recovered truth.*

## Files

- `FaceSR-26M.xyether`: complete T4 package.
- `FaceSR-26M-2x.safetensors`: weights without the runtime.
- `notebooks/FaceSR-26M-T4.ipynb`: Colab notebook.

## Run

[Open the Colab notebook](https://colab.research.google.com/github/XYETHER/FaceSR-26M/blob/main/notebooks/FaceSR-26M-T4.ipynb)

1. Open the notebook in Colab and choose **Tesla T4**.
2. Run the cell. It downloads the package from the GitHub release and checks its size and SHA-256.
3. Upload an image or video and run.

## Details

[Training, degradation, pruning, and model card](docs/MODEL_CARD.md) has the dataset and recovery details.

Code and docs: Apache-2.0. See `NOTICE.md` for credits and license scope.
