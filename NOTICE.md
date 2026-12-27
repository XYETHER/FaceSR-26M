# Notices and credits

Public release.

## License scope

Original release code and documentation by Xyether are licensed under Apache-2.0. See `LICENSE`.

Model weights, dataset-derived material, and preview images are not automatically covered by that license.

## Model and dataset rights

- FaceSR 26M was pruned from the MoRE-SR face model (Steady700) and recovered on FaceUp plain photos, per the source records.
- The source training set contains 8,084 photos after exclusions.
- Steady700 and the other source models are not bundled.
- Preview images are cropped from source evaluation sheets.

This notice is not a legal conclusion.

## Credits

- MoRE-SR project (Xyether): source architecture, face models, training pipeline, and pruning work.
- GFPGAN (TencentARC/GFPGAN, Apache-2.0): face-restoration ideas used in source training. No GFPGAN code or weights are bundled.
- FaceUp dataset: plain photos used for source training and evaluation, per the source records. Dataset maker: Helaman.
