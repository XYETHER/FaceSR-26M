# FaceSR 26M model card

Public release, dated 2026-12-27.

## Release artifacts

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `FaceSR-26M.xyether` | 60,963,392 | `5b5eb64b0de82b65491c9d8bd08cf7455c684e15989338ac13e763812e779e26` |
| `FaceSR-26M-2x.safetensors` | 51,179,638 | `21b4e5600d01275542ba35a3d42b461069256edc0641756f0f242327d6046041` |

The safetensors file is the final 26M weights from `experiments/020-prune-face/final-26M/MoRE-SR-Face-Pruned26M-2x.safetensors`.

## Model

- Standalone 2x upscaling and face restoration for damaged live-action footage.
- 25,580,475 parameters (25.58M).
- Package group: `face.*`, 215 float16 tensors.
- One encoder/decoder network with low-resolution attention and skip connections.
- No router and no expert selection.

## Dataset and degradation

- Source training data: 8,084 FaceUp plain photos.
- FaceUp dataset maker: Helaman.

The source GPU degradation recipe is:

```text
high-res -> optical blur -> resampling cycles -> 1-3 JPEG cycles
-> sharpening artifacts -> detail-preserving 2x downscale
```


## Training and pruning

- Teacher: Steady700, 80.9M weights; not bundled.
- Seven accepted pruning cuts: r1, r2, r2b, r3, h1, h2, and h3.
- Recovery: 2,500 + 4,000 steps.
- Final model: `final-26M`, run step 4,000.
- Training used FaceUp faces only and no critic for the final model.
- The release repacks the existing final weights; it does not perform another training or pruning run.

## Runtime

- Tesla T4 package (`sm_75`).
- The notebook exposes 2x/4x/8x and 1-3 passes; the release package is named `FaceSR-26M`.

## Checks and recorded results

- Package size, hash, tensor count, and parameter count were verified in the source release audit.
- Recorded speed: 94 FPS network-only on RTX 5070 Ti, TensorRT FP16, at 960x544 to 1920x1088.
- Recorded T4 whole-video result: 5.96 FPS for 1080p to 4K HEVC, including read and write.
- These speed figures were not re-run for this repo split.

Face restoration can hallucinate plausible details when the input is severely damaged. The preview shows that behavior rather than treating generated details as recovered truth. In narrow, heavily damaged eyes, pale iris reflections can become darker; this is recorded in the source model card.

## Preview and rights

`previews/face-restoration-preview.jpg` is cropped from a source evaluation sheet. It shows a severely damaged input and the final FaceSR 26M output. See `NOTICE.md` for credits and license scope.

<img src="https://cdn.simpleicons.org/mistralai/FA520F" alt="Mistral AI" width="16" height="16" /> made with NemoCHONK nano
