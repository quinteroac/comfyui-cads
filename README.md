# comfyui-cads

CADS (condition-annealed sampling, [Sadat et al. 2024](https://arxiv.org/abs/2310.17347)) for ComfyUI: images from one prompt that differ in framing and scene, not only in details.

While the noise is high, each image reads the prompt mixed with noise of its own seed; from 90% of the starting noise down the prompt is clean again. The prompt keeps its mean and spread, so only its direction changes.

## Node

**CADS (Condition-Annealed Sampling)** (`CADSModelPatch`, category `advanced/model`): MODEL → MODEL, put it before the sampler.

| Input | |
|---|---|
| `chaos` | 0–100: how much of the prompt may be replaced by noise at the start. 0 changes nothing, 50 keeps half. |
| `seed` | Seed of the prompt noise. Each image of a batch gets its own noise. |

Padding tokens (all zeros, as Anima pads its context) are left as they are. On Ming-Image the prompt's own tokens (`direct_context`) are noised together with its query tokens.

## Tested ranges

Tested on flow models with their distilled few-step setups:

| Model | Follows the prompt | Leaves the prompt from |
|---|---|---|
| MOSS Image (8-step DMD LoRA, er_sde) | 30–50 | about 65 |
| MiniMax H3 Image (6 LCM steps) | 50–85 | 100 (text, other styles) |
| Anima (turbo LoRA, 8 euler steps) | 85–100, mostly colors and background | — |
| Ming-Image 0.2 Design (12 euler steps) | 50–85 (pose, framing; an extra person may appear at 85) | 100 (can break an image) |

With few steps only the first one or two steps are above 90% noise, so models like Anima react weakly. The classic paper setting (noise down to 60%) turns the prompt into pure noise for most of an 8-step run and gives collages. Z-Image uses the same DiT as Ming-Image without `direct_context`, so it goes through the same path, but it is untested. Other models should work but are untested.

## Example workflows

- `moss_image_cads_grid.json`: MOSS Image, a batch of 4 from one seed with CADS.
- `h3_image_cads.json`, `anima_cads.json`, `ming_image_cads.json`: one image per run; let the seed increment.
- `moss_image_same_composition.json`: the opposite, core nodes only: the first 2 of 8 steps run once and fix the composition, then a batch of 4 finishes them with er_sde noise.

## Tests

```bash
python tests/test_cads.py
```

## License

MIT
