"""CADS (condition-annealed sampling, Sadat et al. 2024) as a MODEL patch: more varied images from one prompt.

While the noise is high, each image reads the prompt mixed with noise of its own seed, so a batch or a run of
seeds explores other framings and scenes; from 90% of the starting noise down the prompt is clean again.
`chaos` is how much of the prompt may be replaced at the start: 0 changes nothing, 50 keeps half.
"""
import torch

import comfy.patcher_extension
from comfy_api.latest import ComfyExtension, io

WRAPPER_KEY = "comfyui_cads"
# Below this share of the starting noise the prompt is clean again.
CADS_END = 0.9


def noised(tokens, gamma, generator):
    noise = torch.randn(tokens.shape, generator=generator, device=tokens.device, dtype=torch.float32)
    y = tokens.float()
    mean, std = y.mean(), y.std()
    mixed = gamma ** 0.5 * y + (1 - gamma) ** 0.5 * std * noise
    # Back to the prompt's own mean and spread, so only its direction changes.
    return ((mixed - mixed.mean()) / mixed.std() * std + mean).to(tokens.dtype)


def noised_batch(context, gamma, generator):
    context = context.clone()
    for b in range(context.shape[0]):
        # Padding (all-zero tokens, as Anima pads to 512) stays as it is.
        real = context[b].abs().amax(dim=-1) > 0
        context[b, real] = noised(context[b, real], gamma, generator)
    return context


def cads_wrapper(chaos, seed, sigma_max):
    def wrapper(executor, x, timestep, context, *args, **kwargs):
        # Each model passes transformer_options at its own position.
        options = kwargs.get("transformer_options") or next(a for a in args if isinstance(a, dict) and "sigmas" in a)
        level = float(options["sigmas"].flatten()[0]) / sigma_max
        gamma = max((1.0 - level) / (1.0 - CADS_END), 1.0 - chaos / 100)
        if gamma < 1.0 and context is not None:
            generator = torch.Generator(device=context.device).manual_seed(seed + int(level * 1e6))
            context = noised_batch(context, gamma, generator)
            # Ming-Image carries the prompt's own tokens beside its query tokens.
            if kwargs.get("direct_context") is not None:
                kwargs["direct_context"] = noised_batch(kwargs["direct_context"], gamma, generator)
        return executor(x, timestep, context, *args, **kwargs)
    return wrapper


class CADS(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CADSModelPatch",
            display_name="CADS (Condition-Annealed Sampling)",
            category="advanced/model",
            description="Makes images from one prompt differ in framing and scene by noising the prompt in the first steps.",
            inputs=[
                io.Model.Input("model"),
                io.Int.Input("chaos", default=50, min=0, max=100, tooltip="How much of the prompt may be replaced by noise at the start. 0 changes nothing."),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model, chaos, seed) -> io.NodeOutput:
        patched = model.clone()
        sigma_max = float(patched.get_model_object("model_sampling").sigma_max)
        patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, cads_wrapper(chaos, seed, sigma_max))
        return io.NodeOutput(patched)


class CADSExtension(ComfyExtension):
    async def get_node_list(self):
        return [CADS]


async def comfy_entrypoint():
    return CADSExtension()
