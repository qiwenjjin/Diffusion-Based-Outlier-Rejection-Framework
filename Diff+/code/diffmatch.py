"""Select a main backbone and wrap its diffusion training and inference."""

from importlib import import_module

import torch.nn as nn
from omegaconf import OmegaConf

from diffusers.diffuser import SpacedDiffusion


MAIN_MODELS = {
    "oanet": "dmnet_OANet",
    "umatch": "dmnet_UMatch",
    "demo": "dmnet_DeMo",
}


class DiffMatch(nn.Module):
    def __init__(self, config):
        super().__init__()
        backbone = str(config.backbone).lower()
        if backbone not in MAIN_MODELS:
            raise ValueError("Unknown backbone: " + backbone)
        self.model_filter = import_module(MAIN_MODELS[backbone]).DMNet(config)
        settings = OmegaConf.to_container(config.diffuser, resolve=True)
        self.diffuser = SpacedDiffusion(settings)
        # Preserve the source sampler and its timestep convention.
        if int(config.diffuser.ddim_steps) < 2:
            raise ValueError(
                "The source sampler requires ddim_steps >= 2. "
                "Use ddim_steps=2 for one denoising-network call."
            )
        self.eval_diffuser = SpacedDiffusion({
            **settings, "timestep_respacing": str(config.diffuser.ddim_steps)
        })

    def forward(self, data):
        diffusion = self.diffuser if self.training else self.eval_diffuser
        prediction = diffusion(self.model_filter, dict(data))
        # OANet has one supervised prediction; U-Match and DeMo return all stages.
        if "all_logits" not in prediction:
            prediction["all_logits"] = [prediction["logits"]]
            prediction["all_e_hat"] = [prediction["e_hat"]]
        return prediction
