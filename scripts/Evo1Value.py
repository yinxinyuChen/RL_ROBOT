import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from model.InternVL3_1b.internvl3_backbone import InternVL3Backbone  # 按你的真实路径


class Evo1Value(nn.Module):
    def __init__(self, config, device):
        super().__init__()
        self.device = device


        self.num_bins = int(config.get("num_bins", 201))
        self.vmin = float(config.get("vmin", 0.0))
        self.vmax = float(config.get("vmax", 1.0))


        self.image_size = int(config.get("image_size", 448))
        self.embed_dim = int(config.get("embed_dim", 896))
        self.fixed_num_images = int(config.get("num_views", 3))


        self.vlm = InternVL3Backbone(
            model_path=config["value_vlm_path"],
            image_size=self.image_size,
            max_text_length=int(config.get("max_text_length", 4096)),
            dtype=str(config.get("dtype", "bf16")),
            freeze_vision=bool(config.get("freeze_vision", True)),
            device=self.device,
        )


        self.value_head = nn.Sequential(
            nn.Linear(self.embed_dim, 512),
            nn.ReLU(),
            nn.Linear(512, self.num_bins),
        )


        self.value_head = self.value_head.float()


        self.register_buffer(
            "bin_values",
            torch.linspace(self.vmin, self.vmax, self.num_bins, device=self.device),
            persistent=False
        )

        self.to(self.device)

    def _fix_image_count(self, images):
        """
        return:
        images_fixed: length=3 list[PIL.Image]
        image_mask:  torch.BoolTensor shape (3,), True=real, False=dummy
        """
        images = list(images)
        if len(images) >= self.fixed_num_images:
            images_fixed = images[:self.fixed_num_images]
            mask = torch.ones(self.fixed_num_images, dtype=torch.bool, device=self.device)
            return images_fixed, mask

        dummy = Image.new("RGB", (self.image_size, self.image_size), (0, 0, 0))
        n_real = len(images)
        n_pad = self.fixed_num_images - n_real

        images_fixed = images + [dummy] * n_pad
        mask = torch.tensor([True] * n_real + [False] * n_pad, dtype=torch.bool, device=self.device)
        return images_fixed, mask


    def forward_logits(self, images, prompt):
        images_fixed, image_mask = self._fix_image_count(images)

        fused = self.vlm(images_fixed, prompt, image_mask=image_mask)  # (1, C)
        fused = fused.float()  # head 用 fp32

        logits = self.value_head(fused)  # (1, num_bins)
        return logits



    def forward(self, images, prompt, return_dist=False):
        logits = self.forward_logits(images, prompt)  # (B, num_bins)

        if not return_dist:
            return logits

        # ===== 推理路径 =====
        probs = F.softmax(logits, dim=-1)
        value = (probs * self.bin_values.unsqueeze(0)).sum(dim=-1, keepdim=True)

        return {
            "logits": logits,
            "probs": probs,
            "value": value
        }

    def dist_ce_loss(self, logits, target_bins):
        return F.cross_entropy(logits, target_bins)

    def discretize_returns(self, returns):
        returns = returns.clamp(self.vmin, self.vmax)
        scaled = (returns - self.vmin) * (self.num_bins - 1) / (self.vmax - self.vmin + 1e-6)
        return scaled.round().long().clamp(0, self.num_bins - 1)
