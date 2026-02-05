# model/internvl3/internvl3_embedder.py
import torch
from PIL import Image
import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer
from transformers import GenerationConfig
from torchvision.transforms.functional import to_pil_image
from typing import List, Union, Tuple
from torch import nn
import logging
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# === Image Transformations ===
def build_transform(input_size):
    return T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

# === Aspect Ratio Handling ===
def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_ar = ratio[0] / ratio[1]
        diff = abs(aspect_ratio - target_ar)
        if diff < best_ratio_diff:
            best_ratio_diff = diff
            best_ratio = ratio
        elif diff == best_ratio_diff and area > 0.5 * image_size**2 * ratio[0] * ratio[1]:
            best_ratio = ratio
    return best_ratio

def dynamic_preprocess(image, min_num=1, max_num=1, image_size=448, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height
    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if
        i * j <= max_num and i * j >= min_num)
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])
    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size)
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size
        )
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)
    return processed_images

class InternVL3Backbone(nn.Module):
    def __init__(
        self,
        model_path: str,
        image_size: int = 448,
        max_text_length: int = 4096,
        device: str = "cuda",
        dtype: str = "fp16",
        freeze_vision: bool = True,
    ):
        super().__init__()
        self.device = device
        self.image_size = int(image_size)
        self.max_text_length = int(max_text_length)

        # ---- dtype parse ----
        dtype = str(dtype).lower()
        if dtype in ["bf16", "bfloat16"]:
            self.dtype = torch.bfloat16
        elif dtype in ["fp16", "float16", "half"]:
            self.dtype = torch.float16
        elif dtype in ["fp32", "float32"]:
            self.dtype = torch.float32
        else:
            raise ValueError(f"unknown dtype: {dtype}")

        self.freeze_vision = bool(freeze_vision)

        self.transform = build_transform(self.image_size)

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True, use_fast=False
        )
        self.model = AutoModel.from_pretrained(
            model_path, trust_remote_code=True, torch_dtype=self.dtype
        ).to(self.device)

        if self.freeze_vision:
            for p in self.model.vision_model.parameters():
                p.requires_grad = False

        self.img_context_token_id = None


    def _preprocess_images(self, image_tensors: List[Union[Image.Image, torch.Tensor]]) -> Tuple[torch.Tensor, List[int]]:
        pixel_values_list = []
        for image in image_tensors:
            if isinstance(image, torch.Tensor):
                image = to_pil_image(image)  # tensor -> PIL
            tiles = dynamic_preprocess(image, image_size=self.image_size)  # tiles
            tile_tensors = torch.stack([self.transform(t) for t in tiles])  # (T_i, 3, S, S)
            pixel_values_list.append(tile_tensors)

        pixel_values = torch.cat(pixel_values_list, dim=0).to(dtype=self.dtype, device=self.device)  # (sum_T, 3, S, S)
        num_tiles_list = [pv.shape[0] for pv in pixel_values_list]  # tiles per image
        return pixel_values, num_tiles_list

    def _build_multimodal_prompt(self, num_tiles_list: List[int], text_prompt: str) -> str:
        prompt = ""
        for i in range(len(num_tiles_list)):
            prompt += f"Image-{i+1}: <image>\n"
        prompt += text_prompt.strip()

        IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"
        IMG_START_TOKEN = "<img>"
        IMG_END_TOKEN = "</img>"

        self.img_context_token_id = self.tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)  # cache id

        for tile_count in num_tiles_list:
            token_count = self.model.num_image_token * tile_count  # tokens per tile
            image_tokens = IMG_START_TOKEN + (IMG_CONTEXT_TOKEN * token_count) + IMG_END_TOKEN  # expand
            prompt = prompt.replace("<image>", image_tokens, 1)  # replace one by one

        return prompt

    def _prepare_and_fuse_embeddings(
        self,
        prompt: str,
        vit_embeds: torch.Tensor,
        image_mask: torch.Tensor,
        num_tiles_list: List[int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        untruncated_ids = self.tokenizer(prompt, return_tensors="pt").input_ids  # check true len
        if untruncated_ids.shape[1] > self.max_text_length:
            print(f"[WARN] prompt truncated: true_len={untruncated_ids.shape[1]} > max={self.max_text_length}")  # warn

        model_inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_text_length,
        ).to(self.device)

        input_ids = model_inputs["input_ids"]
        attention_mask = model_inputs["attention_mask"]

        img_token_mask = (input_ids == self.img_context_token_id)
        img_token_locations = torch.where(img_token_mask)[1]

        input_embeds = self.model.language_model.get_input_embeddings()(input_ids).clone()  # (1, N, C)

        B, N, C = input_embeds.shape
        input_embeds_flat = input_embeds.reshape(B * N, C)
        input_ids_flat = input_ids.reshape(B * N)

        selected = (input_ids_flat == self.img_context_token_id)

        vit_flat = vit_embeds.reshape(-1, C)
        n_token = int(selected.sum().item())

        if vit_flat.shape[0] < n_token:  # safety
            raise RuntimeError(f"vit_embeds too short: vit={vit_flat.shape[0]} < needed={n_token}")  # hard fail

        input_embeds_flat[selected] = input_embeds_flat[selected] * 0.0 + vit_flat[:n_token]  # inject

        tokens_per_tile = self.model.num_image_token
        current_token_idx = 0
        for i in range(len(image_mask)):
            num_tiles_for_this_image = num_tiles_list[i]
            num_tokens_for_this_image = num_tiles_for_this_image * tokens_per_tile
            if not bool(image_mask[i].item()):
                start_idx = int(img_token_locations[current_token_idx].item())
                end_idx = start_idx + num_tokens_for_this_image
                attention_mask[0, start_idx:end_idx] = 0  # mask out image tokens
            current_token_idx += num_tokens_for_this_image

        input_embeds = input_embeds_flat.reshape(B, N, C)
        return input_embeds, attention_mask

    @torch.no_grad()
    def extract_vit_embeds(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.model.extract_feature(pixel_values)  # (sum_T * num_image_token, C) like embedder

    def forward(self, images, text_prompt: str, image_mask=None):
        """
        images: List[PIL.Image] or List[Tensor]  (fixed length=3 from upper level)
        image_mask: Tensor/List[bool], shape (num_images,), True=real image, False=dummy(padded)
        return: fused feature (1, C) float32
        """
        # 1) preprocess images -> tiles
        pixel_values, num_tiles_list = self._preprocess_images(images)  # (sum_T, 3, S, S)

        # 2) build multimodal prompt (expand <image> -> <img><IMG_CONTEXT>...</img>)
        prompt = self._build_multimodal_prompt(num_tiles_list, text_prompt)

        # 3) image mask default: all real
        if image_mask is None:
            image_mask = torch.ones(len(num_tiles_list), dtype=torch.bool, device=self.device)
        else:
            if not torch.is_tensor(image_mask):
                image_mask = torch.tensor(image_mask, dtype=torch.bool, device=self.device)
            else:
                image_mask = image_mask.to(self.device).bool()
            assert image_mask.numel() == len(num_tiles_list), \
                f"image_mask len {image_mask.numel()} != num_images {len(num_tiles_list)}"

        # 4) extract vit embeds (token-level) -- freeze vision => no_grad to save memory
        if self.freeze_vision:
            with torch.no_grad():
                vit_embeds = self.model.extract_feature(pixel_values)
        else:
            vit_embeds = self.model.extract_feature(pixel_values)

        # 5) inject vit_embeds into input_embeds at <IMG_CONTEXT> positions, and mask dummy image tokens
        input_embeds, attention_mask = self._prepare_and_fuse_embeddings(
            prompt=prompt,
            vit_embeds=vit_embeds,
            image_mask=image_mask,
            num_tiles_list=num_tiles_list,
        )

        # 6) run language model on fused embeddings
        outputs = self.model.language_model(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )

        # 7) pooled feature: CLS token of last hidden
        fused = outputs.hidden_states[-1][:, 0, :]  # (1, C)

        return fused.to(torch.float32)

