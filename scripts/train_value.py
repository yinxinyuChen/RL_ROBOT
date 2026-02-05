import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch.utils.data import ConcatDataset
import pandas as pd
import av
from PIL import Image

from transformers import TrainingArguments, Trainer
from Evo1Value import Evo1Value


class FrameValueDataset(Dataset):
    def __init__(self, root):
        self.root = root
        self.samples = []

        # ---- task prompt map ----
        self.task_map = {}
        with open(os.path.join(root, "meta/tasks.jsonl")) as f:
            for line in f:
                j = json.loads(line)
                self.task_map[int(j["task_index"])] = j["task"]

        # ---- load all value parquet files ----
        data_dir = os.path.join(root, "data")
        for chunk in sorted(os.listdir(data_dir)):
            chunk_dir = os.path.join(data_dir, chunk)
            if not os.path.isdir(chunk_dir):
                continue

            files = sorted([f for f in os.listdir(chunk_dir) if f.endswith("_value.parquet")])
            for f in files:
                ep_idx = int(f.split("_")[1])  
                df = pd.read_parquet(os.path.join(chunk_dir, f))
                for i in range(len(df)):
                    self.samples.append((chunk, ep_idx, df.iloc[i]))

    def __len__(self):
        return len(self.samples)

    def _get_frame(self, path, idx):
        container = av.open(path)
        for i, frame in enumerate(container.decode(video=0)):
            if i == idx:
                img = Image.fromarray(frame.to_ndarray(format="rgb24"))
                container.close()
                return img
        container.close()
        raise RuntimeError("Frame not found")

    def __getitem__(self, idx):
        chunk, ep_idx, row = self.samples[idx]
        frame_id = int(row["frame_index"])

        video_root = os.path.join(self.root, "videos", chunk)

        front_path = os.path.join(
            video_root,
            "observation.images.front_env",
            f"episode_{ep_idx:06d}.mp4"
        )
        side_path = os.path.join(
            video_root,
            "observation.images.side_env",
            f"episode_{ep_idx:06d}.mp4"
        )

        images = [
            self._get_frame(front_path, frame_id),
            self._get_frame(side_path, frame_id)
        ]

        prompt = self.task_map[int(row["task_index"])]
        value_raw = float(row["value_target"])
        value_norm = 1.0 + value_raw
        value_norm = max(0.0, min(1.0, value_norm))

        return images, prompt, torch.tensor(value_norm, dtype=torch.float32)

def collate_fn(batch):
    images, prompts, targets = zip(*batch)
    return {"images": list(images), "prompts": list(prompts), "targets": torch.stack(targets)}


class ValueTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False):
        device = next(model.parameters()).device
        targets = inputs["targets"].to(device)

        logits_list = []
        for imgs, p in zip(inputs["images"], inputs["prompts"]):
            out = model(imgs, p, return_dist=False)   # 确保拿到 Tensor logits (1, 201)
            logits_list.append(out)

        logits = torch.cat(logits_list, dim=0)        # (B, 201)

        logits = logits.float()                           # loss 用 FP32，最稳
        target_bins = model.discretize_returns(targets)     # (B,)
        loss = F.cross_entropy(logits, target_bins)

        return loss


# def train_value_function(root):
    
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
#     config = {
#         # ---- VLM ----
#         "value_vlm_path": "/home/dell/code/cyxy/RL-Robot/Evo1_star/model/InternVL3_1b/",
#         "embed_dim": 896,

#         # ---- distributional value ----
#         "num_bins": 201,
#         "vmin": 0.0,
#         "vmax": 1.0,

#         # ---- precision & freezing ----
#         "dtype": "bf16",          # bf16 / fp16
#         "freeze_vision": True,

#         # ---- text / image ----
#         "max_text_length": 1024,
#         "num_views": 3,
#     }

#     model = Evo1Value(
#         config=config,
#         device=device,
#     )

#     dataset = FrameValueDataset(root)

#     # training_args = TrainingArguments(
#     #     output_dir="./value_finetune",
#     #     per_device_train_batch_size=1,
#     #     gradient_accumulation_steps=8,
#     #     num_train_epochs=3,
#     #     learning_rate=1e-5,
#     #     bf16=True,
#     #     logging_steps=10,
#     #     save_steps=500,
#     #     save_total_limit=2,
#     #     remove_unused_columns=False,
#     #     report_to="none"
#     # )


#     #===== For quick test =====
#     training_args = TrainingArguments(
#         output_dir="./value_finetune",
#         per_device_train_batch_size=1,
#         gradient_accumulation_steps=1,
#         num_train_epochs=1,
#         max_steps=2,
#         learning_rate=1e-5,
#         fp16=False,            # 关键：不要让 Trainer 控制 fp16
#         bf16=False,            # 同理先关
#         logging_steps=1,
#         save_steps=1000,
#         remove_unused_columns=False,
#         report_to="none",
#         max_grad_norm=0.0,     # 可选：既然只训 head，先关闭 clip，避免触发 scaler 相关路径
#     )


#     trainer = ValueTrainer(
#         model=model,
#         args=training_args,
#         train_dataset=dataset,
#         data_collator=collate_fn
#     )
    
#     # ===== SANITY CHECK 1: single sample forward =====
#     sample = dataset[0]
#     imgs, prompt, value = sample

#     model.eval()
#     with torch.no_grad():
#         logits = model(imgs, prompt, return_dist=False)

#     print("logits shape:", logits.shape)
#     print("logits dtype:", logits.dtype)
#     print("logits min/max:", logits.min().item(), logits.max().item())
    
#     bin_id = model.discretize_returns(torch.tensor([value]))
#     print("value:", value)
#     print("bin id:", bin_id.item())

#     # ==================================================


#     trainer.train()
#     trainer.save_model("./value_finetune/final")
    

def train_value_function(roots):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config = {
        # ---- VLM ----
        "value_vlm_path": "/home/dell/code/cyxy/RL-Robot/Evo1_star/model/InternVL3_1b/",
        "embed_dim": 896,

        # ---- distributional value ----
        "num_bins": 201,
        "vmin": 0.0,
        "vmax": 1.0,

        # ---- precision & freezing ----
        "dtype": "bf16",          # bf16 / fp16
        "freeze_vision": True,

        # ---- text / image ----
        "max_text_length": 1024,
        "num_views": 3,
    }
    model = Evo1Value(config=config, device=device)

    datasets = [FrameValueDataset(r) for r in roots]
    dataset = ConcatDataset(datasets)
    
    
    training_args = TrainingArguments(
        output_dir="./value_finetune_a800",

        per_device_train_batch_size=4,          
        gradient_accumulation_steps=16,        
        
     
        max_steps=200000,                      
        num_train_epochs=1,                    
        
        learning_rate=1e-5,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        max_grad_norm=1.0,

        bf16=True,
        tf32=True,                              
        optim="adamw_torch_fused",              
        
        dataloader_num_workers=8,               
        dataloader_pin_memory=True,
        dataloader_persistent_workers=True,     
        dataloader_prefetch_factor=4,           

        logging_steps=50,
        save_strategy="steps",
        save_steps=2000,
        save_total_limit=3,

        remove_unused_columns=False,
        report_to="none",
    )


    
    
    # # ===== For test on 4090 =====
    # training_args = TrainingArguments(
    #     output_dir="./value_finetune",
    #     per_device_train_batch_size=1,
    #     gradient_accumulation_steps=8,
        
    #     max_steps=300,
    #     num_train_epochs=1,
        
    #     learning_rate=1e-5,
    #     fp16=False,
    #     bf16=False,
        
    #     logging_steps=10,
    #     save_steps=100,
    #     save_total_limit=1,
        
    #     remove_unused_columns=False,
    #     report_to="none",
    # )
    # # ================================
    

    trainer = ValueTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collate_fn,
    )
    
    # ===== SANITY CHECK : single sample forward =====
    sample = dataset[0]
    imgs, prompt, value = sample

    model.eval()
    with torch.no_grad():
        logits = model(imgs, prompt, return_dist=False)

    print("logits shape:", logits.shape)
    print("logits dtype:", logits.dtype)
    print("logits min/max:", logits.min().item(), logits.max().item())
    
    bin_id = model.discretize_returns(torch.tensor([value]))
    print("value:", value)
    print("bin id:", bin_id.item())

    # ==================================================

    trainer.train()
    trainer.save_model("./value_finetune/final")

if __name__ == "__main__":
    roots = [
        "/home/dell/code/cyxy/so100/LEROBOT_HOME/yinxinyuchen/value_true1",
        "/home/dell/code/cyxy/so100/LEROBOT_HOME/yinxinyuchen/value_false0",
    ]
    train_value_function(roots)



# if __name__ == "__main__":
#     train_value_function(root="/home/dell/code/cyxy/so100/LEROBOT_HOME/yinxinyuchen/value_true1")



"""
true_value1
    data
        chunk_000
            value_000001.parquet
            value_000002.parquet
            ...
    meta
        episodes.json
        episodes_stats.json
        tasks.jsonl
    videos
        chunk_000
            observation.images.front_env
                episode_000000.mp4
                episode_000001.mp4
                ...
            observation.images.side_env
                episode_000000.mp4
                episode_000001.mp4
                ...
"""