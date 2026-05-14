"""
test_training.py

Creates a tiny fake dataset (5 episodes, 20 steps each) and runs
2 epochs of training to verify the full pipeline works correctly.

Run this BEFORE launching full training to catch any errors early.

Usage:
    python test_training.py
"""

import os
import json
import time
import random
import logging
import numpy as np
from pathlib import Path
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from peft import LoraConfig, get_peft_model, TaskType
from transformers import AutoProcessor, AutoModelForVision2Seq
from transformers import get_cosine_schedule_with_warmup

# ── Test Config ──────────────────────────────────────────────────────────────

@dataclass
class TestConfig:
    # Paths
    model_path:   str = "./openvla-7b"
    test_data_dir: str = "./test_dataset"
    output_dir:   str = "./test_checkpoints"

    # Tiny LoRA for fast test
    lora_rank:    int   = 4       # very small for speed
    lora_alpha:   int   = 8
    lora_dropout: float = 0.0
    lora_targets: tuple = ("q_proj", "v_proj")  # only 2 layers for speed

    # Tiny training
    num_epochs:   int   = 2
    batch_size:   int   = 2
    grad_accum:   int   = 1
    learning_rate: float = 2e-4
    max_grad_norm: float = 1.0

    # Model
    action_dim:   int = 7
    max_length:   int = 256     # shorter for speed

    # Misc
    seed:         int  = 42
    bf16:         bool = True
    num_workers:  int  = 0

    # Test dataset params
    n_train_episodes: int = 5
    n_val_episodes:   int = 2
    steps_per_episode: int = 20


cfg = TestConfig()

# ── Logging ──────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Create fake dataset ───────────────────────────────────────────────────────

def create_test_dataset(cfg: TestConfig):
    """
    Creates a tiny fake dataset with random images and actions.
    Saves to test_dataset/train/ and test_dataset/val/
    """
    log.info("Creating tiny test dataset ...")
    rng = np.random.default_rng(42)

    INSTRUCTION = "harvest the pepper by grasping its peduncle and retracting"

    for split, n_eps in [("train", cfg.n_train_episodes),
                         ("val",   cfg.n_val_episodes)]:
        split_dir = Path(cfg.test_data_dir) / split
        split_dir.mkdir(parents=True, exist_ok=True)

        for ep_idx in range(n_eps):
            steps = []
            for step_idx in range(cfg.steps_per_episode):
                # Random 224x224 RGB image
                img = rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)
                # Random action in [-1, 1]
                action = (rng.random(7) * 2 - 1).tolist()

                steps.append({
                    "observation": {
                        "image":       img.flatten().tolist(),
                        "image_shape": [224, 224, 3],
                        "natural_language_instruction": INSTRUCTION,
                    },
                    "action":      action,
                    "is_first":    step_idx == 0,
                    "is_last":     step_idx == cfg.steps_per_episode - 1,
                    "is_terminal": step_idx == cfg.steps_per_episode - 1,
                    "step_index":  step_idx,
                })

            episode = {"episode_index": ep_idx, "episode_length": cfg.steps_per_episode, "steps": steps}
            ep_file = split_dir / f"episode_{ep_idx:06d}.json"
            with open(ep_file, "w") as f:
                json.dump(episode, f)

        log.info(f"  {split}: {n_eps} episodes x {cfg.steps_per_episode} steps = "
                 f"{n_eps * cfg.steps_per_episode} total steps")

    log.info("Test dataset created!")


# ── Lazy Dataset ──────────────────────────────────────────────────────────────

class TestDataset(Dataset):
    def __init__(self, split_dir: str, processor):
        self.processor = processor
        self.split_dir = Path(split_dir)
        self.episode_files = sorted(self.split_dir.glob("*.json"))
        self.index = []

        for ep_file in self.episode_files:
            with open(ep_file, "r") as f:
                episode = json.load(f)
            for step_idx in range(len(episode["steps"])):
                self.index.append((ep_file, step_idx))

        log.info(f"  Indexed {len(self.index)} steps from {split_dir}")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        ep_file, step_idx = self.index[idx]
        with open(ep_file, "r") as f:
            episode = json.load(f)
        step = episode["steps"][step_idx]

        img_array = np.array(
            step["observation"]["image"], dtype=np.uint8
        ).reshape(step["observation"]["image_shape"])
        image = Image.fromarray(img_array)

        instruction = step["observation"]["natural_language_instruction"]
        action = torch.tensor(step["action"], dtype=torch.float32)

        prompt = f"In: What action should the robot take to {instruction}?\nOut:"

        inputs = self.processor(
            text=prompt,
            images=image,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=cfg.max_length,
        )
        inputs = {k: v.squeeze(0) for k, v in inputs.items()}
        inputs["action"] = action
        return inputs


# ── Action tokenization ───────────────────────────────────────────────────────

def actions_to_tokens(actions: torch.Tensor, n_bins: int = 256) -> torch.Tensor:
    actions = actions.clamp(-1.0, 1.0)
    return ((actions + 1.0) / 2.0 * (n_bins - 1)).round().long()


# ── Loss ──────────────────────────────────────────────────────────────────────

def compute_loss(model, batch, device, cfg):
    input_ids      = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    pixel_values   = batch["pixel_values"].to(device)
    actions        = batch["action"].to(device)

    action_tokens = actions_to_tokens(actions)
    B             = input_ids.shape[0]
    vocab_size    = model.config.text_config.vocab_size  # 32064

    action_input_ids = (action_tokens + vocab_size - 256).clamp(0, vocab_size - 1)

    full_input_ids = torch.cat([input_ids, action_input_ids], dim=1)
    full_attention = torch.cat([
        attention_mask,
        torch.ones(B, cfg.action_dim, device=device, dtype=attention_mask.dtype)
    ], dim=1)
    full_labels = torch.cat([
        torch.full_like(input_ids, -100),
        action_input_ids,
    ], dim=1)

    outputs = model(
        input_ids=full_input_ids,
        attention_mask=full_attention,
        pixel_values=pixel_values,
        labels=full_labels,
    )
    return outputs.loss


# ── Main test ─────────────────────────────────────────────────────────────────

def run_test():
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    device = torch.device("cuda")
    os.makedirs(cfg.output_dir, exist_ok=True)

    # Step 1 - Create fake data
    create_test_dataset(cfg)

    # Step 2 - Load model
    log.info("Loading processor ...")
    processor = AutoProcessor.from_pretrained(
        cfg.model_path, trust_remote_code=True)

    log.info("Loading base model ...")
    dtype = torch.bfloat16 if cfg.bf16 else torch.float32
    model = AutoModelForVision2Seq.from_pretrained(
        cfg.model_path, torch_dtype=dtype, trust_remote_code=True)

    log.info("Applying LoRA ...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.lora_rank,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.lora_targets),
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    model = model.to(device)
    model.train()

    # Step 3 - Load data
    log.info("Loading test datasets ...")
    train_dataset = TestDataset(os.path.join(cfg.test_data_dir, "train"), processor)
    val_dataset   = TestDataset(os.path.join(cfg.test_data_dir, "val"),   processor)

    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size,
                              shuffle=True,  num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=cfg.batch_size,
                              shuffle=False, num_workers=0, pin_memory=True)

    # Step 4 - Optimizer
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.learning_rate)
    total_steps  = len(train_loader) * cfg.num_epochs
    scheduler    = get_cosine_schedule_with_warmup(optimizer, 2, total_steps)
    scaler       = torch.cuda.amp.GradScaler(enabled=not cfg.bf16)

    log.info(f"\n{'='*50}")
    log.info(f"TEST RUN - {cfg.num_epochs} epochs on tiny dataset")
    log.info(f"Train batches per epoch: {len(train_loader)}")
    log.info(f"Val   batches per epoch: {len(val_loader)}")
    log.info(f"{'='*50}\n")

    # Step 5 - Train
    all_passed = True
    for epoch in range(1, cfg.num_epochs + 1):
        epoch_loss = 0.0
        t0 = time.time()

        for step, batch in enumerate(train_loader):
            try:
                with torch.cuda.amp.autocast(enabled=True, dtype=torch.bfloat16):
                    loss = compute_loss(model, batch, device, cfg)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
                epoch_loss += loss.item()
                log.info(f"  Epoch {epoch} | Step {step+1}/{len(train_loader)} | Loss {loss.item():.4f}")

            except Exception as e:
                log.error(f"  FAILED at epoch {epoch} step {step}: {e}")
                all_passed = False
                break

        avg_loss = epoch_loss / len(train_loader)
        elapsed  = time.time() - t0
        log.info(f"Epoch {epoch} done | Avg loss: {avg_loss:.4f} | Time: {elapsed:.1f}s")

        # Val
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                try:
                    with torch.cuda.amp.autocast(enabled=True, dtype=torch.bfloat16):
                        loss = compute_loss(model, batch, device, cfg)
                    val_loss += loss.item()
                except Exception as e:
                    log.error(f"  Val FAILED: {e}")
                    all_passed = False
                    break
        model.train()
        log.info(f"Val loss: {val_loss/len(val_loader):.4f}")

    # Step 6 - Save and report
    log.info(f"\n{'='*50}")
    if all_passed:
        model.save_pretrained(cfg.output_dir)
        log.info("TEST PASSED - Full pipeline works correctly!")
        log.info("You can now safely launch the full training run.")
        log.info("  >> python train_openvla_lora_v3.py")
    else:
        log.info("TEST FAILED - Check errors above before launching full training.")
    log.info(f"{'='*50}")


if __name__ == "__main__":
    run_test()
