"""
By: Nouhaila EL HAIL
train_openvla_lora_v6.py

Maximum speed training with pre-tokenized inputs.

Key optimizations:
1. Text prompt is IDENTICAL for all steps -> tokenize ONCE at startup
2. Images stored as uint8 in RAM -> convert to float per batch (not per sample)
3. Zero per-step overhead from tokenization

Memory usage:
  Images uint8:    156k x 224x224x3   = ~22GB
  input_ids:       156k x 256 int32   = ~160MB
  attention_mask:  156k x 256 int32   = ~160MB
  actions:         156k x 7 float32   = ~4MB
  Model bf16:      ~15GB
  Total:           ~37GB  (well within 64GB)

Expected speed: ~1-3 sec per step (vs 13 min previously)
Expected epoch time: ~2-5 hours (vs 4+ days previously)

Usage:
    set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    python train_openvla_lora_v6.py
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

import wandb
from tqdm import tqdm
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
from transformers import AutoProcessor, AutoModelForVision2Seq
from transformers import get_cosine_schedule_with_warmup

# ── Config ───────────────────────────────────────────────────────────────────

@dataclass
class TrainConfig:
    # Paths
    model_path:   str = "./openvla-7b"
    dataset_dir:  str = "C:/Users/nelhail/Desktop/roboharvest/rlds_dataset"
    output_dir:   str = "./checkpoints"
    cache_dir:    str = "./dataset_cache"
    log_file:     str = "./training.log"

    # LoRA
    lora_rank:    int   = 32
    lora_alpha:   int   = 64
    lora_dropout: float = 0.1
    lora_targets: tuple = ("q_proj", "k_proj", "v_proj", "o_proj",
                           "gate_proj", "up_proj", "down_proj")

    # Training
    num_epochs:    int   = 3
    batch_size:    int   = 2
    grad_accum:    int   = 8     # effective batch = 16
    learning_rate: float = 2e-4
    weight_decay:  float = 0.05
    warmup_ratio:  float = 0.05
    max_grad_norm: float = 1.0

    # Model
    action_dim:   int = 7
    max_length:   int = 256

    # Misc
    seed:              int  = 42
    bf16:              bool = True
    eval_every:        int  = 1
    num_workers:       int  = 0    # Windows multiprocessing cannot pickle 22GB numpy arrays
    max_train_episodes: int = 150  # set to -1 to use all 216 episodes

    # WandB
    wandb_project:  str = "openvla-roboharvest"
    wandb_run_name: str = "lora-r32-pepper-v6"

    # Instruction (same for ALL steps in single-task dataset)
    instruction: str = "harvest the pepper by grasping its peduncle and retracting"


cfg = TrainConfig()

# ── Logging ──────────────────────────────────────────────────────────────────

def setup_logging(log_file):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(),
        ]
    )

log = logging.getLogger(__name__)

# ── Resume helpers ────────────────────────────────────────────────────────────

RESUME_FILE = "./checkpoints/resume_state.json"

def save_resume_state(epoch, global_step, best_val_loss, wandb_run_id):
    os.makedirs("./checkpoints", exist_ok=True)
    with open(RESUME_FILE, "w") as f:
        json.dump({
            "last_completed_epoch": epoch,
            "global_step":          global_step,
            "best_val_loss":        best_val_loss,
            "wandb_run_id":         wandb_run_id,
        }, f, indent=2)
    log.info(f"Resume state saved -> epoch {epoch}, step {global_step}")


def load_resume_state():
    if not os.path.exists(RESUME_FILE):
        return None
    with open(RESUME_FILE, "r") as f:
        state = json.load(f)
    log.info(f"Found resume state: last completed epoch = {state['last_completed_epoch']}")
    return state


def find_latest_checkpoint(output_dir):
    epoch_dirs = sorted(Path(output_dir).glob("epoch_*"))
    return str(epoch_dirs[-1]) if epoch_dirs else None


# ── Seed ─────────────────────────────────────────────────────────────────────

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ── Cache builder ─────────────────────────────────────────────────────────────

def build_or_load_cache(split_dir: str, split_name: str, processor):
    """
    Build pre-tokenized cache.
    Saves:
      images.npy:         (N, 224, 224, 3) uint8
      actions.npy:        (N, 7) float32
      input_ids.npy:      (N, max_length) int32
      attention_mask.npy: (N, max_length) int32

    Text is tokenized ONCE since the prompt is identical for all steps.
    Images are stored as uint8 and processed per-batch.
    """
    cache_path = os.path.join(cfg.cache_dir, split_name)
    required   = ["images.npy", "actions.npy",
                  "input_ids.npy", "attention_mask.npy"]

    if all(os.path.exists(os.path.join(cache_path, f)) for f in required):
        log.info(f"Loading {split_name} pre-tokenized cache ...")
        t0 = time.time()
        images         = np.load(os.path.join(cache_path, "images.npy"))
        actions        = np.load(os.path.join(cache_path, "actions.npy"))
        input_ids      = np.load(os.path.join(cache_path, "input_ids.npy"))
        attention_mask = np.load(os.path.join(cache_path, "attention_mask.npy"))
        log.info(f"  Loaded {len(images)} steps in {time.time()-t0:.1f}s "
                 f"({images.nbytes // 1024 // 1024}MB images)")
        return images, actions, input_ids, attention_mask

    # Build cache
    log.info(f"Building {split_name} pre-tokenized cache (one-time) ...")
    os.makedirs(cache_path, exist_ok=True)

    # Tokenize the text prompt ONCE — it's identical for all steps
    prompt = (f"In: What action should the robot take to "
              f"{cfg.instruction}?\nOut:")
    log.info(f"Tokenizing prompt (once for all steps): '{prompt[:60]}...'")

    # Use a dummy image to get text tokens — we'll replace pixel_values per batch
    dummy_img   = Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))
    text_inputs = processor(
        text=prompt,
        images=dummy_img,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=cfg.max_length,
    )
    # These are the same for every sample
    shared_input_ids      = text_inputs["input_ids"][0].numpy().astype(np.int32)
    shared_attention_mask = text_inputs["attention_mask"][0].numpy().astype(np.int32)
    log.info(f"  Prompt tokenized -> {shared_input_ids.shape} tokens")

    # Now load all images and actions
    split_path    = Path(split_dir)
    episode_files = sorted(split_path.glob("*.json"))

    all_images  = []
    all_actions = []
    t0 = time.time()

    for ep_idx, ep_file in enumerate(episode_files):
        with open(ep_file, "r") as f:
            episode = json.load(f)
        for step in episode["steps"]:
            img = np.array(step["observation"]["image"], dtype=np.uint8).reshape(
                step["observation"]["image_shape"])
            all_images.append(img)
            all_actions.append(step["action"])

        if (ep_idx + 1) % 20 == 0:
            elapsed = time.time() - t0
            eta     = elapsed / (ep_idx + 1) * (len(episode_files) - ep_idx - 1)
            log.info(f"  {ep_idx+1}/{len(episode_files)} episodes | "
                     f"ETA {eta/60:.0f}min")

    N              = len(all_images)
    images         = np.array(all_images,  dtype=np.uint8)
    actions        = np.array(all_actions, dtype=np.float32)
    # Tile the shared tokens across all N steps
    input_ids      = np.tile(shared_input_ids,      (N, 1)).astype(np.int32)
    attention_mask = np.tile(shared_attention_mask,  (N, 1)).astype(np.int32)

    log.info(f"Saving cache ({images.nbytes // 1024 // 1024}MB images) ...")
    np.save(os.path.join(cache_path, "images.npy"),         images)
    np.save(os.path.join(cache_path, "actions.npy"),        actions)
    np.save(os.path.join(cache_path, "input_ids.npy"),      input_ids)
    np.save(os.path.join(cache_path, "attention_mask.npy"), attention_mask)

    total_time = time.time() - t0
    log.info(f"Cache built and saved to {cache_path} in {total_time/60:.1f}min")
    return images, actions, input_ids, attention_mask


# ── Dataset ───────────────────────────────────────────────────────────────────

class RoboHarvestPreTokenizedDataset(Dataset):
    """
    All data pre-loaded and pre-tokenized in RAM.
    __getitem__ is pure numpy indexing — zero disk I/O, zero tokenization.
    """

    def __init__(self, split_dir, split_name, processor, max_episodes=-1):
        (self.images, self.actions,
         self.input_ids, self.attention_mask) = \
            build_or_load_cache(split_dir, split_name, processor)

        # Optionally limit to first N episodes
        if max_episodes > 0 and split_name == "train":
            # Find episode boundaries by detecting resets in progress
            # Use a simple approach: limit by step count
            # Each episode is ~725 steps on average
            max_steps = max_episodes * 725
            if max_steps < len(self.images):
                self.images         = self.images[:max_steps]
                self.actions        = self.actions[:max_steps]
                self.input_ids      = self.input_ids[:max_steps]
                self.attention_mask = self.attention_mask[:max_steps]
                log.info(f"  Limited to first {max_episodes} episodes "
                         f"(~{max_steps} steps)")

        log.info(f"  {split_name}: {len(self.images)} steps ready in RAM")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return {
            "image":          self.images[idx],           # (224, 224, 3) uint8
            "action":         torch.tensor(self.actions[idx], dtype=torch.float32),
            "input_ids":      torch.tensor(self.input_ids[idx], dtype=torch.long),
            "attention_mask": torch.tensor(self.attention_mask[idx], dtype=torch.long),
        }


# ── Collate + image processing ────────────────────────────────────────────────

# OpenVLA uses fused vision backbone -> 6-channel pixel_values
# Channels 0-2: ImageNet normalization
# Channels 3-5: Simple [-1, 1] normalization
# We hardcode these to bypass the slow processor call entirely

_IMAGENET_MEAN = torch.tensor([0.484375, 0.455078125, 0.40625],
                               dtype=torch.float32).view(1, 3, 1, 1)
_IMAGENET_STD  = torch.tensor([0.228515625, 0.2236328125, 0.224609375],
                               dtype=torch.float32).view(1, 3, 1, 1)
_SIMPLE_MEAN   = torch.tensor([0.5, 0.5, 0.5],
                               dtype=torch.float32).view(1, 3, 1, 1)
_SIMPLE_STD    = torch.tensor([0.5, 0.5, 0.5],
                               dtype=torch.float32).view(1, 3, 1, 1)


def images_to_pixel_values(images_uint8: np.ndarray) -> torch.Tensor:
    """
    Convert (B, 224, 224, 3) uint8 numpy array to (B, 6, 224, 224) float32 tensor.
    Bypasses the processor entirely - pure tensor ops, runs in milliseconds.

    images_uint8: numpy array of shape (B, H, W, 3), values 0-255
    returns:      torch tensor of shape (B, 6, H, W), normalized
    """
    # uint8 -> float32, scale to [0, 1], reorder to NCHW
    x = torch.from_numpy(images_uint8).float() / 255.0   # (B, H, W, 3)
    x = x.permute(0, 3, 1, 2)                            # (B, 3, H, W)

    # Channel 0-2: ImageNet normalization
    x_imagenet = (x - _IMAGENET_MEAN) / _IMAGENET_STD

    # Channel 3-5: Simple [-1, 1] normalization
    x_simple = (x - _SIMPLE_MEAN) / _SIMPLE_STD

    # Concatenate along channel dim -> (B, 6, H, W)
    return torch.cat([x_imagenet, x_simple], dim=1)


def make_collate_fn(processor):
    """
    Fast collate function using hardcoded normalization.
    Bypasses processor image pipeline entirely.
    Per-batch time: ~5ms instead of ~5 seconds.
    """
    def collate_fn(samples):
        images_np      = np.stack([s["image"] for s in samples])  # (B, 224, 224, 3)
        actions        = torch.stack([s["action"] for s in samples])
        input_ids      = torch.stack([s["input_ids"] for s in samples])
        attention_mask = torch.stack([s["attention_mask"] for s in samples])

        pixel_values = images_to_pixel_values(images_np)  # (B, 6, 224, 224)

        return {
            "input_ids":      input_ids,
            "attention_mask": attention_mask,
            "pixel_values":   pixel_values,
            "action":         actions,
        }
    return collate_fn


# ── Action tokenization ───────────────────────────────────────────────────────

def actions_to_tokens(actions: torch.Tensor, n_bins: int = 256) -> torch.Tensor:
    actions = actions.clamp(-1.0, 1.0)
    return ((actions + 1.0) / 2.0 * (n_bins - 1)).round().long()


# ── Model ─────────────────────────────────────────────────────────────────────

def build_model(cfg, resume_checkpoint=None):
    log.info("Loading processor ...")
    processor = AutoProcessor.from_pretrained(
        cfg.model_path, trust_remote_code=True)

    dtype = torch.bfloat16 if cfg.bf16 else torch.float32

    if resume_checkpoint:
        log.info(f"Resuming from checkpoint: {resume_checkpoint}")
        base_model = AutoModelForVision2Seq.from_pretrained(
            cfg.model_path, torch_dtype=dtype, trust_remote_code=True)
        model = PeftModel.from_pretrained(
            base_model, resume_checkpoint, is_trainable=True)
    else:
        log.info("Loading base model ...")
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
    return model, processor


# ── Loss ──────────────────────────────────────────────────────────────────────

def compute_loss(model, batch, device, cfg):
    input_ids      = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    pixel_values   = batch["pixel_values"].to(device)
    actions        = batch["action"].to(device)

    action_tokens    = actions_to_tokens(actions)
    B                = input_ids.shape[0]
    vocab_size       = model.config.text_config.vocab_size  # 32064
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


# ── Evaluation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, val_loader, device, cfg):
    model.eval()
    total_loss, n = 0.0, 0
    for batch in val_loader:
        # Cast pixel_values to bfloat16 to match model dtype
        with torch.cuda.amp.autocast(enabled=True, dtype=torch.bfloat16):
            loss = compute_loss(model, batch, device, cfg)
        total_loss += loss.item()
        n += 1
    model.train()
    return total_loss / max(n, 1)


# ── Main ──────────────────────────────────────────────────────────────────────

def train():
    setup_logging(cfg.log_file)
    set_seed(cfg.seed)
    device = torch.device("cuda")
    os.makedirs(cfg.output_dir, exist_ok=True)
    os.makedirs(cfg.cache_dir,  exist_ok=True)

    # ── Resume check ──────────────────────────────────────────────────────
    resume_state      = load_resume_state()
    start_epoch       = 1
    global_step       = 0
    best_val_loss     = float("inf")
    resume_checkpoint = None
    wandb_run_id      = None

    if resume_state:
        start_epoch       = resume_state["last_completed_epoch"] + 1
        global_step       = resume_state["global_step"]
        best_val_loss     = resume_state["best_val_loss"]
        wandb_run_id      = resume_state.get("wandb_run_id")
        resume_checkpoint = find_latest_checkpoint(cfg.output_dir)
        log.info(f"Resuming from epoch {start_epoch} (step {global_step})")
    else:
        log.info("Starting fresh training run")

    if start_epoch > cfg.num_epochs:
        log.info("Training already complete!")
        return

    # ── WandB ─────────────────────────────────────────────────────────────
    wandb.init(
        project=cfg.wandb_project,
        name=cfg.wandb_run_name,
        id=wandb_run_id,
        resume="allow",
        config=cfg.__dict__,
    )
    current_wandb_id = wandb.run.id

    # ── Model ─────────────────────────────────────────────────────────────
    model, processor = build_model(cfg, resume_checkpoint)
    model = model.to(device)
    model.train()

    # ── Data ──────────────────────────────────────────────────────────────
    log.info("Loading pre-tokenized datasets into RAM ...")
    train_dataset = RoboHarvestPreTokenizedDataset(
        os.path.join(cfg.dataset_dir, "train"), "train", processor,
        max_episodes=cfg.max_train_episodes)
    val_dataset   = RoboHarvestPreTokenizedDataset(
        os.path.join(cfg.dataset_dir, "val"),   "val",   processor)

    collate_fn = make_collate_fn(processor)

    train_loader = DataLoader(
        train_dataset, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=True,
        drop_last=True, collate_fn=collate_fn)
    val_loader = DataLoader(
        val_dataset, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=True,
        collate_fn=collate_fn)

    # ── Optimizer + Scheduler ─────────────────────────────────────────────
    optimizer    = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    total_steps  = (len(train_loader) // cfg.grad_accum) * cfg.num_epochs
    warmup_steps = int(total_steps * cfg.warmup_ratio)
    scheduler    = get_cosine_schedule_with_warmup(
        optimizer, warmup_steps, total_steps)

    if global_step > 0:
        log.info(f"Fast-forwarding scheduler to step {global_step} ...")
        for _ in range(global_step):
            scheduler.step()

    scaler = torch.cuda.amp.GradScaler(enabled=not cfg.bf16)

    log.info("=" * 55)
    log.info(f"Training OpenVLA-7B with LoRA (r={cfg.lora_rank})")
    log.info(f"Epochs:        {start_epoch} to {cfg.num_epochs}")
    log.info(f"Train samples: {len(train_dataset)} (in RAM, pre-tokenized)")
    log.info(f"Val samples:   {len(val_dataset)} (in RAM, pre-tokenized)")
    log.info(f"Batch size:    {cfg.batch_size} x {cfg.grad_accum} = "
             f"{cfg.batch_size * cfg.grad_accum} effective")
    log.info(f"Total steps:   {total_steps}")
    log.info(f"Warmup steps:  {warmup_steps}")
    log.info("=" * 55)

    # ── Training loop ─────────────────────────────────────────────────────
    for epoch in range(start_epoch, cfg.num_epochs + 1):
        epoch_loss = 0.0
        optimizer.zero_grad()
        t0 = time.time()

        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch}/{cfg.num_epochs}",
            unit="batch",
            ncols=100,
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]"
        )

        for step, batch in enumerate(pbar):
            with torch.cuda.amp.autocast(
                enabled=True,
                dtype=torch.bfloat16 if cfg.bf16 else torch.float16
            ):
                loss = compute_loss(model, batch, device, cfg)
                loss = loss / cfg.grad_accum

            scaler.scale(loss).backward()
            epoch_loss += loss.item() * cfg.grad_accum

            if (step + 1) % cfg.grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                lr       = scheduler.get_last_lr()[0]
                avg_loss = epoch_loss / (step + 1)

                # Update tqdm bar with current stats
                pbar.set_postfix(
                    Loss=f"{avg_loss:.4f}",
                    LR=f"{lr:.1e}",
                    refresh=False
                )

                wandb.log({
                    "train/loss":  avg_loss,
                    "train/lr":    lr,
                    "train/epoch": epoch,
                }, step=global_step)

                # Save mid-epoch checkpoint every 500 optimizer steps
                if global_step % 500 == 0:
                    mid_ckpt = os.path.join(cfg.output_dir, f"step_{global_step:06d}")
                    model.save_pretrained(mid_ckpt)
                    processor.save_pretrained(mid_ckpt)
                    save_resume_state(epoch - 0.5, global_step,
                                      best_val_loss, current_wandb_id)
                    log.info(f"  Mid-epoch checkpoint saved -> {mid_ckpt}")

        pbar.close()

        avg_train_loss = epoch_loss / len(train_loader)
        elapsed = time.time() - t0

        # Validation
        val_loss = evaluate(model, val_loader, device, cfg)
        wandb.log({"val/loss": val_loss, "train/epoch": epoch},
                  step=global_step)

        # Print clean epoch summary like the photo style
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{cfg.num_epochs} completed in {elapsed/60:.1f} minutes")
        print(f"  Train Loss: {avg_train_loss:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")
        print(f"  Val Loss:   {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_path = os.path.join(cfg.output_dir, "best_model")
            model.save_pretrained(best_path)
            processor.save_pretrained(best_path)
            print(f"  Saving best model -> {best_path}")
            wandb.run.summary["best_val_loss"] = best_val_loss
        print(f"{'='*60}\n")

        log.info(f"Epoch {epoch}/{cfg.num_epochs} | "
                 f"Train loss: {avg_train_loss:.4f} | "
                 f"Val loss: {val_loss:.4f} | "
                 f"Time: {elapsed/60:.1f}min")

        # Checkpoint + resume state every epoch
        ckpt_path = os.path.join(cfg.output_dir, f"epoch_{epoch:03d}")
        model.save_pretrained(ckpt_path)
        processor.save_pretrained(ckpt_path)
        log.info(f"  Checkpoint saved -> {ckpt_path}")
        save_resume_state(epoch, global_step, best_val_loss, current_wandb_id)

    # Final save
    final_path = os.path.join(cfg.output_dir, "final_model")
    model.save_pretrained(final_path)
    processor.save_pretrained(final_path)
    log.info(f"\nTraining complete! Final model -> {final_path}")
    wandb.finish()


if __name__ == "__main__":
    train()