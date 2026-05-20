# Fine-Tuning OpenVLA for Autonomous Pepper Harvesting Using LoRA

**Author:** Nouhaila El Hail
**Institution:** University of Bridgeport — MS Computer Science
**Year:** 2026

---
Trained model weights available upon
    request or via [\[Google Drive link\]](https://drive.google.com/file/d/1xR4_YKXF1qqz5KFopqbkF_eJ3KZKc3L-/view?usp=sharing)

## Project Overview

This repository contains the code for fine-tuning OpenVLA-7B,
a Vision-Language-Action model, on the RoboHarvest dataset
for autonomous pepper harvesting. Training uses Low-Rank
Adaptation (LoRA), training only 1.05% of the model's
7.6 billion parameters on a single consumer GPU.

---

## Hardware Requirements

| Component   | Minimum              | Used in this work    |
|-------------|----------------------|----------------------|
| GPU         | 24GB VRAM            | NVIDIA RTX 3090      |
| RAM         | 32GB                 | 64GB                 |
| Storage     | 50GB free            | ~100GB used          |
| OS          | Linux / Windows 11   | Windows 11           |

---

## Step 1 — Clone OpenVLA

This project builds on top of the OpenVLA repository.
Clone it first:

    git clone https://github.com/openvla/openvla
    cd openvla

---

## Step 2 — Install Dependencies

    pip install -r requirements.txt

Key dependencies:
- torch==2.1.0
- transformers==4.40.1
- peft==0.10.0
- numpy==1.24.0
- zarr==2.16.0
- opencv-python==4.7.0
- wandb==0.16.0

---

## Step 3 — Download the Base Model

Download OpenVLA-7B weights from HuggingFace:

    from huggingface_hub import snapshot_download
    snapshot_download("openvla/openvla-7b",
                      local_dir="./openvla-7b")

This will download approximately 14GB.

---

## Step 4 — Download the Dataset

Request the RoboHarvest dataset from the Kantor Lab
at Carnegie Mellon University:
https://github.com/kantor-lab/roboharvest

Place the downloaded data in:

    dataset_cache/

The expected structure is:
    dataset_cache/
    ├── images.npy          (~22GB)
    ├── actions.npy
    ├── input_ids.npy
    └── attention_mask.npy

---
## Step 5 - Data Processing Pipeline:

The raw data consists of 271 GoPro episodes recorded in a greenhouse setting, each capturing a robot performing a pepper harvesting task. The data goes through an 8-step processing pipeline before being used for training:

    1- Video sorting — matches fisheye and birdseye GoPro camera pairs for each episode
    2- IMU extraction — extracts accelerometer and gyroscope data via Docker
    3- Pose extraction — uses ArUco fiducial markers and a PnP solver to compute 6-DOF pose
    4- EKF smoothing — fuses IMU and visual data to produce smooth trajectories
    5- Gripper detection — detects binary open/close state using ArUco markers on the shear mechanism
    6- Camera calibration — computes intrinsics and extrinsics, dropping 32 invalid episodes
    7- Dataset plan — builds a master index of all 271 valid episodes
    8- Zarr replay buffer — saves a structured cache of 25GB to disk


## Step 5 — (Optional) Rebuild the Cache

If you have the raw RoboHarvest recordings and want
to rebuild the pre-tokenized cache from scratch,
run the data processing pipeline in order:

    python data_processing/step00_sort_videos.py
    python data_processing/step01_extract_imu.py
    python data_processing/step02_extract_poses.py
    python data_processing/step03_ekf_smoothing.py
    python data_processing/step04_gripper_detection.py
    python data_processing/step05_camera_calibration.py
    python data_processing/step06_dataset_plan.py
    python data_processing/step07_zarr_buffer.py

Note: Step 5 requires the raw GoPro video recordings
and takes several hours to complete.

---

## Step 6 — Run Training

Two experiments are provided. To reproduce Experiment 1
(lr=2e-4, overfits after epoch 1):

    python training/train_openvla_lora_v6.py \
        --learning_rate 2e-4 \
        --num_epochs 3 \
        --max_episodes 150 \
        --output_dir checkpoints/experiment1

To reproduce Experiment 2 (lr=1e-4, stable training):

    python training/train_openvla_lora_v6.py \
        --learning_rate 1e-4 \
        --num_epochs 3 \
        --max_episodes 150 \
        --output_dir checkpoints/experiment2

Expected training time: ~71 hours per epoch on RTX 3090.

---

## Step 7 — Run Evaluation

After training, evaluate the best checkpoint on the
test set:

    python evaluation/evaluate.py \
        --checkpoint checkpoints/experiment2/best_model \
        --dataset_cache dataset_cache/

This will print:
- Test loss
- Per-dimension L1 error for all 7 action dimensions
- Gripper prediction accuracy

---

## Expected Results

| Experiment | LR    | Best Val Loss | Epoch |
|------------|-------|---------------|-------|
| Exp 1      | 2e-4  | 7.1820        | 1     |
| Exp 2      | 1e-4  | 8.3400        | 3     |

---

## Repository Structure

    my_thesis_code/
    ├── README.md
    ├── requirements.txt
    ├── training/
    │   └── train_openvla_lora_v6.py
    ├── data_processing/
    │   ├── step00_sort_videos.py
    │   ├── step01_extract_imu.py
    │   ├── step02_extract_poses.py
    │   ├── step03_ekf_smoothing.py
    │   ├── step04_gripper_detection.py
    │   ├── step05_camera_calibration.py
    │   ├── step06_dataset_plan.py
    │   └── step07_zarr_buffer.py
    └── evaluation/
        └── evaluate.py

---

## Model Weights

Trained LoRA adapter weights (~300MB) are available
upon request. Contact: nelhail@my.bridgeport.edu

The weights can also be reproduced by following
Steps 1–6 above.

---

## Citation

If you use this code or the findings of this thesis,
please cite:

    @mastersthesis{elhail2026openvla,
      author  = {Nouhaila El Hail},
      title   = {Fine-Tuning OpenVLA for Autonomous
                 Pepper Harvesting Using LoRA},
      school  = {University of Bridgeport},
      year    = {2026}
    }

---

## Acknowledgements

- OpenVLA: github.com/openvla/openvla
- RoboHarvest dataset: Kantor Lab, CMU
- Base model: LLaMA-2 (Meta AI)