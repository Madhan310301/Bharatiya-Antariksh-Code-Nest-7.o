"""Training manager script to automatically handle training resumes across restarts.

Detects latest batch-level checkpoint (latest_temp.pt) or highest epoch checkpoint
(epoch_*.pt) and passes it to the --resume argument of ml.train.
"""

import os
import subprocess
import sys
from pathlib import Path

CKPT_DIR = Path("checkpoints")


def find_resume_checkpoint() -> str:
    """Find the best checkpoint to resume from, if any."""
    if not CKPT_DIR.exists():
        return ""
        
    # 1. Check for temp batch-level checkpoint first (highest priority)
    temp_ckpt = CKPT_DIR / "latest_temp.pt"
    if temp_ckpt.exists():
        print(f"[MANAGER] Found batch-level temporary checkpoint: {temp_ckpt}")
        return str(temp_ckpt)
        
    # 2. Check for completed epoch checkpoints
    epoch_ckpts = sorted(CKPT_DIR.glob("epoch_*.pt"))
    if epoch_ckpts:
        best_epoch_ckpt = epoch_ckpts[-1]
        print(f"[MANAGER] Found completed epoch checkpoint: {best_epoch_ckpt}")
        return str(best_epoch_ckpt)
        
    return ""


def main():
    print("[MANAGER] Starting training manager...")
    
    # Ensure checkpoint directory exists
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    
    resume_path = find_resume_checkpoint()
    
    # Build command
    cmd = [
        "C:\\Users\\maddy\\AppData\\Local\\Python\\bin\\python.exe",
        "-m", "ml.train",
        "--epochs", "5",
        "--num_workers", "0",
        "--data_dir", "A:\\ISRO - Hackathon\\SatBridge\\Dataset - New\\spring",
        "--backbone", "resnet18",
        "--emb_dim", "256",
    ]
    
    if resume_path:
        cmd.extend(["--resume", resume_path])
    else:
        print("[MANAGER] No checkpoints found. Starting a fresh training run.")
        
    # Set environment variables for CPU optimization
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    env["OPENBLAS_NUM_THREADS"] = "4"
    
    print(f"[MANAGER] Executing command: {' '.join(cmd)}")
    sys.stdout.flush()
    
    # Run the training process
    try:
        result = subprocess.run(cmd, env=env, check=True)
        print("[MANAGER] Training process completed successfully.")
    except subprocess.CalledProcessError as e:
        print(f"[MANAGER] Training process exited with error: {e}")
        sys.exit(e.returncode)


if __name__ == "__main__":
    main()
