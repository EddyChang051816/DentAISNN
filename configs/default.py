"""
Default configuration for DentalSNN training.
"""


class Config:
    # --- Data ---
    data_root: str = "./dataset"
    image_size: int = 224
    batch_size: int = 16
    num_workers: int = 0

    # --- Model ---
    num_classes: int = 4
    timesteps: int = 2          # SNN timesteps (T)
    v_th1: float = 1.0          # Primary firing threshold
    beta: float = 2.0           # Secondary threshold multiplier
    alpha: float = 2.0          # Surrogate gradient sharpness

    # --- Training ---
    num_epochs: int = 100
    learning_rate: float = 4e-4
    weight_decay: float = 0.02
    lambda_energy: float = 1e-4  # Energy regularisation coefficient

    # --- Output ---
    save_dir: str = "./outputs"
    best_model_name: str = "best_dental_snn.pth"
    log_name: str = "training_log.xlsx"
