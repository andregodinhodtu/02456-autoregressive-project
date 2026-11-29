"""
Example:
uv run python scripts/generative/test_generative.py trained_model.name=transformer/best_transformer
uv run python scripts/generative/test_generative.py trained_model.name=mlp/simple_mlp_baseline
"""

import hydra
from omegaconf import DictConfig, OmegaConf
from hydra.utils import instantiate
from hydra.core.hydra_config import HydraConfig

import logging
from pathlib import Path
import time
from datetime import datetime

import torch
import numpy as np
import matplotlib.pyplot as plt
import json
import os  

from torch.utils.data import DataLoader
from protgen.data.make_data import ProteinDataset, IGNORE_INDEX
from protgen.utils import set_seed

log = logging.getLogger(__name__)

def load_trained_model(model_dir: Path, vocab_size, n_classes, device: str = "cpu"):
    
    # 1. Read the training config saved by Hydra
    train_cfg = OmegaConf.load(model_dir / ".hydra" / "config.yaml")

    # 2. Rebuild the architecture from that config
    model = instantiate(train_cfg.model, vocab_size, n_classes=n_classes) 
    
    # 3. Load the weights
    state = torch.load(model_dir / "model.pt", map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()
    return model, train_cfg

@hydra.main(config_path="./../../../config/test_classifier_free", config_name="default", version_base=None)
def main(cfg: DictConfig):
    
    model_dir = Path(f"results/models/{cfg.trained_model.name}")
    out_dir = HydraConfig.get().runtime.output_dir
    log.info(f"Saving outputs to: {os.path.relpath(out_dir)}")
    
    if not model_dir.exists():
        raise FileNotFoundError(f"No trained model at {model_dir}")

    log.info("-"*20 + "CONFIGURATION" + "-"*20 + "\n")
    log.info(OmegaConf.to_yaml(cfg))
    
    # Setting the seed for the run
    # Default is 42 in the ~/config/default.yaml
    set_seed(cfg.seed)

    # Device to use gpu if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log.info(f"Device being used for the run: {device} \n")

    # Data loading
    # Loading Testing only
    log.info("-"*23 + "DATA" + "-"*23 + "\n")
    test_set = ProteinDataset(cfg.data.test)
    log.info(test_set)
    test_loader = DataLoader(test_set, batch_size=cfg.test.batch_size, shuffle= False)
    vocab_size = len(test_set.vocab)
    n_classes = len(test_set.fam_to_idx)
    log.info(f"Vocabulary size: {vocab_size}")
    log.info(f"Number of classes: {n_classes}")

    log.info("\n" +"-"*23 + "MODEL" + "-"*23 + "\n")
    model, train_cfg = load_trained_model(model_dir, vocab_size, n_classes, device)
    log.info(model)

    # Loss functions
    log.info("\n" + "-"*20 + "LOSS FUNCTION" + "-"*20 + "\n")
    # mean over a batch
    loss_fn = instantiate(cfg.loss_fn, ignore_index=IGNORE_INDEX)
    # for the exact per-token test loss
    loss_fn_sum = instantiate(cfg.loss_fn, ignore_index=IGNORE_INDEX, reduction="sum") 
    log.info(f"{loss_fn}, ignoring index: {IGNORE_INDEX}")

    # Shape check (first batch only)
    log.info("\n" + "-"*20 + "SHAPE CHECK" + "-"*20 + "\n")
    x, y, labs, _ = next(iter(test_loader))
    x, y, labs = x.to(device), y.to(device), labs.to(device)
    
    with torch.no_grad():
        logits = model(x)
        batch_loss_mean = loss_fn(logits.transpose(1, 2), y).item()      # mean over real tokens
        batch_loss_sum = loss_fn_sum(logits.transpose(1, 2), y).item()   # sum over real tokens

    n_real = (y != IGNORE_INDEX).sum().item()
    log.info(f"Real (non-padding) targets in this batch: {n_real} of {y.numel()}")

    B, T = x.shape
    log.info(f"x (inputs):      {tuple(x.shape)}  [batch, seq_len]")
    log.info(f"y (targets):     {tuple(y.shape)}  [batch, seq_len]")
    log.info(f"labs (class labels):   {tuple(labs.shape)}  [batch]  (min={labs.min().item()}, max={labs.max().item()}, null={model.null_class})")
    log.info(f"logits (output): {tuple(logits.shape)}  [batch, seq_len, vocab]")
    

    n_real = (y != IGNORE_INDEX).sum().item()
    
    log.info(f"First batch, mean loss:            {batch_loss_mean:.4f}")
    log.info(f"First batch, sum loss / real tokens: {batch_loss_sum / n_real:.4f}")
    assert abs(batch_loss_mean - batch_loss_sum / n_real) < 1e-4, "sum/count does not match mean, check ignore_index"
    log.info(f"Random guess = ln(vocab) = {np.log(vocab_size):.4f}")

    n_params = sum(p.numel() for p in model.parameters())
    log.info(f"Parameters: {n_params:,}")

    log.info("\n" +"-"*20 + "TESTING" + "-"*20 + "\n")
    model.eval()

    total_loss_mixed, total_loss_cond, total_loss_uncond, total_tokens = 0.0, 0.0, 0.0, 0
    test_gen = torch.Generator(device=device).manual_seed(cfg.seed) #random generator, fixed to a seed for reproducibility
    
    with torch.no_grad():
        
        for inputs, targets, labels, _ in test_loader:

            # Inputs and targets to device
            inputs, targets, labels = inputs.to(device), targets.to(device), labels.to(device)

            test_label_mask = torch.rand(labels.shape, generator=test_gen, device=device) < train_cfg.train.label_dropout
            test_labels_masked = labels.clone()
            test_labels_masked[test_label_mask] = model.null_class
            test_output_mixed = model(inputs, class_labels = test_labels_masked)
            total_loss_mixed += loss_fn_sum(test_output_mixed.transpose(1, 2), targets).item()

            # # Outputs out of the model
            output = model(inputs, class_labels = labels)

            # # Per-token method: sum of the loss over real tokens, and how many there are
            total_loss_cond += loss_fn_sum(output.transpose(1, 2), targets).item()
            total_tokens += (targets != IGNORE_INDEX).sum().item()


            # #Second test without the class labels
            output_uncond = model(inputs, class_labels = None)
            total_loss_uncond += loss_fn_sum(output_uncond.transpose(1, 2), targets).item()


    test_loss_mixed = total_loss_mixed / total_tokens
    test_loss_cond = total_loss_cond / total_tokens      # exact per-token loss
    test_loss_uncond = total_loss_uncond / total_tokens

    log.info(f"Test loss (mixed labels):       {test_loss_mixed:.4f}")
    log.info(f"Test perplexity (mixed labels): {float(np.exp(test_loss_mixed)):.2f}")
    log.info(f"Test loss (cond / uncond):       {test_loss_cond:.4f} / {test_loss_uncond:.4f}")
    log.info(f"Test perplexity (cond / uncond): {float(np.exp(test_loss_cond)):.2f} / {float(np.exp(test_loss_uncond)):.2f}")

    with open(f"{out_dir}/metrics.json", "w") as f:
        json.dump({
            "test_loss_mixed": test_loss_mixed,
            "test_perplexity_mixed": float(np.exp(test_loss_mixed)),
            "test_loss_cond": test_loss_cond,
            "test_loss_uncond": test_loss_uncond,
            "test_perplexity_cond": float(np.exp(test_loss_cond)),
            "test_perplexity_uncond": float(np.exp(test_loss_uncond)),
            "n_tokens": total_tokens,
        }, f, indent=2)
    
if __name__ == "__main__":
    start = time.time()
    log.info(f"Started:  {datetime.now():%Y-%m-%d %H:%M:%S}")
    main()
    log.info(f"Finished: {datetime.now():%Y-%m-%d %H:%M:%S}")
    log.info(f"Duration: {(time.time() - start) / 60:.1f} min")