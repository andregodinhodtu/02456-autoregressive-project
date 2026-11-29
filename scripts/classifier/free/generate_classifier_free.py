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
import pandas as pd
import matplotlib.pyplot as plt
import json
import os  

from torch.utils.data import DataLoader
from protgen.data.make_data import ProteinDataset, IGNORE_INDEX
from protgen.utils import set_seed

log = logging.getLogger(__name__)

def load_trained_model(model_dir: Path, vocab_size, n_classes, device: str = "cpu"):
    """Rebuild the trained language model from its Hydra config and load its weights."""
    
    train_cfg = OmegaConf.load(model_dir / ".hydra" / "config.yaml")
    
    model = instantiate(train_cfg.model, vocab_size, n_classes=n_classes) 
    
    state = torch.load(model_dir / "model.pt", map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()
    return model, train_cfg

@hydra.main(config_path="./../../../config/generate_classifier_free", config_name="default", version_base=None)
def main(cfg: DictConfig):

    out_dir = HydraConfig.get().runtime.output_dir
    log.info(f"Saving outputs to: {os.path.relpath(out_dir)}")
    
    log.info("-"*20 + "CONFIGURATION" + "-"*20 + "\n")
    log.info(OmegaConf.to_yaml(cfg))
    
    # Setting the seed for the run
    # Default is 42 in the ~/config/default.yaml
    set_seed(cfg.seed)

    # Device to use gpu if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device being used for the run: {device} \n")

    model_dir = Path(f"results/models/{cfg.trained_model.name}")
    if not model_dir.exists():
        raise FileNotFoundError(f"No trained model at {model_dir}")

    # Data loading
    # Here only to get dynamic variables about the dataset: vocab_size, sequence length, id of the beginning of sequence token
    log.info("-"*23 + "DATA" + "-"*23 + "\n")
    train_set = ProteinDataset(cfg.data.train)
    log.info(train_set)
    train_loader = DataLoader(train_set, batch_size=cfg.generate.batch_size, shuffle= False)
    vocab_size = len(train_set.vocab)
    n_classes = len(train_set.fam_to_idx)
    log.info(f"Vocabulary size: {vocab_size}, classes: {train_set.fam_to_idx}")

    # Import the model (depending on the config parameters used)
    log.info("\n" +"-"*23 + "MODEL" + "-"*23 + "\n")
    model, train_cfg = load_trained_model(model_dir, vocab_size=vocab_size, n_classes=n_classes, device=device)
    log.info(model)


    # Let's try to generate some sequences
    log.info("\n" +"-"*20 + "GENERATION" + "-"*20 + "\n")

    x, _, _, _ = next(iter(train_loader))
    max_seq_len = x.shape[1]

    max_seq_len = train_set.max_length
    bos_id = train_set.vocab["<BOS>"]
    eos_id = train_set.vocab["<EOS>"]
    pad_id = train_set.vocab["<PAD>"]
    n_seq  = cfg.generate.n_seq
    batch_size = cfg.generate.batch_size
    temperature = cfg.generate.temperature
    guidance_scale = cfg.generate.guidance_scale

    # Choice of the family to which we're steering
    # null family = no steering, the unguided baseline
    family = cfg.generate.family
    if family is None:
        target_idx = None
        target_labels = None
        guidance_scale = 0.0
        setting = "unguided"
        log.info("No family given: generating from the transformer alone (lambda = 0)")
    else:
        if family not in train_set.fam_to_idx:
            raise ValueError(f"Unknown family '{family}', expected one of {list(train_set.fam_to_idx)}")
        target_idx = train_set.fam_to_idx[family]
        target_labels = torch.full((n_seq,), target_idx, dtype=torch.long, device=device)
        setting = f"{family}_lambda{guidance_scale}"
        log.info(f"Steering towards '{family}' (class {target_idx}) with lambda = {guidance_scale}")
    

    log.info(f"Generating {n_seq} sequences of max length {max_seq_len}, batch size {batch_size}")
    log.info(f"Temperature: {temperature}")
    log.info(f"<BOS> = {bos_id}, <EOS> = {eos_id}, <PAD> = {pad_id}")
    sequences = torch.full((n_seq, 1), fill_value=bos_id, dtype=torch.long, device=device)
    
    model.eval()

    with torch.no_grad():
        for pred_round in range(max_seq_len -1): 
            sequences = sequences.to(device)

            # log p(x_i | x_<i, null), unconditionnal without labels
            logits_uncond = model(sequences, class_labels=None)[:, -1, :] #taking only the last position logits
            # <PAD> and <BOS> must never be sampled
            # So we put them to -infinity before the log softmax
            logits_uncond[:, [pad_id, bos_id]] = float("-inf")
            log_p_uncond = torch.log_softmax(logits_uncond / temperature, dim=-1)

            if target_labels is None:
                # We stop here if we didn't choose to steer
                log_p = log_p_uncond
            else:
                # log p(x_i | x_<i, y), steering towards the chosen family
                logits_cond = model(sequences, class_labels=target_labels)[:, -1, :]
                logits_cond[:, [pad_id, bos_id]] = float("-inf")
                log_p_cond = torch.log_softmax(logits_cond / temperature, dim=-1)

                # (1 + w) * log_p_cond - w * log_p_uncond
                log_p = (1.0 + guidance_scale) * log_p_cond - guidance_scale * log_p_uncond 
    
            probs = torch.nn.functional.softmax(log_p, 1)
            residues = torch.multinomial(probs, 1)

            sequences = torch.cat((sequences, residues), 1)

            # Every sequence has produced <EOS> at least once
            if (sequences == eos_id).any(dim=1).all():
                log.info(f"All sequences finished at step {pred_round + 1}")
                break

    # Suppressing all tokens after the first EOS 
    decoded_sequences = []

    for seq in sequences:
        eos_positions = (seq == eos_id).nonzero(as_tuple=True)[0] # we're on a single sequence, so we need the first dimension of the tuple only
        
        if len(eos_positions) > 0:
            seq_cropped = seq[:eos_positions[0]] #stop after the first EOS token encountered
        else: #No EOS found after the max sequence length, we still conserve the sequence
            seq_cropped = seq 
        seq_decoded = train_set.decode(seq_cropped) 
        decoded_sequences.append(seq_decoded)


    log.info("\n" +"-"*20 + "DATA EXPORT" + "-"*20 + "\n")
    # The setting columns are what let every lambda run be concatenated into a single eval
    df_decoded = pd.DataFrame({
            "sequence": decoded_sequences,
            "setting":  setting,
            "family":   family if family is not None else "none",
            "lambda":   guidance_scale,
        })
    out_file = Path(out_dir) / f"sequences_{setting}.csv"
    df_decoded.to_csv(out_file, index=False)
    log.info(f"{len(decoded_sequences)} decoded sequences have been written to {out_file}!" + "\n")
    
    n_empty = sum(s == "" for s in decoded_sequences)
    if n_empty:
        log.info(f"warning: {n_empty} sequences decoded to an empty string (<EOS> at position 1)")



    # To take a look at how some sequences are predicted, before cropping and encoding them
    # sequences_to_plot = sequences[:10]
    # log.info(f"Example of generated sequences (still encoded):")
    # for i, seq in enumerate(sequences_to_plot):
    #     log.info(f"Seq {i}: {seq.tolist()}")

    # To take a look at how some sequences are predicted, AFTER cropping and encoding them
    # sequences_to_plot = decoded_sequences[:10]
    # log.info(f"Example of generated sequences (decoded):")
    # for i, seq in enumerate(sequences_to_plot):
    #     log.info(f"Seq {i}: {seq}")


        


if __name__ == "__main__":
    start = time.time()
    log.info(f"Started:  {datetime.now():%Y-%m-%d %H:%M:%S}")
    main()
    log.info(f"Finished: {datetime.now():%Y-%m-%d %H:%M:%S}")
    log.info(f"Duration: {(time.time() - start) / 60:.1f} min")