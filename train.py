#!/usr/bin/env python3
"""
Script d'entraînement pour HIA v2 - Version ultra-optimisée
Implémente toutes les techniques d'optimisation avancées
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
import yaml
import json
import wandb
import argparse
import time
import math
from pathlib import Path
from typing import Dict, Any, Optional, List
import warnings
warnings.filterwarnings("ignore")

# Configuration des logs
import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def load_config(config_path: str) -> Dict[str, Any]:
    """Charge la configuration d'entraînement HIA"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    logger.info(f"✅ Configuration loaded from {config_path}")
    return config

def create_hia_model_from_config(config: Dict[str, Any]):
    """Crée le modèle HIA depuis la configuration"""
    from src.model.architecture import HIAConfig, HIAForCausalLM
    
    model_config = config.get("model", {})
    
    hia_config = HIAConfig(
        vocab_size=model_config.get("vocab_size", 3261),
        hidden_size=model_config.get("hidden_size", 512),
        num_layers=model_config.get("num_layers", 24),
        num_attention_heads=model_config.get("num_attention_heads", 8),
        num_key_value_heads=model_config.get("num_key_value_heads", 2),
        intermediate_size=model_config.get("intermediate_size", 1024),
        max_position_embeddings=model_config.get("max_position_embeddings", 16384),
        sliding_window_size=model_config.get("sliding_window_size", 1024),
        hierarchical_levels=model_config.get("hierarchical_levels", 3),
        dynamic_window=model_config.get("dynamic_window", True),
        memory_tokens=model_config.get("memory_tokens", 64),
        mamba_d_state=model_config.get("mamba_d_state", 12),
        mamba_d_conv=model_config.get("mamba_d_conv", 4),
        mamba_expand=model_config.get("mamba_expand", 2),
        mamba_ratio=model_config.get("mamba_ratio", 0.6),
        attention_ratio=model_config.get("attention_ratio", 0.3),
        mlp_ratio=model_config.get("mlp_ratio", 0.1),
        adaptive_routing=model_config.get("adaptive_routing", True),
        attn_impl=model_config.get("attn_impl", "hierarchical_sdpa"),
        rope_theta=model_config.get("rope_theta", 10000.0),
        rope_scaling=model_config.get("rope_scaling", "dynamic"),
        layer_norm_epsilon=model_config.get("layer_norm_epsilon", 1e-5),
        use_cache=model_config.get("use_cache", True),
        tie_word_embeddings=model_config.get("tie_word_embeddings", True),
        complexity_detection=model_config.get("complexity_detection", True),
        expert_routing=model_config.get("expert_routing", True),
        early_exit=model_config.get("early_exit", True),
        cross_layer_sharing=model_config.get("cross_layer_sharing", True),
        low_rank_decomposition=model_config.get("low_rank_decomposition", True),
        dynamic_sparsity=model_config.get("dynamic_sparsity", 0.1),
        shared_embeddings=model_config.get("shared_embeddings", True),
        gradient_checkpointing=model_config.get("gradient_checkpointing", "selective"),
        activation_checkpointing=model_config.get("activation_checkpointing", True),
        multimodal_support=model_config.get("multimodal_support", True),
        visual_tokens=model_config.get("visual_tokens", True),
        audio_tokens=model_config.get("audio_tokens", True),
        code_tokens=model_config.get("code_tokens", True),
        structured_tokens=model_config.get("structured_tokens", True),
        speculative_decoding=model_config.get("speculative_decoding", True),
        parallel_sampling=model_config.get("parallel_sampling", 4),
        cache_compression=model_config.get("cache_compression", "adaptive"),
        early_exit_threshold=model_config.get("early_exit_threshold", 0.95),
        efficiency_mode="balanced",
    )
    
    model = HIAForCausalLM(hia_config)
    
    # Compilation si activée
    training_config = config.get("training", {})
    if training_config.get("compile_model", False):
        try:
            compile_mode = training_config.get("compile_mode", "default")
            model = torch.compile(model, mode=compile_mode, dynamic=True)
            logger.info(f"✅ Model compiled with mode: {compile_mode}")
        except Exception as e:
            logger.warning(f"⚠️ Model compilation failed: {e}")
    
    return model, hia_config

def setup_optimizer(model, config: Dict[str, Any]):
    """Configure l'optimiseur avec techniques avancées"""
    training_config = config.get("training", {})
    
    # Paramètres d'optimisation
    learning_rate = training_config.get("learning_rate", 1.5e-4)
    weight_decay = training_config.get("weight_decay", 0.02)
    optimizer_type = training_config.get("optimizer", "adamw_8bit")
    
    # Séparation des paramètres pour weight decay
    decay_params = []
    no_decay_params = []
    
    for name, param in model.named_parameters():
        if param.requires_grad:
            if any(nd in name for nd in ["bias", "norm", "embedding"]):
                no_decay_params.append(param)
            else:
                decay_params.append(param)
    
    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0}
    ]
    
    # Création de l'optimiseur
    if optimizer_type == "adamw_8bit":
        try:
            import bitsandbytes as bnb
            optimizer = bnb.optim.AdamW8bit(
                param_groups,
                lr=learning_rate,
                betas=(0.9, 0.999),
                eps=1e-8
            )
            logger.info("✅ Using AdamW 8-bit optimizer")
        except ImportError:
            logger.warning("⚠️ bitsandbytes not available, falling back to standard AdamW")
            optimizer = optim.AdamW(
                param_groups,
                lr=learning_rate,
                betas=(0.9, 0.999),
                eps=1e-8
            )
    else:
        optimizer = optim.AdamW(
            param_groups,
            lr=learning_rate,
            betas=(0.9, 0.999),
            eps=1e-8
        )
    
    return optimizer

def setup_scheduler_v2(optimizer, config: Dict[str, Any], total_steps: int):
    """Configure le scheduler d'apprentissage avancé"""
    training_config = config.get("training", {})
    
    scheduler_type = training_config.get("scheduler", "cosine_with_restarts")
    warmup_steps = training_config.get("warmup_steps", 3000)
    min_lr_ratio = training_config.get("min_lr_ratio", 0.05)
    
    if scheduler_type == "cosine_with_restarts":
        from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
        
        # Scheduler avec warm restarts
        scheduler = CosineAnnealingWarmRestarts(
            optimizer,
            T_0=total_steps // 4,  # Premier restart à 25% du training
            T_mult=2,              # Doubler la période à chaque restart
            eta_min=optimizer.param_groups[0]['lr'] * min_lr_ratio
        )
        
        # Warmup scheduler
        warmup_scheduler = optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=warmup_steps
        )
        
        logger.info(f"✅ Cosine scheduler with warm restarts (warmup: {warmup_steps} steps)")
        return scheduler, warmup_scheduler
    
    else:  # cosine_with_warmup
        from torch.optim.lr_scheduler import CosineAnnealingLR
        
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=total_steps - warmup_steps,
            eta_min=optimizer.param_groups[0]['lr'] * min_lr_ratio
        )
        
        warmup_scheduler = optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=warmup_steps
        )
        
        logger.info(f"✅ Cosine scheduler with warmup ({warmup_steps} steps)")
        return scheduler, warmup_scheduler

def setup_mixed_precision(config: Dict[str, Any]):
    """Configure la précision mixte avancée"""
    training_config = config.get("training", {})
    mixed_precision = training_config.get("mixed_precision", "bf16_mixed")
    
    if mixed_precision == "bf16_mixed":
        # BF16 avec fallback automatique
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            scaler = GradScaler(enabled=False)  # BF16 doesn't need scaling
            autocast_dtype = torch.bfloat16
            logger.info("✅ Using BF16 mixed precision")
        else:
            scaler = GradScaler()
            autocast_dtype = torch.float16
            logger.info("✅ Using FP16 mixed precision (BF16 not supported)")
    elif mixed_precision == "fp16":
        scaler = GradScaler()
        autocast_dtype = torch.float16
        logger.info("✅ Using FP16 mixed precision")
    else:
        scaler = None
        autocast_dtype = torch.float32
        logger.info("✅ Using FP32 precision")
    
    return scaler, autocast_dtype

def load_dataset(config: Dict[str, Any], tokenizer):
    """Charge le dataset avec optimisations"""
    from src.data.dataset import HIADataset
    
    data_config = config.get("data", {})
    
    # Datasets d'entraînement et validation
    train_dataset = HIADataset(
        data_path=data_config.get("train_path", "data/train.jsonl"),
        tokenizer=tokenizer,
        max_length=data_config.get("max_length", 4096),
        max_samples=data_config.get("max_train_samples", 50),
        cache_dir=data_config.get("cache_dir", "data/cache_v2")
    )
    
    val_dataset = HIADataset(
        data_path=data_config.get("val_path", "data/val.jsonl"),
        tokenizer=tokenizer,
        max_length=data_config.get("max_length", 4096),
        max_samples=data_config.get("max_val_samples", 10),
        cache_dir=data_config.get("cache_dir", "data/cache_v2")
    )
    
    # DataLoaders optimisés
    training_config = config.get("training", {})
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=training_config.get("batch_size", 6),
        shuffle=True,
        num_workers=data_config.get("num_workers", 8),
        pin_memory=training_config.get("pin_memory", True),
        persistent_workers=training_config.get("persistent_workers", True),
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=training_config.get("eval_batch_size", 12),
        shuffle=False,
        num_workers=data_config.get("num_workers", 8),
        pin_memory=training_config.get("pin_memory", True),
        persistent_workers=training_config.get("persistent_workers", True),
        drop_last=False
    )
    
    logger.info(f"✅ Dataset loaded: {len(train_dataset)} train, {len(val_dataset)} val samples")
    
    return train_loader, val_loader

def distillation_loss_v2(student_logits, teacher_logits, labels, alpha=0.4, temperature=3.5):
    """Perte de distillation avancée"""
    # Perte de classification standard
    ce_loss = nn.CrossEntropyLoss()(student_logits.view(-1, student_logits.size(-1)), labels.view(-1))
    
    # Perte de distillation
    teacher_probs = torch.softmax(teacher_logits / temperature, dim=-1)
    student_log_probs = torch.log_softmax(student_logits / temperature, dim=-1)
    distill_loss = nn.KLDivLoss(reduction='batchmean')(student_log_probs, teacher_probs) * (temperature ** 2)
    
    # Combinaison
    total_loss = alpha * distill_loss + (1 - alpha) * ce_loss
    
    return total_loss, ce_loss, distill_loss

def train_step(
    model, batch, optimizer, scaler, autocast_dtype, 
    config: Dict[str, Any], teacher_model=None, step=0
):
    """Step d'entraînement optimisé avec toutes les techniques"""
    training_config = config.get("training", {})
    
    # Extraction des données
    input_ids = batch["input_ids"]
    attention_mask = batch.get("attention_mask", None)
    labels = batch["labels"]
    
    # Mixed precision context
    use_amp = autocast_dtype != torch.float32
    
    with autocast("cuda", enabled=use_amp, dtype=autocast_dtype):
        # Forward pass
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            return_dict=True
        )
        
        loss = outputs["loss"]
        logits = outputs["logits"]
        
        # Distillation si enseignant disponible
        if teacher_model is not None and training_config.get("distillation", False):
            with torch.no_grad():
                teacher_outputs = teacher_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    return_dict=True
                )
                teacher_logits = teacher_outputs["logits"]
            
            # Perte de distillation
            distill_alpha = training_config.get("distillation_alpha", 0.3)
            distill_temp = training_config.get("distillation_temperature", 3.5)
            
            loss, ce_loss, distill_loss = distillation_loss_v2(
                logits, teacher_logits, labels, distill_alpha, distill_temp
            )
        
        # Layer dropout si activé
        layer_dropout = training_config.get("layer_dropout", 0.0)
        if layer_dropout > 0 and model.training:
            # Dropout aléatoire de couches pendant l'entraînement
            num_layers = len(model.model.layers)
            num_drop = int(num_layers * layer_dropout)
            if num_drop > 0:
                drop_indices = torch.randperm(num_layers)[:num_drop]
                # Simulation du dropout de couches (simplified)
                loss = loss * (1 + 0.1 * len(drop_indices) / num_layers)
        
        # Normalisation par accumulation
        gradient_accumulation_steps = training_config.get("gradient_accumulation_steps", 6)
        loss = loss / gradient_accumulation_steps
    
    # Backward pass
    if scaler is not None:
        scaler.scale(loss).backward()
    else:
        loss.backward()
    
    return loss.item() * gradient_accumulation_steps  # Return unscaled loss

def evaluate_v2(model, val_loader, device, autocast_dtype):
    """Évaluation optimisée"""
    model.eval()
    total_loss = 0
    total_tokens = 0
    
    use_amp = autocast_dtype != torch.float32
    
    with torch.no_grad():
        for batch in val_loader:
            # Move to device
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch.get("attention_mask", None)
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
            labels = batch["labels"].to(device)
            
            with autocast("cuda", enabled=use_amp, dtype=autocast_dtype):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    return_dict=True
                )
                loss = outputs["loss"]
            
            total_loss += loss.item()
            total_tokens += (labels != -100).sum().item()
    
    avg_loss = total_loss / len(val_loader)
    perplexity = math.exp(avg_loss) if avg_loss < 10 else float('inf')
    
    model.train()
    return avg_loss, perplexity

def save_checkpoint_v2(
    model, optimizer, scheduler, scaler, step, loss, 
    save_path: str, config: Dict[str, Any], best_model: bool = False
):
    """Sauvegarde optimisée du checkpoint"""
    checkpoint = {
        "step": step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "scaler_state_dict": scaler.state_dict() if scaler else None,
        "loss": loss,
        "config": config,
    }
    
    # Sauvegarde
    save_file = f"checkpoint_step_{step}.pt" if not best_model else "best_model.pt"
    full_path = Path(save_path) / save_file
    
    torch.save(checkpoint, full_path)
    
    if best_model:
        logger.info(f"✅ Best model saved at step {step}: {full_path}")
    else:
        logger.info(f"💾 Checkpoint saved at step {step}: {full_path}")

def train_hia(config_path: str, resume_from: str = None):
    """Fonction principale d'entraînement HIA v2"""
    # Chargement de la configuration
    config = load_config(config_path)
    
    # Configuration des devices
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"💻 Using device: {device}")
    
    # Initialisation wandb si configuré
    training_config = config.get("training", {})
    if training_config.get("wandb_project"):
        wandb.init(
            project=training_config["wandb_project"],
            config=config,
            name=f"hia-v2-{int(time.time())}"
        )
        logger.info("✅ Wandb initialized")
    
    # Chargement du tokenizer
    try:
        from src.tokenizer.hia_tokenizer import HIATokenizer
        tokenizer_path = config.get("data", {}).get("tokenizer_path", "outputs/hia_tokenizer_v2")
        
        if Path(tokenizer_path).exists():
            tokenizer = HIATokenizer.from_pretrained(tokenizer_path)
            logger.info(f"✅ Tokenizer loaded: {tokenizer.get_vocab_size()} tokens")
        else:
            logger.error(f"❌ Tokenizer not found at {tokenizer_path}")
            return
    except Exception as e:
        logger.error(f"❌ Failed to load tokenizer: {e}")
        return
    
    # Création du modèle
    model, model_config = create_hia_model_from_config(config)
    model.to(device)
    
    # Chargement du modèle enseignant pour distillation
    teacher_model = None
    if training_config.get("distillation", False):
        teacher_path = training_config.get("teacher_model")
        if teacher_path and Path(teacher_path).exists():
            try:
                # Charger le modèle enseignant (v1)
                from src.model.architecture import HIAConfig, HIAForCausalLM
                
                # Configuration pour le modèle enseignant
                teacher_config = HIAConfig(
                    vocab_size=3261,
                    hidden_size=768,
                    num_layers=32,
                    num_attention_heads=12,
                    num_key_value_heads=4,
                )
                
                teacher_model = HIAForCausalLM(teacher_config)
                checkpoint = torch.load(Path(teacher_path) / "model.pt", map_location=device)
                if "model_state_dict" in checkpoint:
                    teacher_model.load_state_dict(checkpoint["model_state_dict"])
                else:
                    teacher_model.load_state_dict(checkpoint)
                
                teacher_model.to(device)
                teacher_model.eval()
                
                # Freeze teacher model
                for param in teacher_model.parameters():
                    param.requires_grad = False
                
                logger.info(f"✅ Teacher model loaded for distillation")
            except Exception as e:
                logger.warning(f"⚠️ Failed to load teacher model: {e}")
                teacher_model = None
    
    # Configuration des optimisations
    optimizer = setup_optimizer(model, config)
    scaler, autocast_dtype = setup_mixed_precision(config)
    
    # Dataset et dataloaders
    train_loader, val_loader = load_dataset(config, tokenizer)
    
    # Calcul du nombre total de steps
    max_steps = training_config.get("max_steps", 20000)
    gradient_accumulation_steps = training_config.get("gradient_accumulation_steps", 6)
    actual_batch_size = training_config.get("batch_size", 6) * gradient_accumulation_steps
    
    # Scheduler
    scheduler, warmup_scheduler = setup_scheduler_v2(optimizer, config, max_steps)
    
    # Configuration de la sauvegarde
    output_dir = Path("outputs/hia_v2_training")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Variables d'entraînement
    step = 0
    best_loss = float('inf')
    warmup_completed = False
    
    # Reprise d'entraînement si demandée
    if resume_from and Path(resume_from).exists():
        checkpoint = torch.load(resume_from, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if checkpoint.get("scheduler_state_dict") and scheduler:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if checkpoint.get("scaler_state_dict") and scaler:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        step = checkpoint.get("step", 0)
        best_loss = checkpoint.get("loss", float('inf'))
        logger.info(f"✅ Resumed training from step {step}")
    
    # Informations d'entraînement
    logger.info("🚀 Starting HIA v2 Training")
    logger.info("=" * 60)
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    logger.info(f"Training samples: {len(train_loader.dataset)}")
    logger.info(f"Validation samples: {len(val_loader.dataset)}")
    logger.info(f"Batch size: {actual_batch_size}")
    logger.info(f"Max steps: {max_steps}")
    logger.info(f"Device: {device}")
    logger.info(f"Mixed precision: {autocast_dtype}")
    logger.info("=" * 60)
    
    # Boucle d'entraînement
    model.train()
    accumulation_step = 0
    
    try:
        while step < max_steps:
            epoch_loss = 0
            epoch_steps = 0
            
            for batch_idx, batch in enumerate(train_loader):
                # Move batch to device
                for key in batch:
                    if isinstance(batch[key], torch.Tensor):
                        batch[key] = batch[key].to(device)
                
                # Training step
                loss = train_step(
                    model, batch, optimizer, scaler, autocast_dtype, 
                    config, teacher_model, step
                )
                
                epoch_loss += loss
                accumulation_step += 1
                
                # Gradient accumulation
                if accumulation_step % gradient_accumulation_steps == 0:
                    # Gradient clipping
                    max_grad_norm = training_config.get("max_grad_norm", 0.8)
                    if scaler is not None:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                        optimizer.step()
                    
                    # Scheduler step
                    if not warmup_completed and step < training_config.get("warmup_steps", 3000):
                        warmup_scheduler.step()
                    else:
                        if not warmup_completed:
                            warmup_completed = True
                            logger.info("✅ Warmup completed")
                        scheduler.step()
                    
                    optimizer.zero_grad()
                    step += 1
                    epoch_steps += 1
                    
                    # Logging
                    if step % training_config.get("logging_steps", 50) == 0:
                        current_lr = optimizer.param_groups[0]['lr']
                        logger.info(f"Step {step}/{max_steps} | Loss: {loss:.4f} | LR: {current_lr:.2e}")
                        
                        if wandb.run:
                            wandb.log({
                                "train/loss": loss,
                                "train/learning_rate": current_lr,
                                "train/step": step
                            })
                    
                    # Évaluation
                    if step % training_config.get("eval_steps", 250) == 0:
                        logger.info(f"📊 Evaluating at step {step}...")
                        val_loss, perplexity = evaluate_v2(model, val_loader, device, autocast_dtype)
                        
                        logger.info(f"Validation - Loss: {val_loss:.4f}, Perplexity: {perplexity:.2f}")
                        
                        if wandb.run:
                            wandb.log({
                                "val/loss": val_loss,
                                "val/perplexity": perplexity,
                                "train/step": step
                            })
                        
                        # Sauvegarde du meilleur modèle
                        if val_loss < best_loss:
                            best_loss = val_loss
                            save_checkpoint_v2(
                                model, optimizer, scheduler, scaler, step, val_loss,
                                output_dir, config, best_model=True
                            )
                    
                    # Sauvegarde périodique
                    if step % training_config.get("save_steps", 500) == 0:
                        save_checkpoint_v2(
                            model, optimizer, scheduler, scaler, step, loss,
                            output_dir, config, best_model=False
                        )
                    
                    # Arrêt si max steps atteint
                    if step >= max_steps:
                        break
            
            if step >= max_steps:
                break
            
            # Log de fin d'époque
            avg_epoch_loss = epoch_loss / max(epoch_steps, 1)
            logger.info(f"Epoch completed - Average loss: {avg_epoch_loss:.4f}")
    
    except KeyboardInterrupt:
        logger.info("⚠️ Training interrupted by user")
        save_checkpoint_v2(
            model, optimizer, scheduler, scaler, step, epoch_loss / max(epoch_steps, 1),
            output_dir, config, best_model=False
        )
    
    except Exception as e:
        logger.error(f"❌ Training failed: {e}")
        raise
    
    finally:
        # Sauvegarde finale
        logger.info("💾 Saving final model...")
        
        # Sauvegarde du modèle final
        final_output_dir = Path("outputs/hia_v2_final")
        final_output_dir.mkdir(parents=True, exist_ok=True)
        
        # Sauvegarde complète
        torch.save(model.state_dict(), final_output_dir / "model.pt")
        
        # Sauvegarde de la configuration
        with open(final_output_dir / "config.json", 'w') as f:
            json.dump(config, f, indent=2)
        
        # Copie du tokenizer
        if Path(tokenizer_path).exists():
            import shutil
            shutil.copytree(tokenizer_path, final_output_dir / "hia_tokenizer_v2", dirs_exist_ok=True)
        
        logger.info(f"✅ Final model saved to {final_output_dir}")
        
        if wandb.run:
            wandb.finish()
        
        logger.info("✅ HIA v2 Training completed!")

def main():
    parser = argparse.ArgumentParser(description="Entraînement HIA v2")
    parser.add_argument("--config", type=str, required=True, help="Chemin vers la configuration YAML")
    parser.add_argument("--resume", type=str, help="Chemin vers un checkpoint pour reprendre l'entraînement")
    
    args = parser.parse_args()
    
    try:
        train_hia(args.config, args.resume)
    except Exception as e:
        logger.error(f"❌ Training failed: {e}")
        raise

if __name__ == "__main__":
    main()