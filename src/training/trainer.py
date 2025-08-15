"""
HIA-Model : Système d'entraînement ultra-optimisé
Implémente les techniques d'entraînement avancées avec support complet pour HIA
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
import logging
from tqdm.auto import tqdm
import time
import math
import json
import numpy as np
from typing import Dict, Any, Optional, Tuple, List, Union
import wandb
from pathlib import Path
from dataclasses import dataclass
import warnings

from ..model import HIAForCausalLM, HIAConfig, create_hia_model
from ..tokenizer import HIATokenizer

logger = logging.getLogger(__name__)

@dataclass
class TrainingMetrics:
    """Métriques d'entraînement pour tracking"""
    loss: float = 0.0
    learning_rate: float = 0.0
    gradient_norm: float = 0.0
    step_time: float = 0.0
    tokens_per_second: float = 0.0
    memory_usage: Dict[str, float] = None
    perplexity: float = 0.0
    
    def __post_init__(self):
        if self.memory_usage is None:
            self.memory_usage = {}

class AdaptiveLRScheduler:
    """Scheduler adaptatif qui ajuste le LR basé sur les métriques"""
    
    def __init__(self, optimizer, warmup_steps=1000, patience=5, factor=0.5, min_lr=1e-7):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.patience = patience
        self.factor = factor
        self.min_lr = min_lr
        self.best_loss = float('inf')
        self.wait = 0
        self.step_count = 0
        
    def step(self, loss=None):
        self.step_count += 1
        
        # Phase de warmup
        if self.step_count <= self.warmup_steps:
            lr = self.optimizer.param_groups[0]['lr'] * (self.step_count / self.warmup_steps)
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr
            return
        
        # Ajustement adaptatif
        if loss is not None:
            if loss < self.best_loss:
                self.best_loss = loss
                self.wait = 0
            else:
                self.wait += 1
                
            if self.wait >= self.patience:
                for param_group in self.optimizer.param_groups:
                    new_lr = max(param_group['lr'] * self.factor, self.min_lr)
                    param_group['lr'] = new_lr
                    logger.info(f"Réduction LR: {param_group['lr']:.2e}")
                self.wait = 0

class EarlyStopping:
    """Early stopping avec monitoring des métriques"""
    
    def __init__(self, patience=10, min_delta=1e-4, mode='min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_score = float('inf') if mode == 'min' else float('-inf')
        self.counter = 0
        
    def __call__(self, score):
        if self.mode == 'min':
            improved = score < self.best_score - self.min_delta
        else:
            improved = score > self.best_score + self.min_delta
            
        if improved:
            self.best_score = score
            self.counter = 0
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience

class MemoryProfiler:
    """Profileur mémoire avancé"""
    
    def __init__(self):
        self.peak_memory = 0
        self.current_memory = 0
        
    def update(self):
        if torch.cuda.is_available():
            self.current_memory = torch.cuda.memory_allocated() / 1024**3  # GB
            self.peak_memory = max(self.peak_memory, self.current_memory)
        
    def get_stats(self):
        self.update()
        return {
            "current_gb": self.current_memory,
            "peak_gb": self.peak_memory,
            "reserved_gb": torch.cuda.memory_reserved() / 1024**3 if torch.cuda.is_available() else 0
        }
    
    def reset(self):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self.peak_memory = 0

class HIATrainer:
    """Trainer ultra-optimisé pour HIA-Model avec toutes les techniques avancées"""
    
    def __init__(
        self,
        model: HIAForCausalLM,
        config: HIAConfig,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        training_config: Optional[Dict] = None,
        output_dir: str = "./outputs",
        device: str = "auto",
        tokenizer: Optional[HIATokenizer] = None,
        resume_from_checkpoint: Optional[str] = None,
    ):
        self.model = model
        self.config = config
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.tokenizer = tokenizer
        self.training_config = training_config or {}
        
        # Device configuration
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
            
        logger.info(f"Using device: {self.device}")
        self.model.to(self.device)
        
        # Répertoire de sortie
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Configuration d'entraînement
        self._setup_training_params()
        self._setup_optimizations()
        self._setup_monitoring()
        
        # Initialisation des composants
        self.optimizer = self._create_optimizer()
        self.scheduler = self._create_scheduler()
        self.scaler = self._setup_mixed_precision()
        
        # Métriques et état
        self.global_step = 0
        self.epoch = 0
        self.best_val_loss = float('inf')
        self.training_history = []
        
        # Reprise depuis checkpoint si spécifié
        if resume_from_checkpoint:
            self.load_checkpoint(resume_from_checkpoint)
            
        logger.info(f"Trainer initialisé - {sum(p.numel() for p in model.parameters()):,} paramètres")

    def _setup_training_params(self):
        """Configuration des paramètres d'entraînement avec valeurs par défaut robustes"""
        tc = self.training_config
        
        # Paramètres de base avec conversion de type sécurisée
        self.learning_rate = float(tc.get("learning_rate", 1e-4))
        self.weight_decay = float(tc.get("weight_decay", 0.01))
        self.max_grad_norm = float(tc.get("max_grad_norm", 1.0))
        self.warmup_steps = int(tc.get("warmup_steps", 1000))
        self.max_steps = int(tc.get("max_steps", 50000))
        self.save_steps = int(tc.get("save_steps", 5000))
        self.eval_steps = int(tc.get("eval_steps", 1000))
        self.logging_steps = int(tc.get("logging_steps", 100))
        self.gradient_accumulation_steps = int(tc.get("gradient_accumulation_steps", 1))
        
        # Techniques avancées
        self.use_8bit_optimizer = tc.get("optimizer", "adamw") == "adamw_8bit"
        self.gradient_checkpointing = tc.get("gradient_checkpointing", False)
        self.layer_dropout = float(tc.get("layer_dropout", 0.0))
        self.label_smoothing = float(tc.get("label_smoothing", 0.0))
        
        # Knowledge distillation
        self.use_distillation = tc.get("distillation", False)
        self.distillation_alpha = float(tc.get("distillation_alpha", 0.5))
        self.teacher_model_path = tc.get("teacher_model", None)
        
        # Curriculum learning
        self.progressive_growing = tc.get("progressive_growing", False)
        self.curriculum_learning = tc.get("curriculum_learning", False)

    def _setup_optimizations(self):
        """Configuration des optimisations système"""
        # Configuration CUDA si disponible
        if torch.cuda.is_available():
            # Optimisations matmul
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
            
            # Optimisations mémoire
            torch.cuda.empty_cache()
            
        # Configuration de la précision mixte
        self.mixed_precision = self.training_config.get("mixed_precision", "bf16")
        if self.mixed_precision == "fp16":
            self.autocast_dtype = torch.float16
        elif self.mixed_precision == "bf16":
            self.autocast_dtype = torch.bfloat16
        else:
            self.autocast_dtype = None
            
        # Gradient checkpointing
        if self.gradient_checkpointing and hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable()

    def _setup_monitoring(self):
        """Configuration du monitoring et profiling"""
        self.memory_profiler = MemoryProfiler()
        
        # Early stopping
        early_stopping_config = self.training_config.get("early_stopping", {})
        if early_stopping_config.get("enabled", False):
            self.early_stopping = EarlyStopping(
                patience=early_stopping_config.get("patience", 10),
                min_delta=early_stopping_config.get("min_delta", 1e-4)
            )
        else:
            self.early_stopping = None
            
        # Wandb
        wandb_config = self.training_config.get("wandb", {})
        if wandb_config.get("enabled", False):
            self._init_wandb(wandb_config.get("project", "hia-training"))

    def _init_wandb(self, project_name: str):
        """Initialisation de Weights & Biases"""
        try:
            wandb_config = {
                "model_params": sum(p.numel() for p in self.model.parameters()),
                "vocab_size": self.config.vocab_size,
                "hidden_size": self.config.hidden_size,
                "num_layers": self.config.num_layers,
                "learning_rate": self.learning_rate,
                "weight_decay": self.weight_decay,
                "max_steps": self.max_steps,
                "batch_size": self.train_dataloader.batch_size,
                "mixed_precision": self.mixed_precision,
                "gradient_checkpointing": self.gradient_checkpointing,
            }
            
            if self.tokenizer:
                tokenizer_stats = self.tokenizer.get_stats()
                wandb_config.update({
                    "tokenizer_vocab_size": self.tokenizer.get_vocab_size(),
                    "tokenizer_cache_hit_rate": tokenizer_stats.get("cache_hit_rate", 0),
                })
            
            wandb.init(
                project=project_name,
                config=wandb_config,
                name=f"hia-{time.strftime('%Y%m%d-%H%M%S')}",
                tags=["hia", "optimized"]
            )
            logger.info("Wandb initialisé")
        except Exception as e:
            logger.warning(f"Échec initialisation Wandb: {e}")

    def _create_optimizer(self):
        """Création de l'optimiseur avec support 8-bit"""
        optimizer_name = self.training_config.get("optimizer", "adamw")
        
        # Groupes de paramètres avec weight decay différentiel
        no_decay = ["bias", "layer_norm", "layernorm", "norm"]
        param_groups = [
            {
                "params": [p for n, p in self.model.named_parameters() 
                          if not any(nd in n.lower() for nd in no_decay)],
                "weight_decay": self.weight_decay,
            },
            {
                "params": [p for n, p in self.model.named_parameters() 
                          if any(nd in n.lower() for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]
        
        if self.use_8bit_optimizer:
            try:
                import bitsandbytes as bnb
                optimizer = bnb.optim.AdamW8bit(
                    param_groups,
                    lr=self.learning_rate,
                    betas=(0.9, 0.999),
                    eps=1e-8
                )
                logger.info("Utilisation d'AdamW 8-bit")
            except ImportError:
                logger.warning("bitsandbytes non disponible, utilisation d'AdamW standard")
                optimizer = optim.AdamW(param_groups, lr=self.learning_rate)
        else:
            optimizer = optim.AdamW(param_groups, lr=self.learning_rate)
            
        return optimizer

    def _create_scheduler(self):
        """Création du scheduler avec support adaptatif"""
        scheduler_type = self.training_config.get("scheduler", "cosine_with_warmup")
        
        if scheduler_type == "adaptive":
            return AdaptiveLRScheduler(
                self.optimizer,
                warmup_steps=self.warmup_steps,
                patience=self.training_config.get("lr_patience", 5),
                factor=self.training_config.get("lr_factor", 0.5)
            )
        else:
            # Scheduler classique avec warmup + cosine
            warmup_scheduler = LinearLR(
                self.optimizer,
                start_factor=0.01,
                end_factor=1.0,
                total_iters=self.warmup_steps
            )
            
            cosine_scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=max(1, self.max_steps - self.warmup_steps),
                eta_min=self.learning_rate * 0.1
            )
            
            return SequentialLR(
                self.optimizer,
                schedulers=[warmup_scheduler, cosine_scheduler],
                milestones=[self.warmup_steps]
            )

    def _setup_mixed_precision(self):
        """Configuration de la précision mixte"""
        if self.autocast_dtype == torch.float16 and torch.cuda.is_available():
            return torch.cuda.amp.GradScaler()
        return None

    def train(self):
        """Boucle d'entraînement principale avec toutes les optimisations"""
        logger.info(f"🚀 Début de l'entraînement HIA pour {self.max_steps} steps")
        logger.info(f"📊 Paramètres: {sum(p.numel() for p in self.model.parameters()):,}")
        logger.info(f"💻 Device: {self.device} | Précision: {self.mixed_precision}")
        
        self.model.train()
        total_loss = 0.0
        start_time = time.time()
        
        # Barre de progression
        pbar = tqdm(
            total=self.max_steps,
            desc="Training HIA",
            dynamic_ncols=True,
            postfix={"loss": "N/A", "lr": f"{self.learning_rate:.2e}"}
        )
        
        # Boucle d'entraînement
        step = 0
        for epoch in range(999999):  # Boucle infinie contrôlée par max_steps
            self.epoch = epoch
            
            for batch_idx, batch in enumerate(self.train_dataloader):
                if self.global_step >= self.max_steps:
                    break
                
                step_start_time = time.time()
                
                # Step d'entraînement
                metrics = self._training_step(batch)
                total_loss += metrics.loss
                
                # Accumulation des gradients
                if (step + 1) % self.gradient_accumulation_steps == 0:
                    self._optimizer_step()
                    self.global_step += 1
                    pbar.update(1)
                    
                    # Logging périodique
                    if self.global_step % self.logging_steps == 0:
                        avg_loss = total_loss / self.logging_steps
                        metrics.loss = avg_loss
                        metrics.step_time = time.time() - step_start_time
                        metrics.tokens_per_second = self._calculate_throughput(metrics.step_time)
                        
                        self._log_metrics(metrics)
                        self._update_progress_bar(pbar, metrics)
                        
                        total_loss = 0.0
                    
                    # Évaluation
                    if self.val_dataloader and self.global_step % self.eval_steps == 0:
                        val_metrics = self._evaluate()
                        
                        # Early stopping
                        if self.early_stopping:
                            if self.early_stopping(val_metrics.loss):
                                logger.info("Early stopping déclenché")
                                break
                        
                        # Sauvegarde du meilleur modèle
                        if val_metrics.loss < self.best_val_loss:
                            self.best_val_loss = val_metrics.loss
                            self._save_checkpoint("best_model")
                        
                        self.model.train()
                    
                    # Sauvegarde périodique
                    if self.global_step % self.save_steps == 0:
                        self._save_checkpoint(f"checkpoint-{self.global_step}")
                
                step += 1
            
            if self.global_step >= self.max_steps:
                break
        
        # Fin de l'entraînement
        training_time = time.time() - start_time
        self._save_checkpoint("final_model")
        
        logger.info(f"✅ Entraînement terminé en {training_time/3600:.2f}h")
        logger.info(f"📈 Meilleure validation loss: {self.best_val_loss:.4f}")
        
        pbar.close()
        
        if wandb.run:
            wandb.finish()

    def _training_step(self, batch) -> TrainingMetrics:
        """Step d'entraînement avec toutes les optimisations"""
        # Déplacement sur device
        if isinstance(batch, dict):
            batch = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items()}
        else:
            batch = batch.to(self.device)
        
        # Forward pass avec mixed precision
        with torch.autocast(device_type=self.device, dtype=self.autocast_dtype, enabled=self.autocast_dtype is not None):
            if isinstance(batch, dict):
                outputs = self.model(**batch)
            else:
                outputs = self.model(batch)
            
            # Calcul de la loss
            if isinstance(outputs, dict):
                loss = outputs.get("loss")
                if loss is None:
                    # Calcul manuel de la loss si pas dans outputs
                    logits = outputs.get("logits")
                    labels = batch.get("labels") if isinstance(batch, dict) else batch
                    if logits is not None and labels is not None:
                        loss = nn.functional.cross_entropy(
                            logits.view(-1, logits.size(-1)), 
                            labels.view(-1),
                            ignore_index=-100,
                            label_smoothing=self.label_smoothing
                        )
            else:
                loss = outputs
        
        # Normalisation par accumulation
        loss = loss / self.gradient_accumulation_steps
        
        # Backward pass
        if self.scaler:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()
        
        # Métriques
        metrics = TrainingMetrics()
        metrics.loss = loss.item() * self.gradient_accumulation_steps
        metrics.gradient_norm = self._calculate_gradient_norm()
        metrics.memory_usage = self.memory_profiler.get_stats()
        
        return metrics

    def _optimizer_step(self):
        """Step d'optimisation avec gradient clipping et scheduling"""
        if self.scaler:
            # Mixed precision
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            # Standard
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            self.optimizer.step()
        
        # Scheduler step
        if hasattr(self.scheduler, 'step'):
            if isinstance(self.scheduler, AdaptiveLRScheduler):
                # Scheduler adaptatif nécessite la loss
                avg_loss = getattr(self, '_last_loss', None)
                self.scheduler.step(avg_loss)
            else:
                self.scheduler.step()
        
        # Zero gradients
        self.optimizer.zero_grad()

    def _evaluate(self) -> TrainingMetrics:
        """Évaluation complète avec métriques avancées"""
        logger.info("📊 Début de l'évaluation")
        
        self.model.eval()
        total_loss = 0.0
        total_tokens = 0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_dataloader, desc="Validation", leave=False):
                # Déplacement sur device
                if isinstance(batch, dict):
                    batch = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items()}
                else:
                    batch = batch.to(self.device)
                
                # Forward pass
                with torch.autocast(device_type=self.device, dtype=self.autocast_dtype, enabled=self.autocast_dtype is not None):
                    if isinstance(batch, dict):
                        outputs = self.model(**batch)
                    else:
                        outputs = self.model(batch)
                    
                    loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
                
                total_loss += loss.item()
                
                # Comptage des tokens pour perplexité
                if isinstance(batch, dict) and "labels" in batch:
                    labels = batch["labels"]
                    total_tokens += (labels != -100).sum().item()
                
                num_batches += 1
        
        # Calcul des métriques
        avg_loss = total_loss / num_batches
        perplexity = math.exp(avg_loss) if avg_loss < 10 else float('inf')
        
        metrics = TrainingMetrics()
        metrics.loss = avg_loss
        metrics.perplexity = perplexity
        
        logger.info(f"📈 Validation - Loss: {avg_loss:.4f} | Perplexity: {perplexity:.2f}")
        
        # Log validation metrics
        if wandb.run:
            wandb.log({
                "val/loss": avg_loss,
                "val/perplexity": perplexity,
            }, step=self.global_step)
        
        return metrics

    def _calculate_throughput(self, step_time: float) -> float:
        """Calcul du throughput en tokens/seconde"""
        batch_size = self.train_dataloader.batch_size
        seq_length = getattr(self.config, 'max_position_embeddings', 2048)
        total_tokens = batch_size * seq_length * self.gradient_accumulation_steps
        return total_tokens / step_time if step_time > 0 else 0

    def _calculate_gradient_norm(self) -> float:
        """Calcul de la norme des gradients"""
        total_norm = 0.0
        for p in self.model.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        return total_norm ** (1. / 2)

    def _log_metrics(self, metrics: TrainingMetrics):
        """Logging enrichi des métriques"""
        # Learning rate actuel
        if hasattr(self.scheduler, 'get_last_lr'):
            current_lr = self.scheduler.get_last_lr()[0]
        else:
            current_lr = self.optimizer.param_groups[0]['lr']
        
        metrics.learning_rate = current_lr
        self._last_loss = metrics.loss  # Pour le scheduler adaptatif
        
        # Log local
        logger.info(
            f"Step {self.global_step:>6} | "
            f"Loss: {metrics.loss:.4f} | "
            f"LR: {current_lr:.2e} | "
            f"Grad: {metrics.gradient_norm:.3f} | "
            f"Tok/s: {metrics.tokens_per_second:.0f} | "
            f"Mem: {metrics.memory_usage.get('current_gb', 0):.1f}GB"
        )
        
        # Wandb
        if wandb.run:
            log_dict = {
                "train/loss": metrics.loss,
                "train/learning_rate": current_lr,
                "train/gradient_norm": metrics.gradient_norm,
                "train/tokens_per_second": metrics.tokens_per_second,
                "train/step_time": metrics.step_time,
            }
            
            # Métriques mémoire
            for key, value in metrics.memory_usage.items():
                log_dict[f"memory/{key}"] = value
            
            # Métriques du tokenizer
            if self.tokenizer:
                tokenizer_stats = self.tokenizer.get_stats()
                for key, value in tokenizer_stats.items():
                    log_dict[f"tokenizer/{key}"] = value
            
            wandb.log(log_dict, step=self.global_step)

    def _update_progress_bar(self, pbar, metrics: TrainingMetrics):
        """Mise à jour de la barre de progression"""
        pbar.set_postfix({
            "loss": f"{metrics.loss:.4f}",
            "lr": f"{metrics.learning_rate:.2e}",
            "tok/s": f"{metrics.tokens_per_second:.0f}",
            "mem": f"{metrics.memory_usage.get('current_gb', 0):.1f}GB"
        })

    def _save_checkpoint(self, checkpoint_name: str):
        """Sauvegarde complète d'un checkpoint"""
        checkpoint_path = self.output_dir / checkpoint_name
        checkpoint_path.mkdir(exist_ok=True)
        
        # Sauvegarde du modèle
        model_state = self.model.state_dict()
        torch.save(model_state, checkpoint_path / "model.pt")
        
        # Sauvegarde de la configuration
        with open(checkpoint_path / "config.json", 'w') as f:
            config_dict = self.config.__dict__.copy()
            # Conversion des types non-sérialisables
            for key, value in config_dict.items():
                if not isinstance(value, (int, float, str, bool, list, dict, type(None))):
                    config_dict[key] = str(value)
            json.dump(config_dict, f, indent=2)
        
        # État d'entraînement
        training_state = {
            "global_step": self.global_step,
            "epoch": self.epoch,
            "best_val_loss": self.best_val_loss,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "training_config": self.training_config,
        }
        
        if hasattr(self.scheduler, 'state_dict'):
            training_state["scheduler_state_dict"] = self.scheduler.state_dict()
        
        if self.scaler:
            training_state["scaler_state_dict"] = self.scaler.state_dict()
        
        torch.save(training_state, checkpoint_path / "training_state.pt")
        
        # Sauvegarde du tokenizer
        if self.tokenizer:
            tokenizer_path = checkpoint_path / "tokenizer"
            self.tokenizer.save_pretrained(str(tokenizer_path))
        
        logger.info(f"💾 Checkpoint sauvegardé: {checkpoint_path}")

    def load_checkpoint(self, checkpoint_path: str):
        """Chargement d'un checkpoint pour reprise d'entraînement"""
        checkpoint_path = Path(checkpoint_path)
        
        if not checkpoint_path.exists():
            logger.error(f"Checkpoint non trouvé: {checkpoint_path}")
            return
        
        # Chargement du modèle
        model_path = checkpoint_path / "model.pt"
        if model_path.exists():
            state_dict = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            logger.info(f"✅ Modèle chargé depuis {model_path}")
        
        # Chargement de l'état d'entraînement
        training_state_path = checkpoint_path / "training_state.pt"
        if training_state_path.exists():
            training_state = torch.load(training_state_path, map_location=self.device)
            
            self.global_step = training_state.get("global_step", 0)
            self.epoch = training_state.get("epoch", 0)
            self.best_val_loss = training_state.get("best_val_loss", float('inf'))
            
            if "optimizer_state_dict" in training_state:
                self.optimizer.load_state_dict(training_state["optimizer_state_dict"])
            
            if "scheduler_state_dict" in training_state and hasattr(self.scheduler, 'load_state_dict'):
                self.scheduler.load_state_dict(training_state["scheduler_state_dict"])
            
            if self.scaler and "scaler_state_dict" in training_state:
                self.scaler.load_state_dict(training_state["scaler_state_dict"])
            
            logger.info(f"✅ État d'entraînement chargé - Reprise au step {self.global_step}")

    def generate_sample(self, prompt: str, max_length: int = 100) -> str:
        """Génération d'un échantillon pour validation qualitative"""
        if not self.tokenizer:
            return "Tokenizer non disponible"
        
        self.model.eval()
        with torch.no_grad():
            # Tokenisation
            input_ids = self.tokenizer.encode(prompt)
            input_tensor = torch.tensor([input_ids], device=self.device)
            
            # Génération
            with torch.autocast(device_type=self.device, dtype=self.autocast_dtype, enabled=self.autocast_dtype is not None):
                if hasattr(self.model, 'generate'):
                    generated_ids = self.model.generate(
                        input_tensor,
                        max_length=len(input_ids) + max_length,
                        do_sample=True,
                        temperature=0.8,
                        top_p=0.9,
                        pad_token_id=self.tokenizer.pad_token_id or 0
                    )
                else:
                    # Génération simple si pas de méthode generate
                    generated_ids = input_tensor
                    for _ in range(max_length):
                        outputs = self.model(generated_ids)
                        logits = outputs.logits if hasattr(outputs, 'logits') else outputs
                        next_token = torch.multinomial(torch.softmax(logits[:, -1, :], dim=-1), 1)
                        generated_ids = torch.cat([generated_ids, next_token], dim=1)
            
            # Décodage
            generated_text = self.tokenizer.decode(generated_ids[0].tolist())
            
        self.model.train()
        return generated_text

# Factory function pour créer un trainer
def create_trainer(
    model_config: Union[str, Dict, HIAConfig],
    training_config: Dict,
    train_dataloader: DataLoader,
    val_dataloader: Optional[DataLoader] = None,
    **kwargs
) -> HIATrainer:
    """Factory pour créer un trainer HIA"""
    
    # Création du modèle si nécessaire
    if isinstance(model_config, str):
        # Chemin vers config
        model = create_hia_model(model_config)
        config = model.config
    elif isinstance(model_config, dict):
        # Dict de configuration
        config = HIAConfig(**model_config)
        model = HIAForCausalLM(config)
    elif isinstance(model_config, HIAConfig):
        # Config object
        config = model_config
        model = HIAForCausalLM(config)
    else:
        raise ValueError("model_config doit être str, dict ou HIAConfig")
    
    return HIATrainer(
        model=model,
        config=config,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        training_config=training_config,
        **kwargs
    )