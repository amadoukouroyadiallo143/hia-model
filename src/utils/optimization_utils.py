"""
Utilitaires d'optimisation pour HIA-Model
Optimiseurs, schedulers et techniques d'accélération
"""

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import LambdaLR
import math
from typing import Dict, Any, Iterator, Optional, Callable
import logging

logger = logging.getLogger(__name__)


class OptimizerFactory:
    """Factory pour créer des optimiseurs optimisés"""
    
    @staticmethod
    def create_optimizer(
        parameters: Iterator[torch.nn.Parameter],
        optimizer_name: str = "adamw",
        learning_rate: float = 2e-4,
        weight_decay: float = 0.01,
        **kwargs
    ) -> torch.optim.Optimizer:
        """Crée un optimiseur avec les meilleurs paramètres"""
        # Conversion robuste des hyperparamètres pouvant venir sous forme de chaîne
        try:
            learning_rate = float(learning_rate)
        except Exception:
            logger.warning(f"Learning rate non convertible ({learning_rate}), fallback 2e-4")
            learning_rate = 2e-4
        try:
            weight_decay = float(weight_decay)
        except Exception:
            logger.warning(f"Weight decay non convertible ({weight_decay}), fallback 0.01")
            weight_decay = 0.01

        if optimizer_name.lower() == "adamw":
            return optim.AdamW(
                parameters,
                lr=learning_rate,
                weight_decay=weight_decay,
                betas=(0.9, 0.95),  # Optimisé pour les LLMs
                eps=1e-8,
                **kwargs
            )
        
        elif optimizer_name.lower() == "adam":
            return optim.Adam(
                parameters,
                lr=learning_rate,
                weight_decay=weight_decay,
                betas=(0.9, 0.999),
                eps=1e-8,
                **kwargs
            )
        
        elif optimizer_name.lower() == "sgd":
            return optim.SGD(
                parameters,
                lr=learning_rate,
                weight_decay=weight_decay,
                momentum=0.9,
                **kwargs
            )
        
        elif optimizer_name.lower() == "adafactor":
            return Adafactor(
                parameters,
                lr=learning_rate,
                weight_decay=weight_decay,
                **kwargs
            )
        
        elif optimizer_name.lower() == "lion":
            return Lion(
                parameters,
                lr=learning_rate,
                weight_decay=weight_decay,
                **kwargs
            )
        
        else:
            raise ValueError(f"Optimiseur non supporté: {optimizer_name}")


class Adafactor(torch.optim.Optimizer):
    """
    Adafactor optimizer - Memory efficient pour les gros modèles
    Implémentation basée sur le paper "Adafactor: Adaptive Learning Rates with Sublinear Memory Cost"
    """
    
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        beta1: Optional[float] = None,
        beta2: float = -0.8,
        epsilon: float = 1e-30,
        cliping_threshold: float = 1.0,
        decay_rate: float = -0.8,
        scale_parameter: bool = True,
        relative_step: bool = True,
        warmup_init: bool = False,
    ):
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            beta1=beta1,
            beta2=beta2,
            epsilon=epsilon,
            cliping_threshold=cliping_threshold,
            decay_rate=decay_rate,
            scale_parameter=scale_parameter,
            relative_step=relative_step,
            warmup_init=warmup_init,
        )
        super().__init__(params, defaults)

    def _get_lr(self, param_group, param_state):
        """Calcule le learning rate adaptatif"""
        if param_group["relative_step"]:
            min_step = 1e-6 * param_state["step"] if param_group["warmup_init"] else 1e-2
            rel_step_sz = min(min_step, 1.0 / math.sqrt(param_state["step"]))
            param_scale = 1.0
            if param_group["scale_parameter"]:
                param_scale = max(param_group["epsilon"], param_state["RMS"])
            return param_scale * rel_step_sz
        else:
            return param_group["lr"]

    def _get_options(self, param_group, param_shape):
        """Détermine les options pour la factorisation"""
        factored = len(param_shape) >= 2
        use_first_moment = param_group["beta1"] is not None
        return factored, use_first_moment

    def _rms(self, tensor):
        """Root Mean Square"""
        return tensor.norm(2) / (tensor.numel() ** 0.5)

    def _approx_sq_grad(self, exp_avg_sq_row, exp_avg_sq_col):
        """Approximation du gradient au carré"""
        r_factor = ((exp_avg_sq_row / exp_avg_sq_row.mean(dim=-1, keepdim=True))
                   .rsqrt_().unsqueeze(-1).clamp_(0, math.inf))
        c_factor = (exp_avg_sq_col.rsqrt().unsqueeze(0).clamp_(0, math.inf))
        return torch.mul(r_factor, c_factor)

    def step(self, closure=None):
        """Étape d'optimisation"""
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.data
                if grad.dtype in {torch.float16, torch.bfloat16}:
                    grad = grad.float()

                state = self.state[p]
                grad_shape = grad.shape

                factored, use_first_moment = self._get_options(group, grad_shape)

                # State Initialization
                if len(state) == 0:
                    state["step"] = 0

                    if use_first_moment:
                        # Exponential moving average of gradient values
                        state["exp_avg"] = torch.zeros_like(grad).float()
                    if factored:
                        state["exp_avg_sq_row"] = torch.zeros(grad_shape[:-1]).float()
                        state["exp_avg_sq_col"] = torch.zeros(
                            grad_shape[:-2] + grad_shape[-1:]
                        ).float()
                    else:
                        state["exp_avg_sq"] = torch.zeros_like(grad).float()

                    state["RMS"] = 0
                
                p_data_fp32 = p.data.float() if p.data.dtype in {torch.float16, torch.bfloat16} else p.data

                state["step"] += 1
                state["RMS"] = self._rms(p_data_fp32)

                lr = self._get_lr(group, state)

                beta2t = 1.0 - math.pow(state["step"], group["decay_rate"])
                update = grad**2 + group["epsilon"]

                if factored:
                    exp_avg_sq_row = state["exp_avg_sq_row"]
                    exp_avg_sq_col = state["exp_avg_sq_col"]

                    exp_avg_sq_row.mul_(beta2t).add_(
                        update.mean(dim=-1), alpha=1.0 - beta2t
                    )
                    exp_avg_sq_col.mul_(beta2t).add_(
                        update.mean(dim=-2), alpha=1.0 - beta2t
                    )
                    update = self._approx_sq_grad(exp_avg_sq_row, exp_avg_sq_col)
                    update.mul_(grad)
                else:
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg_sq.mul_(beta2t).add_(update, alpha=1.0 - beta2t)
                    update = exp_avg_sq.rsqrt().mul_(grad)

                update.div_(
                    max(1.0, self._rms(update) / group["cliping_threshold"])
                )

                if use_first_moment:
                    exp_avg = state["exp_avg"]
                    exp_avg.mul_(group["beta1"]).add_(update, alpha=1 - group["beta1"])
                    update = exp_avg

                if group["weight_decay"] != 0:
                    p_data_fp32.mul_(
                        1 - group["weight_decay"] * lr
                    )

                p_data_fp32.add_(update, alpha=-lr)

                if p.data.dtype in {torch.float16, torch.bfloat16}:
                    p.data.copy_(p_data_fp32)

        return loss


class Lion(torch.optim.Optimizer):
    """
    Lion optimizer - Plus efficace que Adam avec moins de mémoire
    Basé sur "Symbolic Discovery of Optimization Algorithms"
    """
    
    def __init__(
        self,
        params,
        lr: float = 1e-4,
        betas: tuple = (0.9, 0.99),
        weight_decay: float = 0.0,
    ):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        """Étape d'optimisation Lion"""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue

                # Perform stepweight decay
                p.data.mul_(1 - group["lr"] * group["weight_decay"])

                grad = p.grad
                state = self.state[p]

                # State initialization
                if len(state) == 0:
                    state["exp_avg"] = torch.zeros_like(p)

                exp_avg = state["exp_avg"]
                beta1, beta2 = group["betas"]

                # Weight update
                update = exp_avg * beta1 + grad * (1 - beta1)
                p.add_(torch.sign(update), alpha=-group["lr"])

                # Decay the momentum running average coefficient
                exp_avg.mul_(beta2).add_(grad, alpha=1 - beta2)

        return loss


class SchedulerFactory:
    """Factory pour créer des schedulers de learning rate"""
    
    @staticmethod
    def create_cosine_with_warmup(
        optimizer: torch.optim.Optimizer,
        num_warmup_steps: int,
        num_training_steps: int,
        min_lr_ratio: float = 0.1,
    ):
        """Crée un scheduler cosine avec warmup"""
        
        def lr_lambda(current_step: int):
            if current_step < num_warmup_steps:
                return float(current_step) / float(max(1, num_warmup_steps))
            
            progress = float(current_step - num_warmup_steps) / float(
                max(1, num_training_steps - num_warmup_steps)
            )
            return max(
                min_lr_ratio,
                0.5 * (1.0 + math.cos(math.pi * progress))
            )
        
        return LambdaLR(optimizer, lr_lambda)

    @staticmethod
    def create_polynomial_decay(
        optimizer: torch.optim.Optimizer,
        num_warmup_steps: int,
        num_training_steps: int,
        power: float = 1.0,
        min_lr_ratio: float = 0.0,
    ):
        """Crée un scheduler polynomial decay avec warmup"""
        
        def lr_lambda(current_step: int):
            if current_step < num_warmup_steps:
                return float(current_step) / float(max(1, num_warmup_steps))
            
            progress = float(current_step - num_warmup_steps) / float(
                max(1, num_training_steps - num_warmup_steps)
            )
            return max(
                min_lr_ratio,
                (1.0 - progress) ** power
            )
        
        return LambdaLR(optimizer, lr_lambda)


class GradientClipper:
    """Gradient clipping avancé avec statistiques adaptatives"""
    
    def __init__(self, max_norm: float = 1.0, adaptive: bool = True):
        self.max_norm = max_norm
        self.adaptive = adaptive
        self.gradient_norms = []
        self.clip_history = []

    def clip_gradients(self, parameters) -> float:
        """Clip les gradients avec adaptation automatique"""
        
        # Calcul de la norme totale
        total_norm = torch.nn.utils.clip_grad_norm_(
            parameters, 
            max_norm=float('inf'), 
            norm_type=2.0
        )
        
        # Adaptation du clipping threshold
        if self.adaptive and len(self.gradient_norms) > 100:
            # Utilise le 95e percentile des normes récentes
            recent_norms = self.gradient_norms[-100:]
            adaptive_norm = torch.quantile(torch.tensor(recent_norms), 0.95)
            clip_norm = min(self.max_norm, adaptive_norm.item() * 1.2)
        else:
            clip_norm = self.max_norm
        
        # Clipping effectif
        if total_norm > clip_norm:
            clip_coef = clip_norm / total_norm
            for param in parameters:
                if param.grad is not None:
                    param.grad.data.mul_(clip_coef)
            self.clip_history.append(total_norm)
        
        # Mise à jour des statistiques
        self.gradient_norms.append(total_norm)
        if len(self.gradient_norms) > 1000:  # Garde seulement les 1000 derniers
            self.gradient_norms = self.gradient_norms[-1000:]
        
        return total_norm

    def get_stats(self) -> Dict[str, float]:
        """Retourne les statistiques de clipping"""
        if not self.gradient_norms:
            return {}
        
        norms_tensor = torch.tensor(self.gradient_norms)
        return {
            "mean_grad_norm": norms_tensor.mean().item(),
            "std_grad_norm": norms_tensor.std().item(),
            "max_grad_norm": norms_tensor.max().item(),
            "clip_frequency": len(self.clip_history) / len(self.gradient_norms),
        }


class WeightInitializer:
    """Initialisation avancée des poids pour HIA-Model"""
    
    @staticmethod
    def xavier_uniform_scaled(tensor: torch.Tensor, gain: float = 1.0):
        """Xavier uniform avec scaling pour les gros modèles"""
        fan_in = tensor.size(-1)
        fan_out = tensor.size(-2) if tensor.dim() > 1 else tensor.size(0)
        std = gain * math.sqrt(2.0 / (fan_in + fan_out))
        bound = math.sqrt(3.0) * std
        with torch.no_grad():
            tensor.uniform_(-bound, bound)

    @staticmethod
    def gpt_style_init(module: torch.nn.Module, n_layers: int):
        """Initialisation style GPT avec scaling par profondeur"""
        for name, param in module.named_parameters():
            if 'weight' in name:
                if 'embed' in name or 'wte' in name:
                    # Embeddings
                    torch.nn.init.normal_(param, mean=0.0, std=0.02)
                elif 'proj' in name or 'fc' in name:
                    # Projections linéaires
                    std = 0.02 / math.sqrt(2 * n_layers)
                    torch.nn.init.normal_(param, mean=0.0, std=std)
                else:
                    # Autres poids
                    torch.nn.init.normal_(param, mean=0.0, std=0.02)
            elif 'bias' in name:
                torch.nn.init.zeros_(param)

    @staticmethod
    def mamba_style_init(module: torch.nn.Module):
        """Initialisation spécifique pour les couches Mamba"""
        for name, param in module.named_parameters():
            if 'A_log' in name:
                # Initialisation spéciale pour la matrice A
                with torch.no_grad():
                    param.data = torch.log(torch.arange(1, param.size(-1) + 1, dtype=param.dtype))
            elif 'D' in name:
                # Initialisation de D
                torch.nn.init.ones_(param)
            elif 'dt_proj' in name and 'bias' in name:
                # Biais dt_proj
                torch.nn.init.uniform_(param, -0.1, 0.1)
            elif 'weight' in name:
                # Poids standards
                torch.nn.init.kaiming_uniform_(param, a=math.sqrt(5))


def fused_optimizer_step(
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    clip_grad_norm: Optional[float] = None,
    parameters=None
):
    """Step d'optimisation fusionné pour performance maximale"""
    
    if scaler is not None:
        # Mixed precision training
        if clip_grad_norm is not None and parameters is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, clip_grad_norm)
        
        scaler.step(optimizer)
        scaler.update()
    else:
        # Precision normale
        if clip_grad_norm is not None and parameters is not None:
            torch.nn.utils.clip_grad_norm_(parameters, clip_grad_norm)
        
        optimizer.step()


def get_parameter_groups(
    model: torch.nn.Module,
    weight_decay: float = 0.01,
    no_decay_names: list = None
) -> list:
    """Crée des groupes de paramètres avec weight decay différentiel"""
    
    if no_decay_names is None:
        no_decay_names = ["bias", "LayerNorm", "RMSNorm", "embed"]
    
    decay_params = []
    no_decay_params = []
    
    for name, param in model.named_parameters():
        if any(nd_name in name for nd_name in no_decay_names):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    
    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    
    logger.info(f"Paramètres avec decay: {len(decay_params)}")
    logger.info(f"Paramètres sans decay: {len(no_decay_params)}")
    
    return param_groups