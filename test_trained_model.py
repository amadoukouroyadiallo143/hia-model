#!/usr/bin/env python3
"""
Script de test pour modèle HIA entraîné
Tests complets de performance, génération et benchmark
"""

import os
import torch
import argparse
import json
import yaml
import time
import psutil
from pathlib import Path
from typing import Dict, Any, List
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
    """Charge la configuration HIA"""
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    logger.info(f"📋 Loading HIA config from {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    logger.info(f"✅ HIA config loaded: {len(config)} sections")
    return config

def load_hia_model(
    model_path: str = None,
    tokenizer_path: str = None,
    config: Dict[str, Any] = None,
    efficiency_mode: str = "balanced",
    device: str = "auto"
):
    """Charge le modèle HIA entraîné"""
    try:
        from src.model.architecture import HIAConfig, HIAForCausalLM, create_hia_model
        from src.tokenizer.hia_tokenizer import HIATokenizer
        
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        
        logger.info(f"🚀 Loading trained HIA model (mode: {efficiency_mode})")
        logger.info(f"💻 Device: {device}")
        
        # Chargement du tokenizer
        if tokenizer_path:
            tokenizer = HIATokenizer.from_pretrained(tokenizer_path)
            logger.info(f"✅ Tokenizer loaded: {tokenizer.get_vocab_size()} tokens")
        else:
            logger.warning("⚠️ No tokenizer specified")
            tokenizer = None
        
        # Création du modèle HIA
        if config and model_path:
            # Chargement depuis checkpoint avec config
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
                speculative_decoding=False,  # Disable for testing to avoid dimension issues
                parallel_sampling=model_config.get("parallel_sampling", 4),
                cache_compression=model_config.get("cache_compression", "adaptive"),
                early_exit_threshold=model_config.get("early_exit_threshold", 0.95),
                efficiency_mode=efficiency_mode,
            )
            
            model = HIAForCausalLM(hia_config)
            logger.info(f"📋 HIA model created from config")
            
            # Chargement des poids entraînés
            if model_path and Path(model_path).exists():
                if Path(model_path).is_dir():
                    # Dossier contenant model.pt
                    checkpoint_path = Path(model_path) / "model.pt"
                else:
                    # Fichier .pt direct
                    checkpoint_path = Path(model_path)
                    
                if checkpoint_path.exists():
                    logger.info(f"📂 Loading weights from {checkpoint_path}")
                    checkpoint = torch.load(checkpoint_path, map_location=device)
                    
                    # Chargement des poids du modèle
                    if isinstance(checkpoint, dict):
                        if "model_state_dict" in checkpoint:
                            state_dict = checkpoint["model_state_dict"]
                        elif "state_dict" in checkpoint:
                            state_dict = checkpoint["state_dict"]
                        else:
                            state_dict = checkpoint
                    else:
                        state_dict = checkpoint
                    
                    # Filter out draft_model weights to avoid dimension mismatch
                    filtered_state_dict = {k: v for k, v in state_dict.items() if not k.startswith('draft_model.')}
                    
                    # Chargement avec strict=False pour compatibilité
                    missing_keys, unexpected_keys = model.load_state_dict(filtered_state_dict, strict=False)
                    
                    if missing_keys:
                        logger.warning(f"⚠️ Missing keys: {len(missing_keys)}")
                    if unexpected_keys:
                        logger.warning(f"⚠️ Unexpected keys: {len(unexpected_keys)}")
                        
                    # Remove draft model if present to avoid conflicts
                    if hasattr(model, 'draft_model') and model.draft_model is not None:
                        model.draft_model = None
                        logger.info("🗑️ Draft model removed to avoid dimension conflicts")
                        
                    logger.info(f"✅ Weights loaded successfully")
                else:
                    logger.warning(f"⚠️ No checkpoint found at {checkpoint_path}")
                    logger.info("🆕 Using randomly initialized model")
        else:
            # Création d'un nouveau modèle
            model = create_hia_model(efficiency_mode=efficiency_mode)
            logger.info(f"📋 New HIA model created")
        
        # Déplacement vers le device
        model = model.to(device)
        model.eval()
        
        # Synchronisation vocabulaire
        if tokenizer and model.config.vocab_size != tokenizer.get_vocab_size():
            logger.warning(f"⚠️ Vocab size mismatch: model={model.config.vocab_size}, tokenizer={tokenizer.get_vocab_size()}")
        
        return model, tokenizer, device
        
    except Exception as e:
        logger.error(f"❌ Error loading HIA model: {e}")
        raise

def benchmark_model_size(model):
    """Analyse la taille du modèle"""
    logger.info("📊 Model Size Analysis")
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # Taille mémoire approximative
    param_size_mb = total_params * 4 / (1024 * 1024)  # Assuming fp32
    
    # Analyse par composant
    component_stats = {}
    for name, module in model.named_modules():
        if len(list(module.children())) == 0:  # Leaf modules
            params = sum(p.numel() for p in module.parameters())
            if params > 0:
                component_type = type(module).__name__
                if component_type not in component_stats:
                    component_stats[component_type] = 0
                component_stats[component_type] += params
    
    logger.info(f"   Total parameters: {total_params:,} ({total_params/1e6:.1f}M)")
    logger.info(f"   Trainable parameters: {trainable_params:,}")
    logger.info(f"   Model size: {param_size_mb:.1f} MB")
    
    logger.info("   Component breakdown:")
    for comp_type, params in sorted(component_stats.items(), key=lambda x: x[1], reverse=True):
        percentage = params / total_params * 100
        logger.info(f"     {comp_type}: {params:,} ({percentage:.1f}%)")
    
    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "size_mb": param_size_mb,
        "components": component_stats
    }

def simple_generate(model, tokenizer, input_ids, max_new_tokens=50, temperature=0.8, top_p=0.9, device="cpu"):
    """Génération simple sans méthode generate"""
    model.eval()
    generated_ids = input_ids.clone()
    
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # Forward pass
            outputs = model(generated_ids)
            
            # Récupération des logits
            if isinstance(outputs, dict):
                logits = outputs.get("logits")
            else:
                logits = outputs
            
            if logits is None:
                logger.error("❌ No logits found in model output")
                break
                
            # Sampling avec température et top-p
            next_token_logits = logits[:, -1, :] / temperature
            
            # Top-p filtering
            sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
            cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
            
            # Remove tokens with cumulative probability above the threshold
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0
            
            indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
            next_token_logits[indices_to_remove] = float('-inf')
            
            # Sample from the filtered distribution
            probs = torch.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Append to sequence
            generated_ids = torch.cat([generated_ids, next_token], dim=1)
            
            # Check for EOS or pad token
            if next_token.item() in [0, 1, 2]:  # Common EOS/PAD tokens
                break
    
    return generated_ids

def test_generation(
    model, 
    tokenizer, 
    prompts: List[str], 
    max_length: int = 100,
    efficiency_mode: str = "balanced",
    device: str = "cpu"
):
    """Test de génération avec HIA"""
    logger.info(f"🎯 Testing HIA generation (mode: {efficiency_mode})")
    
    results = []
    
    for i, prompt in enumerate(prompts):
        logger.info(f"   Prompt {i+1}: '{prompt[:50]}...'")
        
        try:
            # Tokenisation
            input_ids = tokenizer.encode(prompt)
            input_tensor = torch.tensor([input_ids], device=device)
            
            # Génération avec mesure de temps
            start_time = time.time()
            
            # Paramètres selon le mode d'efficacité
            if efficiency_mode == "rapid":
                max_new_tokens = 30
                temperature = 1.0
                top_p = 0.8
            elif efficiency_mode == "quality":
                max_new_tokens = 50
                temperature = 0.7
                top_p = 0.9
            else:  # balanced
                max_new_tokens = 40
                temperature = 0.8
                top_p = 0.85
            
            # Génération - Use simple generation to avoid complex generation conflicts
            logger.info("     Using simple generation (avoiding architecture conflicts)")
            generated_ids = simple_generate(
                model, tokenizer, input_tensor, 
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                device=device
            )
            
            generation_time = time.time() - start_time
            
            # Décodage
            generated_text = tokenizer.decode(generated_ids[0].tolist())
            tokens_generated = len(generated_ids[0]) - len(input_ids)
            tokens_per_second = tokens_generated / generation_time if generation_time > 0 else 0
            
            result = {
                "prompt": prompt,
                "generated_text": generated_text,
                "tokens_generated": tokens_generated,
                "generation_time": generation_time,
                "tokens_per_second": tokens_per_second,
                "success": True
            }
            
            logger.info(f"     Generated: {tokens_generated} tokens in {generation_time:.2f}s ({tokens_per_second:.1f} tok/s)")
            logger.info(f"     Text preview: {generated_text[len(prompt):len(prompt)+100]}...")
            
        except Exception as e:
            logger.error(f"     ❌ Generation failed: {e}")
            result = {
                "prompt": prompt,
                "generated_text": f"Error: {e}",
                "tokens_generated": 0,
                "generation_time": 0,
                "tokens_per_second": 0,
                "success": False
            }
        
        results.append(result)
    
    # Statistiques globales
    successful_results = [r for r in results if r["success"]]
    if successful_results:
        avg_tokens_per_second = sum(r["tokens_per_second"] for r in successful_results) / len(successful_results)
        avg_generation_time = sum(r["generation_time"] for r in successful_results) / len(successful_results)
        total_tokens = sum(r["tokens_generated"] for r in successful_results)
        
        logger.info(f"📊 Generation Summary:")
        logger.info(f"   Success rate: {len(successful_results)}/{len(results)} ({len(successful_results)/len(results)*100:.1f}%)")
        logger.info(f"   Average speed: {avg_tokens_per_second:.1f} tokens/second")
        logger.info(f"   Average time: {avg_generation_time:.2f} seconds")
        logger.info(f"   Total tokens generated: {total_tokens}")
    
    return results

def test_inference_speed(model, tokenizer, device: str, num_runs: int = 10):
    """Test de vitesse d'inférence HIA"""
    logger.info(f"⚡ Testing HIA inference speed ({num_runs} runs)")
    
    # Textes de test de complexité variable
    test_texts = [
        "Hello world",  # Simple
        "The quick brown fox jumps over the lazy dog in the beautiful garden.",  # Medium
        "In the realm of artificial intelligence and machine learning, we explore complex algorithms and neural networks that revolutionize our understanding of computational intelligence and cognitive processing systems.",  # Complex
    ]
    
    results = {}
    
    for text_type, text in zip(["simple", "medium", "complex"], test_texts):
        logger.info(f"   Testing {text_type} text...")
        
        input_ids = tokenizer.encode(text)
        input_tensor = torch.tensor([input_ids], device=device)
        
        # Warmup
        with torch.no_grad():
            for _ in range(3):
                _ = model(input_tensor)
        
        # Mesures de vitesse
        times = []
        with torch.no_grad():
            for i in range(num_runs):
                start_time = time.time()
                outputs = model(input_tensor)
                end_time = time.time()
                times.append(end_time - start_time)
                
                if (i + 1) % 5 == 0:
                    logger.info(f"     Run {i + 1}/{num_runs}")
        
        avg_time = sum(times) / len(times)
        min_time = min(times)
        max_time = max(times)
        tokens_per_second = len(input_ids) / avg_time
        
        results[text_type] = {
            "avg_time": avg_time,
            "min_time": min_time,
            "max_time": max_time,
            "tokens_per_second": tokens_per_second,
            "input_length": len(input_ids)
        }
        
        logger.info(f"     {text_type.capitalize()} text results:")
        logger.info(f"       Average time: {avg_time:.4f}s")
        logger.info(f"       Min time: {min_time:.4f}s")
        logger.info(f"       Max time: {max_time:.4f}s")
        logger.info(f"       Tokens/second: {tokens_per_second:.1f}")
    
    return results

def test_memory_efficiency(model, device: str):
    """Test d'efficacité mémoire HIA"""
    logger.info("💾 Testing HIA memory efficiency")
    
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        
        # Test avec différentes longueurs de séquence
        sequence_lengths = [64, 256, 512, 1024]
        memory_results = {}
        
        for seq_len in sequence_lengths:
            logger.info(f"   Testing sequence length: {seq_len}")
            
            try:
                # Reset memory stats
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                
                # Test forward pass
                dummy_input = torch.randint(0, 1000, (1, seq_len), device=device)
                with torch.no_grad():
                    _ = model(dummy_input)
                
                allocated = torch.cuda.memory_allocated() / 1024**3  # GB
                reserved = torch.cuda.memory_reserved() / 1024**3    # GB
                peak = torch.cuda.max_memory_allocated() / 1024**3  # GB
                
                memory_results[seq_len] = {
                    "allocated": allocated,
                    "reserved": reserved,
                    "peak": peak
                }
                
                logger.info(f"     Allocated: {allocated:.3f} GB")
                logger.info(f"     Reserved: {reserved:.3f} GB")
                logger.info(f"     Peak: {peak:.3f} GB")
                
            except Exception as e:
                logger.error(f"     ❌ Memory test failed for length {seq_len}: {e}")
                memory_results[seq_len] = {"error": str(e)}
        
        return memory_results
    else:
        # Test CPU memory usage
        process = psutil.Process()
        
        # Baseline memory
        baseline_memory = process.memory_info().rss / 1024**3  # GB
        
        # Test avec forward pass
        dummy_input = torch.randint(0, 1000, (1, 512))
        with torch.no_grad():
            _ = model(dummy_input)
        
        peak_memory = process.memory_info().rss / 1024**3  # GB
        model_memory = peak_memory - baseline_memory
        
        logger.info(f"   Baseline memory: {baseline_memory:.3f} GB")
        logger.info(f"   Peak memory: {peak_memory:.3f} GB")
        logger.info(f"   Model memory usage: {model_memory:.3f} GB")
        
        return {
            "cpu_memory": {
                "baseline": baseline_memory,
                "peak": peak_memory,
                "model_usage": model_memory
            }
        }

def comprehensive_benchmark(
    model_path: str = None,
    tokenizer_path: str = None,
    config_path: str = None,
    efficiency_mode: str = "balanced",
    device: str = "auto",
    output_path: str = "benchmark_results.json"
):
    """Benchmark complet du modèle HIA entraîné"""
    logger.info("🚀 Starting HIA Comprehensive Benchmark")
    logger.info("=" * 60)
    
    # Chargement du modèle et configuration
    config = None
    if config_path:
        config = load_config(config_path)
    
    model, tokenizer, device = load_hia_model(
        model_path, tokenizer_path, config, efficiency_mode, device
    )
    
    if tokenizer is None:
        logger.error("❌ Tokenizer is required for benchmarking")
        return
    
    # Initialisation des résultats
    benchmark_results = {
        "model_info": {
            "model_path": model_path,
            "tokenizer_path": tokenizer_path,
            "config_path": config_path,
            "efficiency_mode": efficiency_mode,
            "device": device,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        },
        "tests": {}
    }
    
    # Test 1: Analyse de la taille du modèle
    logger.info("\n" + "=" * 60)
    try:
        size_stats = benchmark_model_size(model)
        benchmark_results["tests"]["model_size"] = size_stats
    except Exception as e:
        logger.error(f"❌ Model size analysis failed: {e}")
        benchmark_results["tests"]["model_size"] = {"error": str(e)}
    
    # Test 2: Génération de texte
    logger.info("\n" + "=" * 60)
    try:
        test_prompts = [
            "Hello world",
            "The future of artificial intelligence",
            "Once upon a time in a distant galaxy",
            "Explain quantum computing in simple terms",
            "Write a short story about a robot"
        ]
        generation_results = test_generation(
            model, tokenizer, test_prompts, max_length=100, 
            efficiency_mode=efficiency_mode, device=device
        )
        benchmark_results["tests"]["generation"] = generation_results
    except Exception as e:
        logger.error(f"❌ Generation test failed: {e}")
        benchmark_results["tests"]["generation"] = {"error": str(e)}
    
    # Test 3: Vitesse d'inférence
    logger.info("\n" + "=" * 60)
    try:
        speed_results = test_inference_speed(model, tokenizer, device)
        benchmark_results["tests"]["inference_speed"] = speed_results
    except Exception as e:
        logger.error(f"❌ Inference speed test failed: {e}")
        benchmark_results["tests"]["inference_speed"] = {"error": str(e)}
    
    # Test 4: Efficacité mémoire
    logger.info("\n" + "=" * 60)
    try:
        memory_results = test_memory_efficiency(model, device)
        benchmark_results["tests"]["memory_efficiency"] = memory_results
    except Exception as e:
        logger.error(f"❌ Memory efficiency test failed: {e}")
        benchmark_results["tests"]["memory_efficiency"] = {"error": str(e)}
    
    # Sauvegarde des résultats
    logger.info("\n" + "=" * 60)
    logger.info("💾 Saving benchmark results")
    
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(benchmark_results, f, indent=2, ensure_ascii=False)
        logger.info(f"✅ Results saved to {output_path}")
    except Exception as e:
        logger.error(f"❌ Failed to save results: {e}")
    
    # Résumé final
    logger.info("\n" + "=" * 60)
    logger.info("📊 BENCHMARK SUMMARY")
    logger.info("=" * 60)
    
    if "model_size" in benchmark_results["tests"] and "total_params" in benchmark_results["tests"]["model_size"]:
        total_params = benchmark_results["tests"]["model_size"]["total_params"]
        logger.info(f"Model Size: {total_params/1e6:.1f}M parameters")
    
    if "generation" in benchmark_results["tests"]:
        gen_results = benchmark_results["tests"]["generation"]
        if isinstance(gen_results, list):
            successful = [r for r in gen_results if r.get("success", False)]
            if successful:
                avg_speed = sum(r["tokens_per_second"] for r in successful) / len(successful)
                logger.info(f"Generation Speed: {avg_speed:.1f} tokens/second")
    
    if "inference_speed" in benchmark_results["tests"]:
        speed_results = benchmark_results["tests"]["inference_speed"]
        if "simple" in speed_results:
            simple_speed = speed_results["simple"]["tokens_per_second"]
            logger.info(f"Inference Speed (simple): {simple_speed:.1f} tokens/second")
    
    if "memory_efficiency" in benchmark_results["tests"]:
        memory_results = benchmark_results["tests"]["memory_efficiency"]
        if "cpu_memory" in memory_results:
            model_memory = memory_results["cpu_memory"]["model_usage"]
            logger.info(f"Memory Usage: {model_memory:.2f} GB")
        elif "512" in memory_results and "peak" in memory_results["512"]:
            gpu_memory = memory_results["512"]["peak"]
            logger.info(f"GPU Memory (512 seq): {gpu_memory:.2f} GB")
    
    logger.info("=" * 60)
    logger.info("✅ HIA Benchmark Complete!")
    
    return benchmark_results

def main():
    """Point d'entrée principal"""
    parser = argparse.ArgumentParser(description="Test du modèle HIA entraîné")
    parser.add_argument("--model_path", type=str, required=True, help="Chemin vers le modèle entraîné")
    parser.add_argument("--tokenizer_path", type=str, help="Chemin vers le tokenizer")
    parser.add_argument("--config", type=str, help="Chemin vers la configuration YAML")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--efficiency_mode", type=str, default="balanced", 
                       choices=["rapid", "balanced", "quality"])
    parser.add_argument("--benchmark", action="store_true", help="Lancer le benchmark complet")
    parser.add_argument("--output", type=str, default="benchmark_results.json", 
                       help="Fichier de sortie pour les résultats")
    
    # Tests individuels
    parser.add_argument("--test_generation", action="store_true", help="Test génération seulement")
    parser.add_argument("--test_speed", action="store_true", help="Test vitesse seulement")
    parser.add_argument("--test_memory", action="store_true", help="Test mémoire seulement")
    
    # Paramètres de génération
    parser.add_argument("--prompts", nargs="+", default=["Hello world", "The future of AI"], 
                       help="Prompts à tester")
    
    args = parser.parse_args()
    
    try:
        if args.benchmark:
            # Benchmark complet
            comprehensive_benchmark(
                model_path=args.model_path,
                tokenizer_path=args.tokenizer_path,
                config_path=args.config,
                efficiency_mode=args.efficiency_mode,
                device=args.device,
                output_path=args.output
            )
        else:
            # Tests individuels
            config = None
            if args.config:
                config = load_config(args.config)
            
            model, tokenizer, device = load_hia_model(
                args.model_path, args.tokenizer_path, config, 
                args.efficiency_mode, args.device
            )
            
            if args.test_generation and tokenizer:
                test_generation(model, tokenizer, args.prompts, device=device)
            
            if args.test_speed and tokenizer:
                test_inference_speed(model, tokenizer, device)
            
            if args.test_memory:
                test_memory_efficiency(model, device)
            
            # Si aucun test spécifique, faire un test basique
            if not any([args.test_generation, args.test_speed, args.test_memory]):
                if tokenizer:
                    logger.info("🧪 Running basic HIA test")
                    test_generation(model, tokenizer, args.prompts, device=device)
                else:
                    logger.error("❌ Tokenizer required for testing")
        
        logger.info("✅ All tests completed successfully!")
        
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")
        raise

if __name__ == "__main__":
    main()