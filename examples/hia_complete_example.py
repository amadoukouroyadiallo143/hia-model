"""
Exemple complet HIA-Model + HIA-Tokenizer
========================================

Démonstration de l'utilisation conjointe du modèle et du tokenizer révolutionnaire
"""

import torch
import logging
from src.model import HIAForCausalLM, HIAConfig
from src.tokenizer import HIATokenizer, TokenizerConfig

# Configuration du logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_hia_system(model_size: str = "125m"):
    """
    Crée un système HIA complet (Model + Tokenizer)
    
    Args:
        model_size: Taille du modèle ("125m", "250m", "500m")
        
    Returns:
        Tuple (model, tokenizer)
    """
    logger.info(f"🚀 Création du système HIA complet ({model_size})...")
    
    # Configuration du modèle selon la taille
    if model_size == "125m":
        model_config = HIAConfig(
            hidden_size=768,
            num_layers=32,
            num_attention_heads=12,
            vocab_size=50000,  # Utilise le vocabulaire du tokenizer
            max_position_embeddings=8192
        )
        tokenizer_vocab_size = 50000
    elif model_size == "250m":
        model_config = HIAConfig(
            hidden_size=1024,
            num_layers=40,
            num_attention_heads=16,
            vocab_size=75000,
            max_position_embeddings=8192
        )
        tokenizer_vocab_size = 75000
    elif model_size == "500m":
        model_config = HIAConfig(
            hidden_size=1280,
            num_layers=48,
            num_attention_heads=20,
            vocab_size=100000,
            max_position_embeddings=8192
        )
        tokenizer_vocab_size = 100000
    else:
        raise ValueError(f"Taille de modèle non supportée: {model_size}")
    
    # Configuration du tokenizer révolutionnaire
    tokenizer_config = TokenizerConfig(
        vocab_size=tokenizer_vocab_size,
        adaptive_compression=True,
        use_bit_level=True,
        use_byte_level=True,
        use_gpu=torch.cuda.is_available(),
        cache_size=10000
    )
    
    # Création du modèle
    logger.info("🧠 Initialisation du modèle HIA...")
    model = HIAForCausalLM(model_config)
    
    # Création du tokenizer
    logger.info("🔤 Initialisation du tokenizer HIA...")
    tokenizer = HIATokenizer(tokenizer_config)
    
    # Synchronisation des vocabulaires
    model.config.vocab_size = tokenizer.get_vocab_size()
    
    logger.info(f"✅ Système HIA créé!")
    logger.info(f"   Modèle: {model.config.get_model_size():,} paramètres")
    logger.info(f"   Tokenizer: {tokenizer.get_vocab_size():,} tokens")
    
    return model, tokenizer


def demo_text_generation():
    """Démonstration de génération de texte"""
    logger.info("🎯 === DÉMONSTRATION GÉNÉRATION DE TEXTE ===")
    
    # Création du système
    model, tokenizer = create_hia_system("125m")
    model.eval()
    
    # Textes de démonstration
    demo_prompts = [
        "L'intelligence artificielle va révolutionner",
        "En programmation Python, il est important de",
        "Les modèles de langage du futur seront",
        "print('Hello world')",
        "Dans un monde où la technologie"
    ]
    
    logger.info("🎨 Génération de texte avec HIA-System:")
    
    for i, prompt in enumerate(demo_prompts, 1):
        logger.info(f"\n--- Exemple {i} ---")
        logger.info(f"Prompt: '{prompt}'")
        
        # Encodage avec le tokenizer révolutionnaire
        input_tokens = tokenizer.encode(prompt, adaptive=True)
        input_ids = torch.tensor([input_tokens])
        
        # Génération avec le modèle
        with torch.no_grad():
            outputs = model.generate(
                input_ids,
                max_new_tokens=50,
                temperature=0.8,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.get_pad_token_id()
            )
        
        # Décodage
        generated_tokens = outputs[0, len(input_tokens):].tolist()
        generated_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        
        # Métriques
        compression_ratio = len(prompt.encode('utf-8')) / len(input_tokens)
        
        logger.info(f"Tokens d'entrée: {len(input_tokens)} (compression: {compression_ratio:.2f}x)")
        logger.info(f"Généré: '{generated_text}'")


def demo_multilingual_support():
    """Démonstration du support multilingue"""
    logger.info("🌍 === DÉMONSTRATION SUPPORT MULTILINGUE ===")
    
    model, tokenizer = create_hia_system("125m")
    
    # Textes multilingues
    multilingual_texts = [
        ("Français", "Bonjour le monde, comment allez-vous aujourd'hui ?"),
        ("English", "Hello world, how are you doing today?"),
        ("Español", "Hola mundo, ¿cómo estás hoy?"),
        ("中文", "你好世界，你今天好吗？"),
        ("العربية", "مرحبا بالعالم، كيف حالك اليوم؟"),
        ("Code", "def hello_world(): print('Hello, world!')"),
        ("Emoji", "🌍 Hello 🌟 World 🚀 with émojis! 😊"),
    ]
    
    logger.info("🔤 Test de tokenisation multilingue:")
    
    total_original_bytes = 0
    total_compressed_tokens = 0
    
    for lang, text in multilingual_texts:
        # Prédiction de granularité
        predicted_granularity = tokenizer.granularity_predictor.predict(text)
        
        # Encodage adaptatif
        tokens = tokenizer.encode(text, adaptive=True)
        decoded = tokenizer.decode(tokens)
        
        # Métriques
        original_bytes = len(text.encode('utf-8'))
        compressed_tokens = len(tokens)
        compression_ratio = original_bytes / max(compressed_tokens, 1)
        
        total_original_bytes += original_bytes
        total_compressed_tokens += compressed_tokens
        
        # Vérification de l'intégrité
        integrity_check = "✅" if decoded.strip() == text.strip() else "❌"
        
        logger.info(f"{lang:8} | {text[:30]:30}... | {compressed_tokens:3d} tokens | {compression_ratio:.2f}x | {predicted_granularity:8} | {integrity_check}")
    
    # Statistiques globales
    overall_compression = total_original_bytes / max(total_compressed_tokens, 1)
    logger.info(f"\n📊 Statistiques globales:")
    logger.info(f"   Compression moyenne: {overall_compression:.2f}x")
    logger.info(f"   Bytes originaux: {total_original_bytes:,}")
    logger.info(f"   Tokens compressés: {total_compressed_tokens:,}")


def benchmark_performance():
    """Benchmark de performance du système complet"""
    logger.info("🏁 === BENCHMARK PERFORMANCE ===")
    
    import time
    import numpy as np
    
    model, tokenizer = create_hia_system("125m")
    model.eval()
    
    # Texte de test
    test_text = """
    L'intelligence artificielle représente l'une des avancées technologiques 
    les plus fascinantes de notre époque. Les modèles de langage comme HIA-Model 
    démontrent qu'il est possible d'obtenir des performances exceptionnelles 
    avec des architectures innovantes et des ressources limitées.
    """ * 5  # Répéter pour avoir un texte plus long
    
    # Test de tokenisation
    logger.info("⚡ Benchmark tokenisation:")
    tokenization_times = []
    
    for i in range(100):
        start_time = time.time()
        tokens = tokenizer.encode(test_text, adaptive=True)
        end_time = time.time()
        tokenization_times.append(end_time - start_time)
    
    avg_tokenization_time = np.mean(tokenization_times) * 1000  # ms
    tokenization_throughput = len(test_text) / np.mean(tokenization_times)  # chars/sec
    
    logger.info(f"   Temps moyen: {avg_tokenization_time:.2f}ms")
    logger.info(f"   Débit: {tokenization_throughput:.0f} chars/sec")
    logger.info(f"   Tokens produits: {len(tokens)}")
    
    # Test de génération
    logger.info("🧠 Benchmark génération:")
    generation_times = []
    
    input_tokens = tokenizer.encode("L'intelligence artificielle", adaptive=True)
    input_ids = torch.tensor([input_tokens])
    
    for i in range(20):
        start_time = time.time()
        with torch.no_grad():
            outputs = model.generate(
                input_ids,
                max_new_tokens=50,
                do_sample=False,  # Deterministic pour la cohérence
                pad_token_id=tokenizer.get_pad_token_id()
            )
        end_time = time.time()
        generation_times.append(end_time - start_time)
    
    avg_generation_time = np.mean(generation_times) * 1000  # ms
    tokens_per_second = 50 / np.mean(generation_times)
    
    logger.info(f"   Temps moyen (50 tokens): {avg_generation_time:.2f}ms")
    logger.info(f"   Débit: {tokens_per_second:.0f} tokens/sec")
    
    # Statistiques du tokenizer
    tokenizer_stats = tokenizer.get_stats()
    logger.info(f"\n📈 Statistiques du tokenizer:")
    logger.info(f"   Appels d'encodage: {tokenizer_stats['encode_calls']}")
    logger.info(f"   Cache hit rate: {tokenizer_stats['cache_hit_rate']*100:.1f}%")
    logger.info(f"   Compression moyenne: {tokenizer_stats.get('avg_compression_ratio', 'N/A')}")


def save_hia_system(model, tokenizer, save_path: str = "checkpoints/hia_complete_system"):
    """Sauvegarde le système complet"""
    logger.info(f"💾 Sauvegarde du système HIA dans {save_path}...")
    
    import os
    os.makedirs(save_path, exist_ok=True)
    
    # Sauvegarde du modèle
    model_path = f"{save_path}/model"
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': model.config.__dict__
    }, f"{model_path}.pt")
    
    # Sauvegarde du tokenizer
    tokenizer_path = f"{save_path}/tokenizer"
    tokenizer.save_pretrained(tokenizer_path)
    
    logger.info("✅ Système sauvegardé avec succès!")
    return save_path


def load_hia_system(load_path: str = "checkpoints/hia_complete_system"):
    """Charge un système HIA complet"""
    logger.info(f"📂 Chargement du système HIA depuis {load_path}...")
    
    # Chargement du modèle
    model_checkpoint = torch.load(f"{load_path}/model.pt", map_location='cpu')
    model_config = HIAConfig(**model_checkpoint['config'])
    model = HIAForCausalLM(model_config)
    model.load_state_dict(model_checkpoint['model_state_dict'])
    
    # Chargement du tokenizer
    tokenizer = HIATokenizer.from_pretrained(f"{load_path}/tokenizer")
    
    logger.info("✅ Système chargé avec succès!")
    return model, tokenizer


def main():
    """Fonction principale de démonstration"""
    logger.info("🎯 === DÉMONSTRATION COMPLÈTE HIA-SYSTEM ===")
    
    try:
        # 1. Démonstration de génération de texte
        demo_text_generation()
        
        # 2. Support multilingue
        demo_multilingual_support()
        
        # 3. Benchmark de performance
        benchmark_performance()
        
        # 4. Sauvegarde/chargement
        model, tokenizer = create_hia_system("125m")
        save_path = save_hia_system(model, tokenizer)
        
        logger.info("\n🎉 Démonstration terminée avec succès!")
        logger.info("🚀 HIA-System (Model + Tokenizer) est entièrement opérationnel!")
        
    except Exception as e:
        logger.error(f"❌ Erreur lors de la démonstration: {e}")
        raise


if __name__ == "__main__":
    main()