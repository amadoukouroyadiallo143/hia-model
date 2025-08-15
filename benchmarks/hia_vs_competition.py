"""
Benchmark HIA-Tokenizer vs Concurrence (tiktoken, HuggingFace, SentencePiece)
==============================================================================

Benchmark complet comparant performances, compression et robustesse
"""

import time
import psutil
import numpy as np
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Any, Optional, Tuple
import pandas as pd
import json
from pathlib import Path
import gc
import torch

# Configuration du logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Imports de tokenizers
try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except ImportError:
    TIKTOKEN_AVAILABLE = False
    logger.warning("tiktoken non disponible")

try:
    from transformers import AutoTokenizer
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logger.warning("transformers non disponible")

try:
    import sentencepiece as spm
    SENTENCEPIECE_AVAILABLE = True
except ImportError:
    SENTENCEPIECE_AVAILABLE = False
    logger.warning("sentencepiece non disponible")

# Notre tokenizer révolutionnaire
from src.tokenizer import HIATokenizer, TokenizerConfig


class TokenizerBenchmark:
    """
    Suite de benchmarks complète pour comparer les tokenizers
    """
    
    def __init__(self, output_dir: str = "benchmarks/results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Tokenizers à tester
        self.tokenizers = {}
        self.results = {}
        
        # Métriques à mesurer
        self.metrics = [
            "encode_speed", "decode_speed", "compression_ratio",
            "memory_usage", "oov_rate", "multilingual_support",
            "robustness_score", "gpu_acceleration"
        ]
        
        self._setup_tokenizers()
        self._prepare_test_data()
        
        logger.info(f"🏁 Benchmark initialisé avec {len(self.tokenizers)} tokenizers")
    
    def _setup_tokenizers(self):
        """Configure tous les tokenizers disponibles"""
        
        # 1. HIA-Tokenizer (notre révolution)
        logger.info("🚀 Configuration HIA-Tokenizer...")
        hia_config = TokenizerConfig(
            vocab_size=50000,
            adaptive_compression=True,
            use_gpu=torch.cuda.is_available(),
            cache_size=10000
        )
        self.tokenizers["HIA-Tokenizer"] = {
            "tokenizer": HIATokenizer(hia_config),
            "type": "adaptive",
            "description": "Tokenizer révolutionnaire multi-niveaux"
        }
        
        # 2. tiktoken (OpenAI)
        if TIKTOKEN_AVAILABLE:
            logger.info("🔤 Configuration tiktoken...")
            try:
                self.tokenizers["tiktoken-cl100k"] = {
                    "tokenizer": tiktoken.get_encoding("cl100k_base"),
                    "type": "bpe",
                    "description": "OpenAI GPT-4 tokenizer"
                }
                self.tokenizers["tiktoken-o200k"] = {
                    "tokenizer": tiktoken.get_encoding("o200k_base"),
                    "type": "bpe", 
                    "description": "OpenAI GPT-4o tokenizer"
                }
            except Exception as e:
                logger.warning(f"Erreur tiktoken: {e}")
        
        # 3. HuggingFace tokenizers
        if TRANSFORMERS_AVAILABLE:
            logger.info("🤗 Configuration HuggingFace...")
            hf_models = [
                ("gpt2", "GPT-2 BPE"),
                ("bert-base-uncased", "BERT WordPiece"),
                ("microsoft/DialoGPT-medium", "DialoGPT BPE"),
                ("facebook/bart-base", "BART BPE")
            ]
            
            for model_name, description in hf_models:
                try:
                    tokenizer = AutoTokenizer.from_pretrained(model_name)
                    self.tokenizers[f"hf-{model_name.split('/')[-1]}"] = {
                        "tokenizer": tokenizer,
                        "type": "transformers",
                        "description": description
                    }
                except Exception as e:
                    logger.warning(f"Erreur {model_name}: {e}")
        
        # 4. SentencePiece
        if SENTENCEPIECE_AVAILABLE:
            logger.info("📝 Configuration SentencePiece...")
            # On utiliserait un modèle pré-entraîné ici
            # Pour la démo, on simule
            pass
    
    def _prepare_test_data(self):
        """Prépare les données de test multilingues et multi-domaines"""
        
        # Textes de test par catégorie
        self.test_data = {
            "short_english": [
                "Hello world!",
                "How are you?", 
                "Good morning.",
                "Thank you very much.",
                "See you later!"
            ],
            
            "long_english": [
                "The quick brown fox jumps over the lazy dog. " * 50,
                "Artificial intelligence is revolutionizing the way we work and live. " * 30,
                "In a world increasingly dominated by technology, the importance of human creativity cannot be overstated. " * 25
            ],
            
            "multilingual": [
                "Hello 世界 مرحبا мир",
                "Bonjour le monde ! 你好世界！ ¡Hola mundo!",
                "🌍 Global text with émojis 🚀 and ácçénts",
                "Здравствуй мир! こんにちは世界！ नमस्ते दुनिया!",
                "اللغة العربية والنص المختلط مع English"
            ],
            
            "code": [
                "def hello_world(): print('Hello, world!')",
                "import torch\nimport numpy as np\nfrom transformers import AutoTokenizer",
                "class MyClass:\n    def __init__(self, value):\n        self.value = value",
                "SELECT * FROM users WHERE age > 25 AND country = 'France';",
                "function calculateTotal(items) { return items.reduce((sum, item) => sum + item.price, 0); }"
            ],
            
            "noisy": [
                "Thiss iss a textt withh typooss",
                "ALLCAPS TEXT WITH WEIRD  SPACING",
                "miXeD cAsE tExT wItH nUmB3rS 123",
                "Text with... excessive!!! punctuation???",
                "Répétition répétition répétition du même mot"
            ],
            
            "cjk": [
                "这是一个中文测试文本，用于评估tokenizer的性能。",
                "日本語のテキストで、トークナイザーの性能をテストします。",
                "한국어 텍스트로 토크나이저의 성능을 테스트합니다.",
                "中日韩混合文本 Japanese text 한국어 텍스트",
                "漢字、ひらがな、カタカナ、한글 混合"
            ],
            
            "technical": [
                "The transformer architecture utilizes self-attention mechanisms for sequence-to-sequence modeling.",
                "GPU kernel optimization requires careful memory coalescing and thread divergence minimization.",
                "Byte-pair encoding tokenization improves subword representation efficiency in neural language models.",
                "CUDA programming involves parallel thread execution with shared memory synchronization primitives.",
                "Quantization techniques reduce model size while maintaining inference accuracy through bit-width reduction."
            ]
        }
        
        # Données pour tests de stress
        self.stress_data = {
            "very_long": "A" * 10000 + " " + "B" * 10000,
            "very_repetitive": "hello " * 1000,
            "extreme_multilingual": "🌍" * 100 + "世界" * 100 + "مرحبا" * 100,
            "code_dump": "def function():\n" + "    print('hello')\n" * 500
        }
        
        logger.info(f"📊 Données de test préparées: {sum(len(v) for v in self.test_data.values())} exemples")
    
    def run_complete_benchmark(self) -> Dict[str, Any]:
        """Lance le benchmark complet"""
        logger.info("🚀 === LANCEMENT DU BENCHMARK COMPLET ===")
        
        results = {}
        
        # 1. Benchmark de vitesse
        logger.info("⚡ Test de vitesse...")
        speed_results = self._benchmark_speed()
        results["speed"] = speed_results
        
        # 2. Benchmark de compression
        logger.info("🗜️ Test de compression...")
        compression_results = self._benchmark_compression()
        results["compression"] = compression_results
        
        # 3. Benchmark multilingue
        logger.info("🌍 Test multilingue...")
        multilingual_results = self._benchmark_multilingual()
        results["multilingual"] = multilingual_results
        
        # 4. Benchmark de robustesse
        logger.info("🛡️ Test de robustesse...")
        robustness_results = self._benchmark_robustness()
        results["robustness"] = robustness_results
        
        # 5. Benchmark mémoire
        logger.info("💾 Test mémoire...")
        memory_results = self._benchmark_memory()
        results["memory"] = memory_results
        
        # 6. Analyse globale
        logger.info("📊 Analyse globale...")
        global_analysis = self._analyze_global_performance(results)
        results["global_analysis"] = global_analysis
        
        # Sauvegarde des résultats
        self._save_results(results)
        
        # Génération des rapports
        self._generate_reports(results)
        
        logger.info("✅ Benchmark complet terminé!")
        return results
    
    def _benchmark_speed(self) -> Dict[str, Any]:
        """Benchmark de vitesse d'encodage/décodage"""
        results = {"encode": {}, "decode": {}, "throughput": {}}
        
        # Texte de test standard
        test_text = " ".join(self.test_data["long_english"])
        
        for name, tokenizer_info in self.tokenizers.items():
            tokenizer = tokenizer_info["tokenizer"]
            logger.info(f"   Testing {name}...")
            
            # Test d'encodage
            encode_times = []
            tokens_list = []
            
            for _ in range(100):  # 100 itérations pour la précision
                start_time = time.perf_counter()
                
                try:
                    if name.startswith("tiktoken"):
                        tokens = tokenizer.encode(test_text)
                    elif name.startswith("hf-"):
                        tokens = tokenizer.encode(test_text, add_special_tokens=False)
                    elif name == "HIA-Tokenizer":
                        tokens = tokenizer.encode(test_text, adaptive=True)
                    else:
                        continue
                    
                    end_time = time.perf_counter()
                    encode_times.append(end_time - start_time)
                    tokens_list.append(tokens)
                    
                except Exception as e:
                    logger.warning(f"Erreur encodage {name}: {e}")
                    continue
            
            if encode_times:
                avg_encode_time = np.mean(encode_times)
                std_encode_time = np.std(encode_times)
                
                # Test de décodage
                decode_times = []
                if tokens_list:
                    sample_tokens = tokens_list[0]
                    
                    for _ in range(100):
                        start_time = time.perf_counter()
                        
                        try:
                            if name.startswith("tiktoken"):
                                decoded = tokenizer.decode(sample_tokens)
                            elif name.startswith("hf-"):
                                decoded = tokenizer.decode(sample_tokens, skip_special_tokens=True)
                            elif name == "HIA-Tokenizer":
                                decoded = tokenizer.decode(sample_tokens, skip_special_tokens=True)
                            
                            end_time = time.perf_counter()
                            decode_times.append(end_time - start_time)
                            
                        except Exception as e:
                            logger.warning(f"Erreur décodage {name}: {e}")
                            continue
                
                avg_decode_time = np.mean(decode_times) if decode_times else float('inf')
                
                # Calcul du throughput
                text_length = len(test_text)
                tokens_count = len(sample_tokens) if tokens_list else 0
                
                chars_per_sec = text_length / avg_encode_time if avg_encode_time > 0 else 0
                tokens_per_sec = tokens_count / avg_encode_time if avg_encode_time > 0 else 0
                
                results["encode"][name] = {
                    "avg_time_ms": avg_encode_time * 1000,
                    "std_time_ms": std_encode_time * 1000,
                    "chars_per_sec": chars_per_sec,
                    "tokens_per_sec": tokens_per_sec
                }
                
                results["decode"][name] = {
                    "avg_time_ms": avg_decode_time * 1000,
                    "tokens_per_sec": tokens_count / avg_decode_time if avg_decode_time > 0 else 0
                }
                
                results["throughput"][name] = {
                    "encode_throughput": chars_per_sec,
                    "decode_throughput": tokens_count / avg_decode_time if avg_decode_time > 0 else 0,
                    "total_tokens": tokens_count
                }
        
        return results
    
    def _benchmark_compression(self) -> Dict[str, Any]:
        """Benchmark de taux de compression"""
        results = {}
        
        for name, tokenizer_info in self.tokenizers.items():
            tokenizer = tokenizer_info["tokenizer"]
            results[name] = {"by_category": {}, "overall": {}}
            
            total_bytes = 0
            total_tokens = 0
            
            for category, texts in self.test_data.items():
                category_bytes = 0
                category_tokens = 0
                
                for text in texts:
                    try:
                        # Encodage selon le type de tokenizer
                        if name.startswith("tiktoken"):
                            tokens = tokenizer.encode(text)
                        elif name.startswith("hf-"):
                            tokens = tokenizer.encode(text, add_special_tokens=False)
                        elif name == "HIA-Tokenizer":
                            tokens = tokenizer.encode(text, adaptive=True)
                        else:
                            continue
                        
                        bytes_count = len(text.encode('utf-8'))
                        tokens_count = len(tokens)
                        
                        category_bytes += bytes_count
                        category_tokens += tokens_count
                        total_bytes += bytes_count
                        total_tokens += tokens_count
                        
                    except Exception as e:
                        logger.warning(f"Erreur compression {name} sur '{text[:30]}...': {e}")
                        continue
                
                if category_tokens > 0:
                    compression_ratio = category_bytes / category_tokens
                    results[name]["by_category"][category] = {
                        "bytes": category_bytes,
                        "tokens": category_tokens,
                        "compression_ratio": compression_ratio
                    }
            
            # Compression globale
            if total_tokens > 0:
                overall_compression = total_bytes / total_tokens
                results[name]["overall"] = {
                    "total_bytes": total_bytes,
                    "total_tokens": total_tokens,
                    "compression_ratio": overall_compression
                }
        
        return results
    
    def _benchmark_multilingual(self) -> Dict[str, Any]:
        """Benchmark du support multilingue"""
        results = {}
        
        # Textes spécifiques par langue
        multilingual_tests = {
            "chinese": ["你好世界，这是一个中文测试。"] * 10,
            "arabic": ["مرحبا بالعالم، هذا اختبار باللغة العربية."] * 10,
            "japanese": ["こんにちは世界、これは日本語のテストです。"] * 10,
            "korean": ["안녕하세요 세계, 이것은 한국어 테스트입니다."] * 10,
            "emoji": ["🌍🚀😊🎉✨🔥💯🎯"] * 10,
            "mixed": ["Hello 世界 مرحبا 🌍"] * 10
        }
        
        for name, tokenizer_info in self.tokenizers.items():
            tokenizer = tokenizer_info["tokenizer"]
            results[name] = {}
            
            for lang, texts in multilingual_tests.items():
                lang_results = {
                    "success_rate": 0,
                    "avg_compression": 0,
                    "encoding_errors": 0,
                    "decoding_errors": 0
                }
                
                successful_encodings = 0
                total_compression = 0
                
                for text in texts:
                    try:
                        # Encodage
                        if name.startswith("tiktoken"):
                            tokens = tokenizer.encode(text)
                        elif name.startswith("hf-"):
                            tokens = tokenizer.encode(text, add_special_tokens=False)
                        elif name == "HIA-Tokenizer":
                            tokens = tokenizer.encode(text, adaptive=True)
                        else:
                            continue
                        
                        # Décodage pour vérifier l'intégrité
                        try:
                            if name.startswith("tiktoken"):
                                decoded = tokenizer.decode(tokens)
                            elif name.startswith("hf-"):
                                decoded = tokenizer.decode(tokens, skip_special_tokens=True)
                            elif name == "HIA-Tokenizer":
                                decoded = tokenizer.decode(tokens, skip_special_tokens=True)
                            
                            # Vérification de l'intégrité (approximative)
                            if len(decoded.strip()) > 0:
                                successful_encodings += 1
                                compression = len(text.encode('utf-8')) / len(tokens)
                                total_compression += compression
                            else:
                                lang_results["decoding_errors"] += 1
                                
                        except Exception:
                            lang_results["decoding_errors"] += 1
                        
                    except Exception:
                        lang_results["encoding_errors"] += 1
                
                # Calcul des métriques
                total_attempts = len(texts)
                lang_results["success_rate"] = successful_encodings / total_attempts
                lang_results["avg_compression"] = total_compression / max(successful_encodings, 1)
                
                results[name][lang] = lang_results
        
        return results
    
    def _benchmark_robustness(self) -> Dict[str, Any]:
        """Benchmark de robustesse au bruit et aux erreurs"""
        results = {}
        
        # Tests de robustesse
        robustness_tests = {
            "typos": [
                "Thiss iss a textt withh manyyy typooss",
                "Helllo wrold, hoow aree youu toodyy?",
                "Pleasse chekc thiss documannt carefullly"
            ],
            "case_variations": [
                "ALLCAPS TEXT FOR TESTING",
                "lowercase text for testing", 
                "MiXeD cAsE tExT fOr TeStInG"
            ],
            "punctuation": [
                "Text...with...excessive...dots",
                "What??? Really??? Are you sure???",
                "Mix!!! of... punctuation??? marks..."
            ],
            "whitespace": [
                "Text    with    extra    spaces",
                "Text\n\nwith\n\nmultiple\n\nlines",
                "Text\twith\ttabs\tand\tspaces  "
            ],
            "repetition": [
                "repeat repeat repeat repeat repeat",
                "same same same same same same same",
                "word word word word word word word"
            ]
        }
        
        for name, tokenizer_info in self.tokenizers.items():
            tokenizer = tokenizer_info["tokenizer"]
            results[name] = {"total_score": 0, "category_scores": {}}
            
            total_score = 0
            
            for category, texts in robustness_tests.items():
                category_score = 0
                
                for text in texts:
                    try:
                        # Test d'encodage/décodage
                        if name.startswith("tiktoken"):
                            tokens = tokenizer.encode(text)
                            decoded = tokenizer.decode(tokens)
                        elif name.startswith("hf-"):
                            tokens = tokenizer.encode(text, add_special_tokens=False)
                            decoded = tokenizer.decode(tokens, skip_special_tokens=True)
                        elif name == "HIA-Tokenizer":
                            tokens = tokenizer.encode(text, adaptive=True)
                            decoded = tokenizer.decode(tokens, skip_special_tokens=True)
                        else:
                            continue
                        
                        # Score basé sur la préservation de l'information
                        if len(decoded.strip()) > 0:
                            # Score simple : ratio de longueur préservée
                            length_ratio = len(decoded.strip()) / len(text.strip())
                            score = min(length_ratio, 1.0)  # Cap à 1.0
                            category_score += score
                        
                    except Exception:
                        # Pénalité pour les erreurs
                        category_score += 0
                
                avg_category_score = category_score / len(texts)
                results[name]["category_scores"][category] = avg_category_score
                total_score += avg_category_score
            
            results[name]["total_score"] = total_score / len(robustness_tests)
        
        return results
    
    def _benchmark_memory(self) -> Dict[str, Any]:
        """Benchmark d'utilisation mémoire"""
        results = {}
        
        # Texte de test volumineux
        large_text = " ".join(self.test_data["long_english"]) * 10
        
        for name, tokenizer_info in self.tokenizers.items():
            tokenizer = tokenizer_info["tokenizer"]
            
            # Mesure mémoire avant
            gc.collect()
            mem_before = psutil.Process().memory_info().rss / 1024 / 1024  # MB
            
            try:
                # Opération d'encodage intensive
                start_time = time.time()
                
                if name.startswith("tiktoken"):
                    tokens = tokenizer.encode(large_text)
                elif name.startswith("hf-"):
                    tokens = tokenizer.encode(large_text, add_special_tokens=False)
                elif name == "HIA-Tokenizer":
                    tokens = tokenizer.encode(large_text, adaptive=True)
                else:
                    continue
                
                end_time = time.time()
                
                # Mesure mémoire après
                mem_after = psutil.Process().memory_info().rss / 1024 / 1024  # MB
                
                results[name] = {
                    "memory_used_mb": mem_after - mem_before,
                    "processing_time_s": end_time - start_time,
                    "tokens_generated": len(tokens),
                    "memory_per_token_kb": (mem_after - mem_before) * 1024 / len(tokens) if tokens else 0
                }
                
            except Exception as e:
                logger.warning(f"Erreur mémoire {name}: {e}")
                results[name] = {
                    "memory_used_mb": float('inf'),
                    "processing_time_s": float('inf'),
                    "tokens_generated": 0,
                    "memory_per_token_kb": float('inf')
                }
        
        return results
    
    def _analyze_global_performance(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Analyse globale des performances"""
        analysis = {
            "rankings": {},
            "recommendations": [],
            "summary": {}
        }
        
        # Extraction des métriques clés
        tokenizer_scores = {}
        
        for name in self.tokenizers.keys():
            scores = {}
            
            # Score de vitesse (plus rapide = mieux)
            if name in results["speed"]["encode"]:
                encode_speed = results["speed"]["encode"][name]["tokens_per_sec"]
                scores["speed"] = min(encode_speed / 10000, 1.0)  # Normalisation
            
            # Score de compression (plus de compression = mieux)
            if name in results["compression"]:
                compression = results["compression"][name]["overall"].get("compression_ratio", 1)
                scores["compression"] = min(compression / 8, 1.0)  # Normalisation
            
            # Score multilingue
            if name in results["multilingual"]:
                multilingual_scores = []
                for lang_result in results["multilingual"][name].values():
                    if isinstance(lang_result, dict):
                        multilingual_scores.append(lang_result.get("success_rate", 0))
                scores["multilingual"] = np.mean(multilingual_scores) if multilingual_scores else 0
            
            # Score de robustesse
            if name in results["robustness"]:
                scores["robustness"] = results["robustness"][name]["total_score"]
            
            # Score mémoire (moins = mieux)
            if name in results["memory"]:
                memory_usage = results["memory"][name]["memory_per_token_kb"]
                scores["memory"] = max(0, 1 - memory_usage / 100) if memory_usage != float('inf') else 0
            
            # Score global pondéré
            weights = {
                "speed": 0.3,
                "compression": 0.2,
                "multilingual": 0.2,
                "robustness": 0.2,
                "memory": 0.1
            }
            
            global_score = sum(scores.get(metric, 0) * weight for metric, weight in weights.items())
            tokenizer_scores[name] = {
                "individual_scores": scores,
                "global_score": global_score
            }
        
        # Classement
        sorted_tokenizers = sorted(tokenizer_scores.items(), key=lambda x: x[1]["global_score"], reverse=True)
        
        analysis["rankings"] = {
            "overall": [{"name": name, "score": data["global_score"]} for name, data in sorted_tokenizers],
            "by_metric": {}
        }
        
        # Classement par métrique
        for metric in ["speed", "compression", "multilingual", "robustness", "memory"]:
            metric_ranking = sorted(
                [(name, data["individual_scores"].get(metric, 0)) for name, data in tokenizer_scores.items()],
                key=lambda x: x[1], reverse=True
            )
            analysis["rankings"]["by_metric"][metric] = [{"name": name, "score": score} for name, score in metric_ranking]
        
        # Recommandations
        best_overall = sorted_tokenizers[0][0]
        analysis["recommendations"] = [
            f"🏆 Meilleur tokenizer global: {best_overall}",
            f"⚡ Plus rapide: {analysis['rankings']['by_metric']['speed'][0]['name']}",
            f"🗜️ Meilleure compression: {analysis['rankings']['by_metric']['compression'][0]['name']}",
            f"🌍 Meilleur multilingue: {analysis['rankings']['by_metric']['multilingual'][0]['name']}",
            f"🛡️ Plus robuste: {analysis['rankings']['by_metric']['robustness'][0]['name']}"
        ]
        
        return analysis
    
    def _save_results(self, results: Dict[str, Any]):
        """Sauvegarde les résultats en JSON"""
        output_file = self.output_dir / "benchmark_results.json"
        
        # Conversion des types numpy pour JSON
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, dict):
                return {key: convert_numpy(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy(item) for item in obj]
            return obj
        
        results_serializable = convert_numpy(results)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results_serializable, f, indent=2, ensure_ascii=False)
        
        logger.info(f"💾 Résultats sauvegardés: {output_file}")
    
    def _generate_reports(self, results: Dict[str, Any]):
        """Génère des rapports visuels et textuels"""
        
        # 1. Rapport de vitesse
        self._generate_speed_report(results["speed"])
        
        # 2. Rapport de compression
        self._generate_compression_report(results["compression"])
        
        # 3. Rapport multilingue
        self._generate_multilingual_report(results["multilingual"])
        
        # 4. Rapport global
        self._generate_global_report(results["global_analysis"])
        
        logger.info(f"📊 Rapports générés dans {self.output_dir}")
    
    def _generate_speed_report(self, speed_results: Dict[str, Any]):
        """Génère le rapport de vitesse"""
        if not speed_results["encode"]:
            return
        
        # Graphique de vitesse d'encodage
        plt.figure(figsize=(12, 8))
        
        tokenizers = list(speed_results["encode"].keys())
        speeds = [speed_results["encode"][name]["tokens_per_sec"] for name in tokenizers]
        
        bars = plt.bar(tokenizers, speeds, color=['red' if name == 'HIA-Tokenizer' else 'lightblue' for name in tokenizers])
        plt.title('Vitesse d\'Encodage - Tokens/Seconde', fontsize=16, fontweight='bold')
        plt.ylabel('Tokens par Seconde')
        plt.xticks(rotation=45, ha='right')
        
        # Annotation des valeurs
        for bar, speed in zip(bars, speeds):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(speeds)*0.01,
                    f'{speed:.0f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'speed_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _generate_compression_report(self, compression_results: Dict[str, Any]):
        """Génère le rapport de compression"""
        if not compression_results:
            return
        
        # Graphique de compression par catégorie
        categories = list(self.test_data.keys())
        tokenizer_names = [name for name in compression_results.keys() if "overall" in compression_results[name]]
        
        if not tokenizer_names:
            return
        
        fig, ax = plt.subplots(figsize=(14, 8))
        
        x = np.arange(len(categories))
        width = 0.8 / len(tokenizer_names)
        
        for i, tokenizer_name in enumerate(tokenizer_names):
            ratios = []
            for category in categories:
                if category in compression_results[tokenizer_name]["by_category"]:
                    ratios.append(compression_results[tokenizer_name]["by_category"][category]["compression_ratio"])
                else:
                    ratios.append(0)
            
            offset = (i - len(tokenizer_names)/2 + 0.5) * width
            color = 'red' if tokenizer_name == 'HIA-Tokenizer' else 'lightblue'
            ax.bar(x + offset, ratios, width, label=tokenizer_name, color=color, alpha=0.8)
        
        ax.set_xlabel('Catégories de Texte')
        ax.set_ylabel('Ratio de Compression (bytes/tokens)')
        ax.set_title('Ratio de Compression par Catégorie', fontsize=16, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(categories, rotation=45, ha='right')
        ax.legend()
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'compression_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _generate_multilingual_report(self, multilingual_results: Dict[str, Any]):
        """Génère le rapport multilingue"""
        if not multilingual_results:
            return
        
        # Heatmap des taux de succès multilingues
        tokenizer_names = list(multilingual_results.keys())
        languages = list(next(iter(multilingual_results.values())).keys())
        
        success_matrix = []
        for tokenizer_name in tokenizer_names:
            row = []
            for lang in languages:
                if lang in multilingual_results[tokenizer_name]:
                    success_rate = multilingual_results[tokenizer_name][lang]["success_rate"]
                    row.append(success_rate * 100)  # Pourcentage
                else:
                    row.append(0)
            success_matrix.append(row)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(success_matrix, 
                   xticklabels=languages,
                   yticklabels=tokenizer_names,
                   annot=True, 
                   fmt='.1f',
                   cmap='RdYlGn',
                   cbar_kws={'label': 'Taux de Succès (%)'})
        
        plt.title('Support Multilingue - Taux de Succès par Langue', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(self.output_dir / 'multilingual_support.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _generate_global_report(self, analysis: Dict[str, Any]):
        """Génère le rapport global"""
        # Graphique radar des performances
        rankings = analysis["rankings"]["by_metric"]
        metrics = list(rankings.keys())
        tokenizer_names = list(self.tokenizers.keys())
        
        # Création du graphique radar
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]  # Fermeture du polygone
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        for tokenizer_name in tokenizer_names[:5]:  # Top 5 seulement
            values = []
            for metric in metrics:
                # Trouve le score pour ce tokenizer dans ce métrique
                scores = rankings[metric]
                tokenizer_score = next((item["score"] for item in scores if item["name"] == tokenizer_name), 0)
                values.append(tokenizer_score)
            
            values += values[:1]  # Fermeture du polygone
            
            color = 'red' if tokenizer_name == 'HIA-Tokenizer' else None
            linewidth = 3 if tokenizer_name == 'HIA-Tokenizer' else 1
            
            ax.plot(angles, values, 'o-', linewidth=linewidth, label=tokenizer_name, color=color)
            if tokenizer_name == 'HIA-Tokenizer':
                ax.fill(angles, values, alpha=0.25, color='red')
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics)
        ax.set_ylim(0, 1)
        ax.set_title('Comparaison Globale des Performances', size=16, fontweight='bold', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'global_performance_radar.png', dpi=300, bbox_inches='tight')
        plt.close()


def main():
    """Fonction principale de benchmark"""
    logger.info("🚀 === BENCHMARK HIA-TOKENIZER VS CONCURRENCE ===")
    
    try:
        # Création du benchmark
        benchmark = TokenizerBenchmark()
        
        # Lancement du benchmark complet
        results = benchmark.run_complete_benchmark()
        
        # Affichage des résultats clés
        if "global_analysis" in results:
            analysis = results["global_analysis"]
            
            logger.info("\n🏆 === RÉSULTATS FINALS ===")
            logger.info("🥇 Classement général:")
            for i, item in enumerate(analysis["rankings"]["overall"][:5], 1):
                score = item["score"]
                name = item["name"]
                emoji = "🏆" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else "📊"
                logger.info(f"   {emoji} {i}. {name}: {score:.3f}")
            
            logger.info("\n🎯 Recommandations:")
            for rec in analysis["recommendations"]:
                logger.info(f"   {rec}")
        
        logger.info(f"\n📊 Rapports détaillés disponibles dans: benchmarks/results/")
        logger.info("🎉 Benchmark terminé avec succès!")
        
        return results
        
    except Exception as e:
        logger.error(f"❌ Erreur pendant le benchmark: {e}")
        raise


if __name__ == "__main__":
    main()