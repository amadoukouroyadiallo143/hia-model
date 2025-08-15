"""
Granularity Predictor: Prédicteur neuronal de la granularité optimale
Détermine automatiquement le niveau de tokenisation optimal pour un texte donné
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Dict, Tuple, Optional
import logging
import re
from collections import Counter
import unicodedata

logger = logging.getLogger(__name__)


class TextAnalyzer:
    """
    Analyseur de caractéristiques textuelles pour prédire la granularité optimale
    """
    
    @staticmethod
    def analyze_text_features(text: str) -> Dict[str, float]:
        """
        Analyse les caractéristiques d'un texte pour prédire la granularité optimale
        
        Args:
            text: Texte à analyser
            
        Returns:
            Dictionnaire de caractéristiques normalisées
        """
        if not text:
            return {f: 0.0 for f in TextAnalyzer.get_feature_names()}
        
        features = {}
        text_len = len(text)
        
        # 1. Caractéristiques de longueur
        features['text_length'] = min(text_len / 1000.0, 1.0)  # Normalisation
        features['word_count'] = min(len(text.split()) / 200.0, 1.0)
        
        # 2. Complexité linguistique
        unique_chars = len(set(text))
        features['char_diversity'] = unique_chars / max(text_len, 1)
        features['vocab_richness'] = len(set(text.lower().split())) / max(len(text.split()), 1)
        
        # 3. Types de caractères
        ascii_count = sum(1 for c in text if ord(c) < 128)
        features['ascii_ratio'] = ascii_count / max(text_len, 1)
        
        # Unicode categories
        unicode_categories = Counter(unicodedata.category(c) for c in text)
        total_chars = sum(unicode_categories.values())
        features['letter_ratio'] = unicode_categories.get('Lu', 0) + unicode_categories.get('Ll', 0)
        features['letter_ratio'] /= max(total_chars, 1)
        features['digit_ratio'] = unicode_categories.get('Nd', 0) / max(total_chars, 1)
        features['punct_ratio'] = sum(unicode_categories.get(cat, 0) for cat in ['Po', 'Ps', 'Pe', 'Pc', 'Pd'])
        features['punct_ratio'] /= max(total_chars, 1)
        
        # 4. Patterns linguistiques
        # Répétitions de caractères (indicateur de spam/bruit)
        repeated_chars = len(re.findall(r'(.)\1{2,}', text))
        features['repetition_ratio'] = repeated_chars / max(text_len, 1)
        
        # Mots très longs (techniques/composés)
        words = text.split()
        long_words = sum(1 for word in words if len(word) > 10)
        features['long_word_ratio'] = long_words / max(len(words), 1)
        
        # 5. Détection de langues/scripts
        # CJK characters (Chinese, Japanese, Korean)
        cjk_count = sum(1 for c in text if '\u4e00' <= c <= '\u9fff' or 
                       '\u3400' <= c <= '\u4dbf' or '\u3040' <= c <= '\u309f' or 
                       '\u30a0' <= c <= '\u30ff')
        features['cjk_ratio'] = cjk_count / max(text_len, 1)
        
        # Arabe
        arabic_count = sum(1 for c in text if '\u0600' <= c <= '\u06ff')
        features['arabic_ratio'] = arabic_count / max(text_len, 1)
        
        # 6. Patterns de code
        # Détection de code informatique
        code_indicators = ['{', '}', '()', '=>', '->', '==', '!=', '&&', '||']
        code_score = sum(text.count(indicator) for indicator in code_indicators)
        features['code_likelihood'] = min(code_score / max(text_len, 1) * 100, 1.0)
        
        # Camel case (indicateur de code)
        camel_case_count = len(re.findall(r'[a-z][A-Z]', text))
        features['camel_case_ratio'] = camel_case_count / max(text_len, 1)
        
        # 7. Entropie et prédictibilité
        char_counts = Counter(text)
        if char_counts:
            entropy = -sum((count/text_len) * np.log2(count/text_len) 
                          for count in char_counts.values())
            features['entropy'] = entropy / 8.0  # Normalisation (max théorique ~8 pour ASCII)
        else:
            features['entropy'] = 0.0
        
        # 8. Patterns de whitespace et structure
        features['space_ratio'] = text.count(' ') / max(text_len, 1)
        features['newline_ratio'] = text.count('\n') / max(text_len, 1)
        
        # Longueur moyenne des mots
        if words:
            avg_word_len = sum(len(word) for word in words) / len(words)
            features['avg_word_length'] = min(avg_word_len / 15.0, 1.0)  # Normalisation
        else:
            features['avg_word_length'] = 0.0
        
        return features
    
    @staticmethod
    def get_feature_names() -> List[str]:
        """Retourne la liste des noms de caractéristiques"""
        return [
            'text_length', 'word_count', 'char_diversity', 'vocab_richness',
            'ascii_ratio', 'letter_ratio', 'digit_ratio', 'punct_ratio',
            'repetition_ratio', 'long_word_ratio', 'cjk_ratio', 'arabic_ratio',
            'code_likelihood', 'camel_case_ratio', 'entropy', 'space_ratio',
            'newline_ratio', 'avg_word_length'
        ]


class GranularityClassifier(nn.Module):
    """
    Classificateur neuronal pour prédire la granularité optimale
    """
    
    def __init__(self, input_dim: int = 18, hidden_dim: int = 64):
        super().__init__()
        self.input_dim = input_dim
        
        # Architecture du classificateur
        self.feature_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU()
        )
        
        # Têtes de classification pour chaque granularité
        self.granularity_head = nn.Linear(hidden_dim // 2, 5)  # bit, byte, char, subword, word
        
        # Tête de régression pour score de confiance
        self.confidence_head = nn.Linear(hidden_dim // 2, 1)
    
    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass du classificateur
        
        Args:
            features: (batch_size, input_dim) tensor de caractéristiques
            
        Returns:
            granularity_logits: (batch_size, 5) logits pour chaque granularité
            confidence_scores: (batch_size, 1) scores de confiance
        """
        # Extraction de caractéristiques
        feature_repr = self.feature_net(features)
        
        # Prédictions
        granularity_logits = self.granularity_head(feature_repr)
        confidence_scores = torch.sigmoid(self.confidence_head(feature_repr))
        
        return granularity_logits, confidence_scores


class GranularityPredictor:
    """
    Prédicteur de granularité optimale pour la tokenisation adaptative
    """
    
    def __init__(self, model_path: Optional[str] = None):
        self.feature_names = TextAnalyzer.get_feature_names()
        self.granularity_names = ['bit', 'byte', 'char', 'subword', 'word']
        
        # Modèle neuronal
        self.classifier = GranularityClassifier(input_dim=len(self.feature_names))
        self.is_trained = False
        
        # Chargement du modèle pré-entraîné si fourni
        if model_path:
            self.load_model(model_path)
        
        # Règles heuristiques de fallback
        self.heuristic_rules = self._init_heuristic_rules()
        
        logger.info(f"🎯 GranularityPredictor initialisé avec {len(self.feature_names)} features")
    
    def _init_heuristic_rules(self) -> Dict[str, str]:
        """Initialise les règles heuristiques de fallback"""
        return {
            'high_cjk': 'byte',       # Langues CJK -> byte level
            'high_code': 'char',      # Code informatique -> char level
            'high_entropy': 'bit',    # Haute entropie -> bit level
            'short_text': 'char',     # Texte court -> char level
            'long_text': 'subword',   # Texte long -> subword level
            'normal_text': 'subword'  # Texte normal -> subword level
        }
    
    def _extract_features(self, text: str) -> torch.Tensor:
        """Extrait les caractéristiques d'un texte"""
        features_dict = TextAnalyzer.analyze_text_features(text)
        
        # Assure l'ordre des caractéristiques
        features_list = [features_dict.get(name, 0.0) for name in self.feature_names]
        
        return torch.tensor(features_list, dtype=torch.float32)
    
    def _heuristic_predict(self, text: str) -> str:
        """Prédiction heuristique de fallback"""
        features = TextAnalyzer.analyze_text_features(text)
        
        # Règles heuristiques simples
        if features['cjk_ratio'] > 0.3:
            return 'byte'
        elif features['code_likelihood'] > 0.1:
            return 'char'
        elif features['entropy'] > 0.8:
            return 'bit'
        elif features['text_length'] < 0.1:  # Texte très court
            return 'char'
        elif features['text_length'] > 0.8:  # Texte très long
            return 'subword'
        else:
            return 'subword'  # Default
    
    def predict(self, text: str, use_confidence: bool = True) -> str:
        """
        Prédit la granularité optimale pour un texte
        
        Args:
            text: Texte à analyser
            use_confidence: Utiliser le score de confiance
            
        Returns:
            Granularité optimale ('bit', 'byte', 'char', 'subword', 'word')
        """
        if not text:
            return 'subword'
        
        # Si le modèle n'est pas entraîné, utilise les heuristiques
        if not self.is_trained:
            return self._heuristic_predict(text)
        
        # Extraction des caractéristiques
        features = self._extract_features(text).unsqueeze(0)  # (1, input_dim)
        
        # Prédiction neuronale
        self.classifier.eval()
        with torch.no_grad():
            granularity_logits, confidence_scores = self.classifier(features)
            
            # Softmax pour les probabilités
            granularity_probs = F.softmax(granularity_logits, dim=-1)
            predicted_idx = granularity_probs.argmax(dim=-1).item()
            predicted_granularity = self.granularity_names[predicted_idx]
            
            # Score de confiance
            confidence = confidence_scores.item()
            
            # Si la confiance est faible, utilise les heuristiques
            if use_confidence and confidence < 0.6:
                logger.debug(f"Faible confiance ({confidence:.2f}), utilisation heuristique")
                return self._heuristic_predict(text)
            
            return predicted_granularity
    
    def predict_with_scores(self, text: str) -> Dict[str, float]:
        """
        Prédit avec les scores de probabilité pour chaque granularité
        
        Args:
            text: Texte à analyser
            
        Returns:
            Dictionnaire {granularité: probabilité}
        """
        if not text or not self.is_trained:
            # Retourne une distribution uniforme
            return {name: 0.2 for name in self.granularity_names}
        
        # Extraction des caractéristiques
        features = self._extract_features(text).unsqueeze(0)
        
        # Prédiction
        self.classifier.eval()
        with torch.no_grad():
            granularity_logits, confidence_scores = self.classifier(features)
            granularity_probs = F.softmax(granularity_logits, dim=-1)
            
            # Convertit en dictionnaire
            scores = {}
            for i, name in enumerate(self.granularity_names):
                scores[name] = granularity_probs[0, i].item()
            
            scores['confidence'] = confidence_scores.item()
            
            return scores
    
    def train(self, training_data: List[Tuple[str, str]], epochs: int = 50, batch_size: int = 32):
        """
        Entraîne le prédicteur de granularité
        
        Args:
            training_data: Liste de (texte, granularité_optimale)
            epochs: Nombre d'époques
            batch_size: Taille des batches
        """
        logger.info(f"🏋️ Entraînement du prédicteur sur {len(training_data)} exemples...")
        
        # Prépare les données
        features_list = []
        labels_list = []
        
        for text, granularity in training_data:
            features = self._extract_features(text)
            label = self.granularity_names.index(granularity) if granularity in self.granularity_names else 3  # default: subword
            
            features_list.append(features)
            labels_list.append(label)
        
        if not features_list:
            logger.warning("Aucune donnée d'entraînement valide")
            return
        
        # Convertit en tensors
        X = torch.stack(features_list)
        y = torch.tensor(labels_list, dtype=torch.long)
        
        # Optimiseur et critère
        optimizer = torch.optim.AdamW(self.classifier.parameters(), lr=1e-3, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()
        
        # Entraînement
        self.classifier.train()
        
        for epoch in range(epochs):
            total_loss = 0
            num_batches = 0
            
            # Mini-batches
            for i in range(0, len(X), batch_size):
                batch_X = X[i:i+batch_size]
                batch_y = y[i:i+batch_size]
                
                # Forward pass
                granularity_logits, confidence_scores = self.classifier(batch_X)
                
                # Perte
                loss = criterion(granularity_logits, batch_y)
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.classifier.parameters(), 1.0)
                optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
            
            avg_loss = total_loss / max(num_batches, 1)
            
            if (epoch + 1) % 10 == 0:
                logger.info(f"  Époque {epoch+1}/{epochs}: Loss = {avg_loss:.4f}")
        
        self.is_trained = True
        logger.info("✅ Entraînement du prédicteur terminé!")
    
    def save_model(self, filepath: str):
        """Sauvegarde le modèle entraîné"""
        torch.save({
            'model_state_dict': self.classifier.state_dict(),
            'feature_names': self.feature_names,
            'granularity_names': self.granularity_names,
            'is_trained': self.is_trained
        }, filepath)
        
        logger.info(f"💾 Modèle de prédiction sauvegardé: {filepath}")
    
    def load_model(self, filepath: str):
        """Charge un modèle pré-entraîné"""
        checkpoint = torch.load(filepath, map_location='cpu')
        
        self.classifier.load_state_dict(checkpoint['model_state_dict'])
        self.feature_names = checkpoint['feature_names']
        self.granularity_names = checkpoint['granularity_names']
        self.is_trained = checkpoint['is_trained']
        
        logger.info(f"📂 Modèle de prédiction chargé: {filepath}")


# Fonctions utilitaires
def create_granularity_predictor(model_path: Optional[str] = None) -> GranularityPredictor:
    """Factory function pour créer un prédicteur de granularité"""
    return GranularityPredictor(model_path=model_path)