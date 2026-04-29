import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

try:
    from sentence_transformers import SentenceTransformer, util
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False
    print("Warning: sentence-transformers not installed. Semantic similarity features will be limited.")


@dataclass
class SimilarityResult:
    note_id: int
    title: str
    content: str
    similarity_score: float
    common_entities: List[str]
    match_reason: str


class SemanticSimilarity:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = None
        self.model_name = model_name
        
        if HAS_TRANSFORMERS:
            self._load_model()
    
    def _load_model(self):
        try:
            print(f"Loading Sentence-BERT model: {self.model_name}...")
            self.model = SentenceTransformer(self.model_name)
            print("Model loaded successfully.")
        except Exception as e:
            print(f"Warning: Failed to load Sentence-BERT model: {e}")
            self.model = None
    
    def encode(self, text: str) -> Optional[np.ndarray]:
        if self.model is None:
            return None
        
        try:
            return self.model.encode(text, convert_to_numpy=True)
        except Exception as e:
            print(f"Encoding error: {e}")
            return None
    
    def encode_batch(self, texts: List[str]) -> Optional[np.ndarray]:
        if self.model is None:
            return None
        
        try:
            return self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        except Exception as e:
            print(f"Batch encoding error: {e}")
            return None
    
    def compute_similarity(self, text1: str, text2: str) -> float:
        if self.model is None:
            return self._fallback_similarity(text1, text2)
        
        embedding1 = self.encode(text1)
        embedding2 = self.encode(text2)
        
        if embedding1 is None or embedding2 is None:
            return self._fallback_similarity(text1, text2)
        
        similarity = util.cos_sim(embedding1, embedding2)[0][0].item()
        return max(0.0, min(1.0, similarity))
    
    def compute_similarity_with_embeddings(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        if embedding1 is None or embedding2 is None:
            return 0.0
        
        similarity = util.cos_sim(embedding1, embedding2)[0][0].item()
        return max(0.0, min(1.0, similarity))
    
    def _fallback_similarity(self, text1: str, text2: str) -> float:
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        jaccard = len(intersection) / len(union)
        
        common_words = intersection
        score_boost = 0.0
        important_words = ['算法', '加密', '量子', '安全', '密码', '系统', '技术']
        for word in common_words:
            if any(imp in word for imp in important_words):
                score_boost += 0.05
        
        return min(jaccard + score_boost, 1.0)
    
    def find_similar_notes(
        self,
        query_text: str,
        query_entities: List[str],
        existing_notes: List[Dict],
        top_k: int = 5,
        similarity_threshold: float = 0.3
    ) -> List[SimilarityResult]:
        if not existing_notes:
            return []
        
        results = []
        
        if self.model is not None:
            query_embedding = self.encode(query_text)
            
            note_texts = [f"{note['title']}. {note['content']}" for note in existing_notes]
            note_embeddings = []
            
            for note in existing_notes:
                if note.get('embedding') is not None:
                    note_embeddings.append(np.array(note['embedding']))
                else:
                    note_text = f"{note['title']}. {note['content']}"
                    emb = self.encode(note_text)
                    note_embeddings.append(emb)
            
            if query_embedding is not None:
                for i, (note, note_emb) in enumerate(zip(existing_notes, note_embeddings)):
                    if note_emb is not None:
                        sem_similarity = self.compute_similarity_with_embeddings(query_embedding, note_emb)
                    else:
                        sem_similarity = self._fallback_similarity(query_text, f"{note['title']}. {note['content']}")
                    
                    common_ents = self._find_common_entities(query_entities, note.get('entities', []))
                    entity_score = len(common_ents) * 0.15
                    
                    final_score = sem_similarity * 0.6 + entity_score
                    
                    if final_score >= similarity_threshold:
                        match_reason = self._generate_match_reason(sem_similarity, common_ents)
                        results.append(SimilarityResult(
                            note_id=note['id'],
                            title=note['title'],
                            content=note['content'],
                            similarity_score=final_score,
                            common_entities=common_ents,
                            match_reason=match_reason
                        ))
        else:
            for note in existing_notes:
                note_text = f"{note['title']}. {note['content']}"
                sem_similarity = self._fallback_similarity(query_text, note_text)
                
                common_ents = self._find_common_entities(query_entities, note.get('entities', []))
                entity_score = len(common_ents) * 0.15
                
                final_score = sem_similarity * 0.6 + entity_score
                
                if final_score >= similarity_threshold:
                    match_reason = self._generate_match_reason(sem_similarity, common_ents)
                    results.append(SimilarityResult(
                        note_id=note['id'],
                        title=note['title'],
                        content=note['content'],
                        similarity_score=final_score,
                        common_entities=common_ents,
                        match_reason=match_reason
                    ))
        
        results.sort(key=lambda x: x.similarity_score, reverse=True)
        return results[:top_k]
    
    def _find_common_entities(self, entities1: List[str], entities2: List[str]) -> List[str]:
        norm1 = {e.lower().strip() for e in entities1}
        norm2 = {e.lower().strip() for e in entities2}
        
        common = norm1.intersection(norm2)
        
        original_entities = []
        for e1 in entities1:
            if e1.lower().strip() in common:
                original_entities.append(e1)
        
        return original_entities
    
    def _generate_match_reason(self, sem_score: float, common_ents: List[str]) -> str:
        reasons = []
        
        if sem_score > 0.7:
            reasons.append("内容高度相关")
        elif sem_score > 0.5:
            reasons.append("内容较为相关")
        elif sem_score > 0.3:
            reasons.append("内容部分相关")
        
        if common_ents:
            if len(common_ents) == 1:
                reasons.append(f"共享实体: {common_ents[0]}")
            else:
                reasons.append(f"共享实体: {', '.join(common_ents[:3])}{'...' if len(common_ents) > 3 else ''}")
        
        return " | ".join(reasons) if reasons else "轻度关联"
    
    def calculate_entity_relevance(self, new_entities: List[str], existing_entities: List[str]) -> Dict[str, float]:
        relevance_scores = {}
        
        for new_ent in new_entities:
            max_similarity = 0.0
            related_ents = []
            
            for existing_ent in existing_entities:
                if self.model is not None:
                    sim = self.compute_similarity(new_ent, existing_ent)
                else:
                    sim = self._fallback_similarity(new_ent, existing_ent)
                
                if sim > max_similarity:
                    max_similarity = sim
                
                if sim > 0.5:
                    related_ents.append(existing_ent)
            
            relevance_scores[new_ent] = {
                'max_similarity': max_similarity,
                'related_entities': related_ents,
                'is_new_concept': max_similarity < 0.3
            }
        
        return relevance_scores
