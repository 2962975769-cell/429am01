#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
语义相似度模块 - 重构版
增加模型加载异常处理、回退机制、日志记录
"""

import re
import math
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass, field
from collections import defaultdict, Counter
from enum import Enum


try:
    from .config import get_config
    from .logger import get_logger, get_null_logger
    from .interfaces import SimilarityResultDTO
    HAS_DEPENDENCIES = True
except ImportError:
    HAS_DEPENDENCIES = False
    get_logger = get_null_logger


try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


try:
    from sentence_transformers import SentenceTransformer, util
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


class SimilarityState(Enum):
    UNINITIALIZED = "uninitialized"
    FULL = "full"
    FALLBACK = "fallback"
    FAILED = "failed"


@dataclass
class SimilarityResult:
    note_id: int
    title: str
    content: str
    similarity_score: float
    common_entities: List[str]
    match_reason: str


@dataclass
class EntityRelevance:
    entity: str
    max_similarity: float
    related_entities: List[str]
    is_new_concept: bool


class SemanticSimilarity:
    _instance: Optional['SemanticSimilarity'] = None
    
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self, model_name: Optional[str] = None):
        if self._initialized:
            return
        
        if HAS_DEPENDENCIES:
            self.config = get_config()
            self.model_name = model_name or self.config.semantic.transformer_model
            self.logger = get_logger("semantic_similarity")
        else:
            self.model_name = model_name or "all-MiniLM-L6-v2"
            self.logger = get_null_logger()
        
        self.model = None
        self.state = SimilarityState.UNINITIALIZED
        self._embedding_cache: Dict[str, Any] = {}
        self._init_similarity_data()
        
        if HAS_TRANSFORMERS and self.config.semantic.enable_semantic if HAS_DEPENDENCIES else True:
            self._try_load_model()
        else:
            self.logger.warning("Sentence-BERT未启用或未安装，使用降级模式")
            self.state = SimilarityState.FALLBACK
        
        self._initialized = True
    
    @classmethod
    def get_instance(cls, model_name: Optional[str] = None) -> 'SemanticSimilarity':
        return cls(model_name)
    
    @classmethod
    def reset_instance(cls):
        cls._instance = None
    
    def _init_similarity_data(self):
        self.important_keywords = [
            '算法', '加密', '量子', '安全', '密码', '系统', '技术',
            '计算', '网络', '数据', '信息', '协议', '密钥', '认证',
            '签名', '哈希', '对称', '非对称', '公钥', '私钥',
            'algorithm', 'encryption', 'quantum', 'security', 'crypto',
            'system', 'technology', 'network', 'data', 'information',
            'protocol', 'key', 'authentication', 'signature', 'hash',
            'symmetric', 'asymmetric', 'public key', 'private key'
        ]
        
        self.stop_words = set([
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to',
            'for', 'of', 'with', 'by', 'as', 'is', 'are', 'was', 'were',
            'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did',
            'will', 'would', 'could', 'should', 'may', 'might', 'must', 'can',
            'shall', 'it', 'this', 'that', 'these', 'those', 'i', 'you', 'he',
            'she', 'we', 'they', 'me', 'him', 'her', 'us', 'them', 'my', 'your',
            'his', 'its', 'our', 'their', 'what', 'which', 'who', 'whom', 'whose',
            'where', 'when', 'why', 'how', 'all', 'each', 'every', 'both', 'few',
            'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only',
            'own', 'same', 'so', 'than', 'too', 'very', 'just', 'also', 'now',
            '的', '是', '在', '了', '和', '与', '或', '但', '而', '也', '都',
            '就', '才', '还', '又', '很', '更', '最', '太', '非常', '比较', '相当',
            '这', '那', '这些', '那些', '我', '你', '他', '她', '它', '我们',
            '你们', '他们', '什么', '哪个', '谁', '哪里', '什么时候', '为什么',
            '怎么', '所有', '每个', '每一个', '两个', '一些', '这样', '那样',
            '没有', '不', '不是', '只有', '自己', '同样', '如此', '比', '太',
            '很', '刚刚', '也', '现在'
        ])
        
        self.chinese_pattern = re.compile(r'[\u4e00-\u9fa5]+')
        self.english_pattern = re.compile(r'\b[a-zA-Z][a-zA-Z0-9]*\b')
    
    def _try_load_model(self):
        try:
            self.logger.info(f"尝试加载Sentence-BERT模型: {self.model_name}")
            
            device = self.config.semantic.device if HAS_DEPENDENCIES else "cpu"
            
            self.model = SentenceTransformer(
                self.model_name,
                device=device
            )
            
            self.state = SimilarityState.FULL
            self.logger.info(f"Sentence-BERT模型加载成功: {self.model_name}")
            
        except Exception as e:
            self.logger.error(
                f"加载Sentence-BERT模型失败，切换到降级模式: {str(e)}", 
                exc_info=True
            )
            self.model = None
            self.state = SimilarityState.FALLBACK
    
    def is_available(self) -> bool:
        return self.state in [SimilarityState.FULL, SimilarityState.FALLBACK]
    
    def is_full_mode(self) -> bool:
        return self.state == SimilarityState.FULL
    
    def encode(self, text: str) -> Optional[Any]:
        if not text or not text.strip():
            return None
        
        if self.state == SimilarityState.FULL and self.model is not None:
            try:
                text_key = text.strip()
                if (HAS_DEPENDENCIES and self.config.semantic.cache_embeddings 
                    and text_key in self._embedding_cache):
                    return self._embedding_cache[text_key]
                
                if HAS_NUMPY:
                    embedding = self.model.encode(text, convert_to_numpy=True)
                else:
                    embedding = self.model.encode(text, convert_to_numpy=False)
                
                if HAS_DEPENDENCIES and self.config.semantic.cache_embeddings:
                    self._embedding_cache[text_key] = embedding
                
                return embedding
                
            except Exception as e:
                self.logger.warning(f"文本编码失败，返回None: {str(e)}")
                return None
        
        return None
    
    def encode_batch(self, texts: List[str]) -> Optional[List[Any]]:
        if not texts:
            return None
        
        if self.state == SimilarityState.FULL and self.model is not None:
            try:
                if HAS_NUMPY:
                    embeddings = self.model.encode(
                        texts, 
                        convert_to_numpy=True,
                        show_progress_bar=False
                    )
                    return [emb for emb in embeddings]
                else:
                    embeddings = self.model.encode(
                        texts, 
                        convert_to_numpy=False,
                        show_progress_bar=False
                    )
                    return embeddings
                    
            except Exception as e:
                self.logger.warning(f"批量编码失败，尝试单个编码: {str(e)}")
                
                results = []
                for text in texts:
                    results.append(self.encode(text))
                return results
        
        return None
    
    def compute_similarity(self, text1: str, text2: str) -> float:
        if not text1 or not text2:
            return 0.0
        
        if self.state == SimilarityState.FULL and self.model is not None:
            try:
                embedding1 = self.encode(text1)
                embedding2 = self.encode(text2)
                
                if embedding1 is not None and embedding2 is not None:
                    if HAS_TRANSFORMERS:
                        similarity = util.cos_sim(embedding1, embedding2)[0][0].item()
                    elif HAS_NUMPY:
                        similarity = np.dot(embedding1, embedding2) / (
                            np.linalg.norm(embedding1) * np.linalg.norm(embedding2)
                        )
                    else:
                        return self._fallback_similarity(text1, text2)
                    
                    return max(0.0, min(1.0, float(similarity)))
                    
            except Exception as e:
                self.logger.debug(f"语义相似度计算失败，使用降级模式: {str(e)}")
        
        return self._fallback_similarity(text1, text2)
    
    def compute_similarity_with_embeddings(self, embedding1: Any, embedding2: Any) -> float:
        if embedding1 is None or embedding2 is None:
            return 0.0
        
        try:
            if HAS_TRANSFORMERS:
                similarity = util.cos_sim(embedding1, embedding2)[0][0].item()
            elif HAS_NUMPY:
                similarity = np.dot(embedding1, embedding2) / (
                    np.linalg.norm(embedding1) * np.linalg.norm(embedding2)
                )
            else:
                return 0.0
            
            return max(0.0, min(1.0, float(similarity)))
            
        except Exception as e:
            self.logger.debug(f"嵌入相似度计算失败: {str(e)}")
            return 0.0
    
    def _fallback_similarity(self, text1: str, text2: str) -> float:
        try:
            if not text1 or not text2:
                return 0.0
            
            words1 = self._tokenize(text1)
            words2 = self._tokenize(text2)
            
            if not words1 or not words2:
                return 0.0
            
            counter1 = Counter(words1)
            counter2 = Counter(words2)
            
            all_words = set(counter1.keys()).union(set(counter2.keys()))
            
            dot_product = sum(counter1.get(word, 0) * counter2.get(word, 0) for word in all_words)
            magnitude1 = math.sqrt(sum(counter1.get(word, 0) ** 2 for word in all_words))
            magnitude2 = math.sqrt(sum(counter2.get(word, 0) ** 2 for word in all_words))
            
            if magnitude1 == 0 or magnitude2 == 0:
                return 0.0
            
            cosine_sim = dot_product / (magnitude1 * magnitude2)
            
            score_boost = self._calculate_keyword_boost(words1, words2)
            
            return min(cosine_sim * 0.8 + score_boost * 0.2, 1.0)
            
        except Exception as e:
            self.logger.debug(f"降级相似度计算失败: {str(e)}")
            return 0.0
    
    def _tokenize(self, text: str) -> List[str]:
        if not text:
            return []
        
        tokens = []
        
        try:
            chinese_matches = self.chinese_pattern.findall(text)
            for match in chinese_matches:
                if len(match) >= 2:
                    for i in range(len(match) - 1):
                        tokens.append(match[i:i+2])
                
                if len(match) >= 2:
                    tokens.append(match)
            
            english_matches = self.english_pattern.findall(text.lower())
            for match in english_matches:
                if match not in self.stop_words and len(match) > 1:
                    tokens.append(match)
                    
        except Exception as e:
            self.logger.debug(f"分词失败: {str(e)}")
        
        return tokens
    
    def _calculate_keyword_boost(self, words1: List[str], words2: List[str]) -> float:
        try:
            set1 = set(words1)
            set2 = set(words2)
            
            common_words = set1.intersection(set2)
            
            boost = 0.0
            for word in common_words:
                for keyword in self.important_keywords:
                    if keyword in word or word in keyword:
                        boost += 0.05
                        break
            
            return min(boost, 0.5)
            
        except Exception as e:
            self.logger.debug(f"关键词增强计算失败: {str(e)}")
            return 0.0
    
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
        
        if not query_text and not query_entities:
            return []
        
        try:
            results = []
            query_entities_lower = {e.lower().strip() for e in query_entities}
            
            if self.state == SimilarityState.FULL and self.model is not None:
                query_embedding = self.encode(query_text)
                
                for note in existing_notes:
                    try:
                        note_text = f"{note.get('title', '')}. {note.get('content', '')}"
                        
                        note_embedding = None
                        if note.get('embedding') is not None:
                            if HAS_NUMPY:
                                note_embedding = np.array(note['embedding'])
                            else:
                                note_embedding = note['embedding']
                        
                        if note_embedding is None:
                            note_embedding = self.encode(note_text)
                        
                        if query_embedding is not None and note_embedding is not None:
                            sem_similarity = self.compute_similarity_with_embeddings(
                                query_embedding, note_embedding
                            )
                        else:
                            sem_similarity = self._fallback_similarity(query_text, note_text)
                        
                        common_ents = self._find_common_entities(
                            query_entities, note.get('entities', [])
                        )
                        entity_score = len(common_ents) * 0.15
                        
                        final_score = sem_similarity * 0.6 + entity_score
                        
                        if final_score >= similarity_threshold:
                            match_reason = self._generate_match_reason(sem_similarity, common_ents)
                            results.append(SimilarityResult(
                                note_id=note['id'],
                                title=note.get('title', ''),
                                content=note.get('content', ''),
                                similarity_score=final_score,
                                common_entities=common_ents,
                                match_reason=match_reason
                            ))
                            
                    except Exception as e:
                        self.logger.debug(f"处理笔记时出错: {str(e)}")
                        continue
            else:
                for note in existing_notes:
                    try:
                        note_text = f"{note.get('title', '')}. {note.get('content', '')}"
                        sem_similarity = self._fallback_similarity(query_text, note_text)
                        
                        common_ents = self._find_common_entities(
                            query_entities, note.get('entities', [])
                        )
                        entity_score = len(common_ents) * 0.15
                        
                        final_score = sem_similarity * 0.6 + entity_score
                        
                        if final_score >= similarity_threshold:
                            match_reason = self._generate_match_reason(sem_similarity, common_ents)
                            results.append(SimilarityResult(
                                note_id=note['id'],
                                title=note.get('title', ''),
                                content=note.get('content', ''),
                                similarity_score=final_score,
                                common_entities=common_ents,
                                match_reason=match_reason
                            ))
                            
                    except Exception as e:
                        self.logger.debug(f"处理笔记时出错: {str(e)}")
                        continue
            
            results.sort(key=lambda x: x.similarity_score, reverse=True)
            
            self.logger.info(
                f"找到 {len(results)} 条相似笔记 (top_k={top_k}, 阈值={similarity_threshold})"
            )
            
            return results[:top_k]
            
        except Exception as e:
            self.logger.error(f"查找相似笔记失败: {str(e)}", exc_info=True)
            return []
    
    def _find_common_entities(self, entities1: List[str], entities2: List[str]) -> List[str]:
        try:
            norm1 = {e.lower().strip() for e in entities1}
            norm2 = {e.lower().strip() for e in entities2}
            
            common = norm1.intersection(norm2)
            
            original_entities = []
            for e1 in entities1:
                if e1.lower().strip() in common:
                    original_entities.append(e1)
            
            return original_entities
            
        except Exception as e:
            self.logger.debug(f"查找公共实体失败: {str(e)}")
            return []
    
    def _generate_match_reason(self, sem_score: float, common_ents: List[str]) -> str:
        try:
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
                    reasons.append(
                        f"共享实体: {', '.join(common_ents[:3])}"
                        f"{'...' if len(common_ents) > 3 else ''}"
                    )
            
            return " | ".join(reasons) if reasons else "轻度关联"
            
        except Exception as e:
            self.logger.debug(f"生成匹配原因失败: {str(e)}")
            return "轻度关联"
    
    def calculate_entity_relevance(
        self, 
        new_entities: List[str], 
        existing_entities: List[str]
    ) -> Dict[str, EntityRelevance]:
        try:
            relevance_scores = {}
            
            for new_ent in new_entities:
                max_similarity = 0.0
                related_ents = []
                
                for existing_ent in existing_entities:
                    if self.state == SimilarityState.FULL and self.model is not None:
                        sim = self.compute_similarity(new_ent, existing_ent)
                    else:
                        sim = self._fallback_similarity(new_ent, existing_ent)
                    
                    if sim > max_similarity:
                        max_similarity = sim
                    
                    if sim > 0.5:
                        related_ents.append(existing_ent)
                
                relevance_scores[new_ent] = EntityRelevance(
                    entity=new_ent,
                    max_similarity=max_similarity,
                    related_entities=related_ents,
                    is_new_concept=max_similarity < 0.3
                )
            
            return relevance_scores
            
        except Exception as e:
            self.logger.error(f"计算实体相关性失败: {str(e)}", exc_info=True)
            return {}
    
    def get_state(self) -> SimilarityState:
        return self.state
    
    def get_statistics(self) -> Dict:
        return {
            'state': self.state.value,
            'model_name': self.model_name,
            'is_full_mode': self.is_full_mode(),
            'is_available': self.is_available(),
            'cache_size': len(self._embedding_cache)
        }
    
    def clear_cache(self):
        try:
            self._embedding_cache.clear()
            self.logger.info("嵌入缓存已清除")
        except Exception as e:
            self.logger.error(f"清除缓存失败: {str(e)}")
