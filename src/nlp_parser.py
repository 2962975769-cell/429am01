#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NLP解析模块 - 重构版
增加异常处理、降级策略、日志记录
"""

import re
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from collections import defaultdict
from enum import Enum


try:
    from .config import get_config
    from .logger import get_logger, get_null_logger
    from .interfaces import (
        ExtractedEntityDTO, ExtractedRelationDTO,
        AbstractNLPParser
    )
    HAS_DEPENDENCIES = True
except ImportError:
    HAS_DEPENDENCIES = False
    get_logger = get_null_logger


try:
    import spacy
    from spacy.cli import download as spacy_download
    HAS_SPACY = True
except ImportError:
    HAS_SPACY = False


class ParserState(Enum):
    UNINITIALIZED = "uninitialized"
    FULL = "full"
    FALLBACK = "fallback"
    FAILED = "failed"


@dataclass
class ExtractedEntity:
    text: str
    label: str
    start_char: int
    end_char: int
    confidence: float = 1.0


@dataclass
class ExtractedRelation:
    subject: str
    predicate: str
    object_: str
    confidence: float


class NLPParser:
    _instance: Optional['NLPParser'] = None
    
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
            self.model_name = model_name or self.config.nlp.spacy_model
            self.logger = get_logger("nlp_parser")
        else:
            self.model_name = model_name or "en_core_web_sm"
            self.logger = get_null_logger()
        
        self.nlp = None
        self.state = ParserState.UNINITIALIZED
        self._init_relation_patterns()
        
        self._try_load_model()
        
        self._initialized = True
    
    @classmethod
    def get_instance(cls, model_name: Optional[str] = None) -> 'NLPParser':
        return cls(model_name)
    
    @classmethod
    def reset_instance(cls):
        cls._instance = None
    
    def _init_relation_patterns(self):
        self.relation_keywords = {
            "影响": ["影响", "impact", "affect", "influence", "effect", "作用于", "作用"],
            "关联": ["关联", "related", "associate", "connect", "link", "相关", "联系"],
            "包含": ["包含", "include", "contain", "consist", "包括", "涵盖"],
            "属于": ["属于", "belong", "is a", "type of", "是", "为"],
            "使用": ["使用", "use", "utilize", "employ", "apply", "采用", "利用"],
            "实现": ["实现", "implement", "realize", "achieve", "达成"],
            "改进": ["改进", "improve", "enhance", "optimize", "优化", "提升"],
            "威胁": ["威胁", "threaten", "endanger", "risk", "危及", "危害"],
            "保护": ["保护", "protect", "secure", "defend", "保障", "防护"],
            "基于": ["基于", "based on", "depend on", "rely on", "根据", "依托"],
            "用于": ["用于", "used for", "for", "purpose of", "用来", "适用于"],
            "相关": ["相关", "relevant", "connected", "tied to", "有关"],
            "攻击": ["攻击", "attack", "破解", "break", "crack"],
            "抵御": ["抵御", "resist", "defend against", "对抗", "应对"],
            "依赖": ["依赖", "depend", "rely", "依靠"],
            "导致": ["导致", "cause", "lead to", "result in", "引发"]
        }
        
        self.domain_entities = {
            "量子计算": [
                "量子纠缠", "量子比特", "量子算法", "量子门", "量子叠加", 
                "量子测量", "量子计算机", "量子力学", "量子态", "量子并行性",
                "quantum entanglement", "qubit", "quantum computing"
            ],
            "密码学": [
                "Shor算法", "后量子密码学", "RSA加密", "椭圆曲线", "哈希函数", 
                "数字签名", "对称加密", "非对称加密", "公钥密码", "私钥密码",
                "post-quantum cryptography", "PQC", "RSA", "elliptic curve"
            ],
            "安全": [
                "加密安全", "网络安全", "信息安全", "数据安全", "隐私保护",
                " cybersecurity", "information security", "data security"
            ],
            "算法": [
                "质因数分解", "离散对数", "量子傅里叶变换", "Grover算法",
                "factoring", "discrete logarithm", "quantum Fourier transform"
            ]
        }
        
        self.domain_keywords = defaultdict(list)
        for domain, entities in self.domain_entities.items():
            for entity in entities:
                self.domain_keywords[entity].append(domain)
        
        self.stop_words = {
            'it', 'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 
            'we', 'they', 'me', 'him', 'her', 'us', 'them', 'my', 'your', 'his',
            'its', 'our', 'their', 'a', 'an', 'the', 'and', 'or', 'but', 'in',
            'on', 'at', 'to', 'for', 'of', 'with', 'by', 'as', 'is', 'are',
            'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do',
            'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might',
            'must', 'can', 'shall', '什么', '的', '是', '在', '了', '和', '与',
            '或', '但', '而', '也', '都', '就', '才', '还', '又', '很', '更',
            '最', '太', '非常', '比较', '相当', '这', '那', '这些', '那些',
            '我', '你', '他', '她', '它', '我们', '你们', '他们'
        }
    
    def _try_load_model(self):
        if not HAS_SPACY:
            self.logger.warning("spaCy未安装，使用降级模式")
            self.state = ParserState.FALLBACK
            return
        
        try:
            self.logger.info(f"尝试加载spaCy模型: {self.model_name}")
            self.nlp = spacy.load(self.model_name)
            self.state = ParserState.FULL
            self.logger.info(f"spaCy模型加载成功: {self.model_name}")
            
        except OSError as e:
            self.logger.warning(f"模型 {self.model_name} 未找到，尝试自动下载: {str(e)}")
            
            try:
                self.logger.info(f"正在下载spaCy模型: {self.model_name}...")
                spacy_download(self.model_name)
                self.nlp = spacy.load(self.model_name)
                self.state = ParserState.FULL
                self.logger.info(f"模型下载并加载成功: {self.model_name}")
                
            except Exception as download_err:
                self.logger.error(
                    f"模型下载失败，切换到降级模式: {str(download_err)}", 
                    exc_info=True
                )
                self.state = ParserState.FALLBACK
        
        except Exception as e:
            self.logger.error(
                f"加载spaCy模型时发生未知错误，切换到降级模式: {str(e)}", 
                exc_info=True
            )
            self.state = ParserState.FALLBACK
    
    def is_available(self) -> bool:
        return self.state in [ParserState.FULL, ParserState.FALLBACK]
    
    def is_full_mode(self) -> bool:
        return self.state == ParserState.FULL
    
    def extract_entities(self, text: str) -> List[ExtractedEntity]:
        if not text or not text.strip():
            self.logger.debug("空文本，返回空实体列表")
            return []
        
        try:
            if self.state == ParserState.FULL and self.nlp:
                return self._extract_entities_full(text)
            else:
                return self._extract_entities_fallback(text)
                
        except Exception as e:
            self.logger.error(f"实体提取失败，使用降级模式: {str(e)}", exc_info=True)
            try:
                return self._extract_entities_fallback(text)
            except:
                return []
    
    def _extract_entities_full(self, text: str) -> List[ExtractedEntity]:
        entities = []
        
        try:
            doc = self.nlp(text)
            
            for ent in doc.ents:
                if ent.text.strip() and len(ent.text.strip()) > 1:
                    entities.append(ExtractedEntity(
                        text=ent.text.strip(),
                        label=ent.label_,
                        start_char=ent.start_char,
                        end_char=ent.end_char,
                        confidence=0.95
                    ))
            
            noun_chunks = self._extract_noun_chunks_full(doc)
            for chunk in noun_chunks:
                if not any(e.text.lower() == chunk.text.lower() for e in entities):
                    entities.append(chunk)
                    
        except Exception as e:
            self.logger.warning(f"spaCy实体提取失败: {str(e)}")
        
        domain_ents = self._extract_domain_entities(text)
        for ent_text, domain in domain_ents.items():
            if not any(e.text.lower() == ent_text.lower() for e in entities):
                entities.append(ExtractedEntity(
                    text=ent_text,
                    label=f"DOMAIN_{domain.upper()}",
                    start_char=max(0, text.lower().find(ent_text.lower())),
                    end_char=max(0, text.lower().find(ent_text.lower())) + len(ent_text),
                    confidence=0.9
                ))
        
        return self._deduplicate_entities(entities)
    
    def _extract_noun_chunks_full(self, doc) -> List[ExtractedEntity]:
        chunks = []
        try:
            for chunk in doc.noun_chunks:
                chunk_text = chunk.text.strip()
                if (len(chunk_text.split()) > 1 or 
                    chunk.root.pos_ in ['NOUN', 'PROPN']):
                    if chunk_text.lower() not in self.stop_words:
                        chunks.append(ExtractedEntity(
                            text=chunk_text,
                            label="NOUN_PHRASE",
                            start_char=chunk.start_char,
                            end_char=chunk.end_char,
                            confidence=0.7
                        ))
        except Exception as e:
            self.logger.debug(f"名词短语提取失败: {str(e)}")
        
        return chunks
    
    def _extract_entities_fallback(self, text: str) -> List[ExtractedEntity]:
        entities = []
        
        domain_ents = self._extract_domain_entities(text)
        for ent_text, domain in domain_ents.items():
            entities.append(ExtractedEntity(
                text=ent_text,
                label=f"DOMAIN_{domain.upper()}",
                start_char=max(0, text.lower().find(ent_text.lower())),
                end_char=max(0, text.lower().find(ent_text.lower())) + len(ent_text),
                confidence=0.85
            ))
        
        try:
            chinese_pattern = r'[\u4e00-\u9fa5]{2,}'
            chinese_matches = re.finditer(chinese_pattern, text)
            for match in chinese_matches:
                word = match.group()
                if (word.lower() not in self.stop_words and 
                    not any(e.text == word for e in entities)):
                    entities.append(ExtractedEntity(
                        text=word,
                        label="CHINESE_PHRASE",
                        start_char=match.start(),
                        end_char=match.end(),
                        confidence=0.5
                    ))
        except Exception as e:
            self.logger.debug(f"中文短语提取失败: {str(e)}")
        
        try:
            english_pattern = r'\b[A-Z][a-zA-Z]+(?:[-\'’][A-Za-z]+)*\b'
            english_matches = re.finditer(english_pattern, text)
            for match in english_matches:
                word = match.group()
                if (word.lower() not in self.stop_words and 
                    len(word) > 2 and
                    not any(e.text.lower() == word.lower() for e in entities)):
                    entities.append(ExtractedEntity(
                        text=word,
                        label="ENGLISH_PHRASE",
                        start_char=match.start(),
                        end_char=match.end(),
                        confidence=0.5
                    ))
        except Exception as e:
            self.logger.debug(f"英文短语提取失败: {str(e)}")
        
        return self._deduplicate_entities(entities)
    
    def _extract_domain_entities(self, text: str) -> Dict[str, str]:
        found_entities = {}
        try:
            text_lower = text.lower()
            
            sorted_entities = sorted(
                self.domain_keywords.items(),
                key=lambda x: len(x[0]),
                reverse=True
            )
            
            for entity_text, domains in sorted_entities:
                entity_lower = entity_text.lower()
                if entity_lower in text_lower:
                    if entity_text not in found_entities:
                        found_entities[entity_text] = domains[0] if domains else "UNKNOWN"
                        
        except Exception as e:
            self.logger.warning(f"领域实体提取失败: {str(e)}")
        
        return found_entities
    
    def _deduplicate_entities(self, entities: List[ExtractedEntity]) -> List[ExtractedEntity]:
        if not entities:
            return []
        
        seen = {}
        unique_entities = []
        
        for entity in entities:
            normalized = entity.text.lower().strip()
            if normalized and len(normalized) > 1:
                if normalized not in seen:
                    seen[normalized] = entity
                    unique_entities.append(entity)
                else:
                    existing = seen[normalized]
                    if entity.confidence > existing.confidence:
                        idx = unique_entities.index(existing)
                        unique_entities[idx] = entity
                        seen[normalized] = entity
        
        return unique_entities
    
    def extract_relations(self, text: str, entities: List[ExtractedEntity]) -> List[ExtractedRelation]:
        if not text or not text.strip():
            return []
        
        if not entities or len(entities) < 2:
            return []
        
        try:
            relations = []
            
            if self.state == ParserState.FULL and self.nlp:
                try:
                    relations.extend(self._extract_relations_dependency(text, entities))
                except Exception as e:
                    self.logger.warning(f"依存关系提取失败: {str(e)}")
            
            relations.extend(self._extract_relations_keywords(text, entities))
            
            return self._deduplicate_relations(relations)
            
        except Exception as e:
            self.logger.error(f"关系提取失败: {str(e)}", exc_info=True)
            return []
    
    def _extract_relations_dependency(self, text: str, entities: List[ExtractedEntity]) -> List[ExtractedRelation]:
        relations = []
        
        try:
            doc = self.nlp(text)
            entity_texts = [e.text for e in entities]
            
            for token in doc:
                if token.dep_ in ['nsubj', 'nsubjpass', 'agent']:
                    subject = self._get_full_entity(token, entity_texts)
                    if subject:
                        verb = token.head
                        if verb.pos_ in ['VERB', 'AUX']:
                            for child in verb.children:
                                if child.dep_ in ['dobj', 'pobj', 'attr', 'prep', 'xcomp']:
                                    object_ = self._get_full_entity(child, entity_texts)
                                    if object_ and subject.lower() != object_.lower():
                                        confidence = self._calculate_confidence(verb, doc)
                                        predicate = verb.lemma_ if verb.lemma_ != '-PRON-' else verb.text
                                        
                                        relations.append(ExtractedRelation(
                                            subject=subject,
                                            predicate=predicate,
                                            object_=object_,
                                            confidence=confidence
                                        ))
                                        
        except Exception as e:
            self.logger.debug(f"依存分析失败: {str(e)}")
        
        return relations
    
    def _get_full_entity(self, token, entity_texts: List[str]) -> Optional[str]:
        try:
            token_text = token.text
            
            for entity in entity_texts:
                if (token_text.lower() in entity.lower() or 
                    entity.lower() in token_text.lower()):
                    return entity
            
            if token.pos_ in ['NOUN', 'PROPN']:
                return token_text
            
            return None
            
        except Exception as e:
            self.logger.debug(f"实体匹配失败: {str(e)}")
            return None
    
    def _calculate_confidence(self, verb, doc) -> float:
        try:
            base_confidence = 0.7
            
            if verb.pos_ == 'VERB':
                base_confidence += 0.1
            
            for child in verb.children:
                if child.dep_ in ['advmod', 'aux', 'neg']:
                    base_confidence += 0.03
            
            return min(base_confidence, 0.95)
            
        except Exception as e:
            self.logger.debug(f"置信度计算失败: {str(e)}")
            return 0.5
    
    def _extract_relations_keywords(self, text: str, entities: List[ExtractedEntity]) -> List[ExtractedRelation]:
        relations = []
        
        try:
            entity_texts = [e.text for e in entities]
            
            if len(entity_texts) < 2:
                return relations
            
            text_lower = text.lower()
            
            entity_positions = []
            for entity in entity_texts:
                pos = text_lower.find(entity.lower())
                if pos != -1:
                    entity_positions.append({
                        'text': entity,
                        'start': pos,
                        'end': pos + len(entity)
                    })
            
            entity_positions.sort(key=lambda x: x['start'])
            
            for rel_type, keywords in self.relation_keywords.items():
                for keyword in keywords:
                    keyword_lower = keyword.lower()
                    keyword_pos = text_lower.find(keyword_lower)
                    
                    if keyword_pos == -1:
                        continue
                    
                    keyword_end = keyword_pos + len(keyword_lower)
                    
                    before_entities = []
                    after_entities = []
                    
                    for ent in entity_positions:
                        if ent['end'] <= keyword_pos:
                            before_entities.append(ent)
                        elif ent['start'] >= keyword_end:
                            after_entities.append(ent)
                    
                    if before_entities and after_entities:
                        for subj in before_entities[-2:]:
                            for obj in after_entities[:2]:
                                if subj['text'].lower() != obj['text'].lower():
                                    confidence = 0.6 + min(len(keyword) * 0.015, 0.25)
                                    
                                    relations.append(ExtractedRelation(
                                        subject=subj['text'],
                                        predicate=rel_type,
                                        object_=obj['text'],
                                        confidence=min(confidence, 0.85)
                                    ))
                                    
        except Exception as e:
            self.logger.warning(f"关键词关系提取失败: {str(e)}")
        
        return relations
    
    def _deduplicate_relations(self, relations: List[ExtractedRelation]) -> List[ExtractedRelation]:
        if not relations:
            return []
        
        seen = {}
        unique_relations = []
        
        for rel in relations:
            key = (
                rel.subject.lower().strip(),
                rel.predicate.lower().strip(),
                rel.object_.lower().strip()
            )
            
            if key not in seen:
                seen[key] = rel
                unique_relations.append(rel)
            else:
                existing = seen[key]
                if rel.confidence > existing.confidence:
                    idx = unique_relations.index(existing)
                    unique_relations[idx] = rel
                    seen[key] = rel
        
        return unique_relations
    
    def parse_note(self, title: str, content: str) -> Tuple[List[ExtractedEntity], List[ExtractedRelation]]:
        try:
            full_text = f"{title}. {content}" if content else title
            
            entities = self.extract_entities(full_text)
            
            relations = []
            if len(entities) >= 2:
                relations = self.extract_relations(full_text, entities)
            
            self.logger.info(
                f"笔记解析完成: 提取 {len(entities)} 个实体, {len(relations)} 个关系 "
                f"(模式: {self.state.value})"
            )
            
            return entities, relations
            
        except Exception as e:
            self.logger.error(f"笔记解析失败: {str(e)}", exc_info=True)
            return [], []
    
    def get_entity_type(self, entity_text: str) -> str:
        try:
            text_lower = entity_text.lower()
            
            for domain, entities in self.domain_entities.items():
                for entity in entities:
                    if text_lower == entity.lower() or entity.lower() in text_lower:
                        return f"DOMAIN_{domain.upper()}"
            
            if self.state == ParserState.FULL and self.nlp:
                try:
                    doc = self.nlp(entity_text)
                    if doc.ents:
                        return doc.ents[0].label_
                except Exception as e:
                    self.logger.debug(f"spaCy实体类型检测失败: {str(e)}")
            
            return "NOUN_PHRASE"
            
        except Exception as e:
            self.logger.debug(f"实体类型获取失败: {str(e)}")
            return "UNKNOWN"
    
    def get_state(self) -> ParserState:
        return self.state
    
    def get_statistics(self) -> Dict:
        return {
            'state': self.state.value,
            'model_name': self.model_name,
            'is_full_mode': self.is_full_mode(),
            'is_available': self.is_available()
        }
