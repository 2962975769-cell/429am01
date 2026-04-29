import spacy
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from collections import defaultdict


@dataclass
class ExtractedEntity:
    text: str
    label: str
    start_char: int
    end_char: int


@dataclass
class ExtractedRelation:
    subject: str
    predicate: str
    object_: str
    confidence: float


class NLPParser:
    def __init__(self, model_name: str = "en_core_web_sm"):
        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            print(f"Model {model_name} not found. Downloading...")
            from spacy.cli import download
            download(model_name)
            self.nlp = spacy.load(model_name)
        
        self._init_relation_patterns()
    
    def _init_relation_patterns(self):
        self.relation_keywords = {
            "影响": ["影响", "impact", "affect", "influence", "effect"],
            "关联": ["关联", "related", "associate", "connect", "link"],
            "包含": ["包含", "include", "contain", "consist"],
            "属于": ["属于", "belong", "is a", "type of"],
            "使用": ["使用", "use", "utilize", "employ", "apply"],
            "实现": ["实现", "implement", "realize", "achieve"],
            "改进": ["改进", "improve", "enhance", "optimize"],
            "威胁": ["威胁", "threaten", "endanger", "risk"],
            "保护": ["保护", "protect", "secure", "defend"],
            "基于": ["基于", "based on", "depend on", "rely on"],
            "用于": ["用于", "used for", "for", "purpose of"],
            "相关": ["相关", "relevant", "connected", "tied to"]
        }
        
        self.domain_entities = {
            "量子计算": ["量子纠缠", "量子比特", "量子算法", "量子门", "量子叠加", "量子测量"],
            "密码学": ["Shor算法", "后量子密码学", "RSA加密", "椭圆曲线", "哈希函数", "数字签名"],
            "安全": ["加密安全", "网络安全", "信息安全", "数据安全", "隐私保护"]
        }
        
        self.domain_keywords = defaultdict(list)
        for domain, entities in self.domain_entities.items():
            for entity in entities:
                self.domain_keywords[entity].append(domain)
    
    def extract_entities(self, text: str) -> List[ExtractedEntity]:
        doc = self.nlp(text)
        entities = []
        
        for ent in doc.ents:
            entities.append(ExtractedEntity(
                text=ent.text,
                label=ent.label_,
                start_char=ent.start_char,
                end_char=ent.end_char
            ))
        
        noun_chunks = self._extract_noun_chunks(doc)
        for chunk in noun_chunks:
            if not any(e.text == chunk.text for e in entities):
                entities.append(ExtractedEntity(
                    text=chunk.text,
                    label="NOUN_CHUNK",
                    start_char=chunk.start_char,
                    end_char=chunk.end_char
                ))
        
        domain_ents = self._extract_domain_entities(text)
        for ent_text, domain in domain_ents.items():
            if not any(e.text.lower() == ent_text.lower() for e in entities):
                entities.append(ExtractedEntity(
                    text=ent_text,
                    label=f"DOMAIN_{domain.upper()}",
                    start_char=text.lower().find(ent_text.lower()),
                    end_char=text.lower().find(ent_text.lower()) + len(ent_text)
                ))
        
        return self._deduplicate_entities(entities)
    
    def _extract_noun_chunks(self, doc) -> List[ExtractedEntity]:
        chunks = []
        for chunk in doc.noun_chunks:
            if len(chunk.text.split()) > 1 or chunk.root.pos_ in ['NOUN', 'PROPN']:
                if not chunk.text.lower() in ['it', 'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'we', 'they']:
                    chunks.append(ExtractedEntity(
                        text=chunk.text,
                        label="NOUN_PHRASE",
                        start_char=chunk.start_char,
                        end_char=chunk.end_char
                    ))
        return chunks
    
    def _extract_domain_entities(self, text: str) -> Dict[str, str]:
        found_entities = {}
        text_lower = text.lower()
        
        for entity_text, domains in self.domain_keywords.items():
            if entity_text.lower() in text_lower:
                found_entities[entity_text] = domains[0] if domains else "UNKNOWN"
        
        return found_entities
    
    def _deduplicate_entities(self, entities: List[ExtractedEntity]) -> List[ExtractedEntity]:
        seen = set()
        unique_entities = []
        
        for entity in entities:
            normalized = entity.text.lower().strip()
            if normalized not in seen and len(normalized) > 1:
                seen.add(normalized)
                unique_entities.append(entity)
        
        return unique_entities
    
    def extract_relations(self, text: str, entities: List[ExtractedEntity]) -> List[ExtractedRelation]:
        relations = []
        doc = self.nlp(text)
        
        relations.extend(self._extract_relations_by_dependency(doc, entities))
        relations.extend(self._extract_relations_by_keywords(text, entities))
        
        return self._deduplicate_relations(relations)
    
    def _extract_relations_by_dependency(self, doc, entities: List[ExtractedEntity]) -> List[ExtractedRelation]:
        relations = []
        entity_texts = [e.text for e in entities]
        
        for token in doc:
            if token.dep_ in ['nsubj', 'nsubjpass']:
                subject = self._get_full_entity(token, entity_texts)
                if subject:
                    verb = token.head
                    if verb.pos_ == 'VERB':
                        for child in verb.children:
                            if child.dep_ in ['dobj', 'pobj', 'attr']:
                                object_ = self._get_full_entity(child, entity_texts)
                                if object_ and subject != object_:
                                    confidence = self._calculate_confidence(verb, doc)
                                    relations.append(ExtractedRelation(
                                        subject=subject,
                                        predicate=verb.lemma_,
                                        object_=object_,
                                        confidence=confidence
                                    ))
        
        return relations
    
    def _get_full_entity(self, token, entity_texts: List[str]) -> Optional[str]:
        token_text = token.text
        
        for entity in entity_texts:
            if token_text.lower() in entity.lower() or entity.lower() in token_text.lower():
                return entity
        
        if token.pos_ in ['NOUN', 'PROPN']:
            return token_text
        
        return None
    
    def _calculate_confidence(self, verb, doc) -> float:
        base_confidence = 0.7
        
        if verb.pos_ == 'VERB':
            base_confidence += 0.1
        
        for child in verb.children:
            if child.dep_ in ['advmod', 'aux']:
                base_confidence += 0.05
        
        return min(base_confidence, 1.0)
    
    def _extract_relations_by_keywords(self, text: str, entities: List[ExtractedEntity]) -> List[ExtractedRelation]:
        relations = []
        entity_texts = [e.text for e in entities]
        
        if len(entity_texts) < 2:
            return relations
        
        text_lower = text.lower()
        
        for rel_type, keywords in self.relation_keywords.items():
            for keyword in keywords:
                keyword_lower = keyword.lower()
                if keyword_lower in text_lower:
                    keyword_pos = text_lower.find(keyword_lower)
                    
                    before_entities = []
                    after_entities = []
                    
                    for entity in entity_texts:
                        entity_lower = entity.lower()
                        entity_pos = text_lower.find(entity_lower)
                        
                        if entity_pos != -1:
                            if entity_pos + len(entity_lower) <= keyword_pos:
                                before_entities.append(entity)
                            elif entity_pos >= keyword_pos:
                                after_entities.append(entity)
                    
                    if before_entities and after_entities:
                        for subj in before_entities:
                            for obj in after_entities:
                                if subj != obj:
                                    confidence = 0.6 + min(len(keyword) * 0.02, 0.2)
                                    relations.append(ExtractedRelation(
                                        subject=subj,
                                        predicate=rel_type,
                                        object_=obj,
                                        confidence=min(confidence, 1.0)
                                    ))
        
        return relations
    
    def _deduplicate_relations(self, relations: List[ExtractedRelation]) -> List[ExtractedRelation]:
        seen = set()
        unique_relations = []
        
        for rel in relations:
            key = (rel.subject.lower(), rel.predicate.lower(), rel.object_.lower())
            if key not in seen:
                seen.add(key)
                unique_relations.append(rel)
        
        return unique_relations
    
    def parse_note(self, title: str, content: str) -> Tuple[List[ExtractedEntity], List[ExtractedRelation]]:
        full_text = f"{title}. {content}"
        entities = self.extract_entities(full_text)
        relations = self.extract_relations(full_text, entities)
        
        return entities, relations
    
    def get_entity_type(self, entity_text: str) -> str:
        text_lower = entity_text.lower()
        for domain, entities in self.domain_entities.items():
            for entity in entities:
                if text_lower == entity.lower() or entity.lower() in text_lower:
                    return f"DOMAIN_{domain.upper()}"
        
        doc = self.nlp(entity_text)
        if doc.ents:
            return doc.ents[0].label_
        
        return "NOUN_PHRASE"
