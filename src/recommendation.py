from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from collections import defaultdict
import numpy as np

from .database import DatabaseManager, Note, Entity, Relation
from .knowledge_graph import KnowledgeGraph, NodeInfo
from .semantic_similarity import SemanticSimilarity, SimilarityResult
from .nlp_parser import NLPParser, ExtractedEntity, ExtractedRelation


@dataclass
class RecommendationResult:
    note_id: int
    title: str
    content_preview: str
    relevance_score: float
    match_type: str
    common_entities: List[str]
    connected_entities: List[str]
    recommendation_reason: str


@dataclass
class EntityRecommendation:
    entity_name: str
    entity_type: str
    relevance_score: float
    connection_strength: float
    is_weak_area: bool
    related_notes: List[int]
    suggestion: str


class IntelligentRecommender:
    def __init__(self, db_manager: DatabaseManager, semantic_sim: SemanticSimilarity, 
                 nlp_parser: NLPParser):
        self.db = db_manager
        self.semantic_sim = semantic_sim
        self.nlp_parser = nlp_parser
        self.kg = KnowledgeGraph()
        
        self._rebuild_knowledge_graph()
        
        self.domain_synonyms = {
            "量子纠缠": ["量子纠缠", "quantum entanglement", "纠缠态"],
            "Shor算法": ["Shor算法", "Shor's algorithm", "秀尔算法"],
            "后量子密码学": ["后量子密码学", "post-quantum cryptography", "PQC", "量子安全密码"],
            "加密安全": ["加密安全", "encryption security", "密码安全"],
            "RSA加密": ["RSA加密", "RSA algorithm", "RSA"],
            "量子计算": ["量子计算", "quantum computing", "量子计算机"]
        }
    
    def _rebuild_knowledge_graph(self):
        entities = self.db.get_all_entities()
        relations = self.db.get_all_relations()
        
        self.kg = KnowledgeGraph()
        self.kg.build_from_database(entities, relations)
    
    def add_note_to_graph(self, note: Note, extracted_entities: List[ExtractedEntity],
                          extracted_relations: List[ExtractedRelation]):
        for entity in extracted_entities:
            entity_type = self.nlp_parser.get_entity_type(entity.text)
            self.kg.add_entity(entity.text, entity_type, note_id=note.id)
            
            db_entity = self.db.get_entity(entity.text)
            if not db_entity:
                from datetime import datetime
                self.db.save_entity(Entity(
                    id=None,
                    name=entity.text,
                    entity_type=entity_type,
                    first_mentioned=datetime.now(),
                    note_count=1
                ))
        
        for relation in extracted_relations:
            from datetime import datetime
            self.kg.add_relation(
                relation.subject,
                relation.object_,
                relation.predicate,
                relation.confidence,
                note.id
            )
            
            self.db.save_relation(Relation(
                id=None,
                source_entity=relation.subject,
                target_entity=relation.object_,
                relation_type=relation.predicate,
                note_id=note.id,
                confidence=relation.confidence,
                created_at=datetime.now()
            ))
        
        self.kg._calculate_metrics()
    
    def recommend_related_notes(self, query_title: str, query_content: str,
                                 query_entities: List[str] = None,
                                 top_k: int = 5) -> List[RecommendationResult]:
        query_text = f"{query_title}. {query_content}"
        
        if query_entities is None:
            entities, _ = self.nlp_parser.parse_note(query_title, query_content)
            query_entities = [e.text for e in entities]
        
        all_notes = self.db.get_all_notes()
        if not all_notes:
            return []
        
        notes_data = [
            {
                'id': note.id,
                'title': note.title,
                'content': note.content,
                'entities': note.entities,
                'embedding': note.embedding
            }
            for note in all_notes
        ]
        
        similar_results = self.semantic_sim.find_similar_notes(
            query_text, query_entities, notes_data, top_k=top_k*2
        )
        
        enhanced_results = []
        for result in similar_results:
            graph_score = self._calculate_graph_relevance(
                query_entities, result.common_entities, result.note_id
            )
            
            final_score = result.similarity_score * 0.5 + graph_score * 0.5
            
            match_type = self._determine_match_type(result.similarity_score, graph_score)
            
            connected_entities = self._find_connected_entities(query_entities, result.note_id)
            
            reason = self._generate_recommendation_reason(
                result, graph_score, connected_entities, match_type
            )
            
            content_preview = result.content[:100] + "..." if len(result.content) > 100 else result.content
            
            enhanced_results.append(RecommendationResult(
                note_id=result.note_id,
                title=result.title,
                content_preview=content_preview,
                relevance_score=final_score,
                match_type=match_type,
                common_entities=result.common_entities,
                connected_entities=connected_entities,
                recommendation_reason=reason
            ))
        
        enhanced_results.sort(key=lambda x: x.relevance_score, reverse=True)
        return enhanced_results[:top_k]
    
    def _calculate_graph_relevance(self, query_entities: List[str], 
                                   common_entities: List[str], note_id: int) -> float:
        if not query_entities:
            return 0.0
        
        score = 0.0
        
        if common_entities:
            score += len(common_entities) * 0.15
        
        for query_ent in query_entities:
            if query_ent in self.kg.node_info:
                neighbors = list(self.kg.graph.neighbors(query_ent))
                
                for neighbor in neighbors:
                    edge_key = (query_ent, neighbor)
                    if edge_key in self.kg.edge_info:
                        for edge in self.kg.edge_info[edge_key]:
                            if edge.note_id == note_id:
                                score += edge.confidence * 0.2
                
                paths = []
                for common in common_entities:
                    if common in self.kg.graph:
                        path = self.kg.find_path(query_ent, common)
                        if path and len(path) <= 3:
                            paths.append(path)
                            score += 0.1 / len(path)
        
        return min(score, 1.0)
    
    def _determine_match_type(self, semantic_score: float, graph_score: float) -> str:
        total = semantic_score + graph_score
        
        if total > 1.2:
            return "强关联"
        elif total > 0.8:
            return "中等关联"
        elif total > 0.4:
            return "弱关联"
        else:
            return "潜在关联"
    
    def _find_connected_entities(self, query_entities: List[str], note_id: int) -> List[str]:
        connected = set()
        
        note = self.db.get_note(note_id)
        if not note:
            return []
        
        note_entities = set(note.entities)
        
        for query_ent in query_entities:
            if query_ent in self.kg.node_info:
                for note_ent in note_entities:
                    if note_ent in self.kg.graph:
                        path = self.kg.find_path(query_ent, note_ent)
                        if path and len(path) <= 3:
                            connected.add(note_ent)
        
        return list(connected)
    
    def _generate_recommendation_reason(self, sim_result: SimilarityResult,
                                        graph_score: float, connected_entities: List[str],
                                        match_type: str) -> str:
        reasons = []
        
        reasons.append(f"匹配类型: {match_type}")
        
        if sim_result.common_entities:
            reasons.append(f"共享实体: {', '.join(sim_result.common_entities[:3])}")
        
        if connected_entities:
            reasons.append(f"知识图谱关联: {', '.join(connected_entities[:3])}")
        
        if "高度相关" in sim_result.match_reason or "较为相关" in sim_result.match_reason:
            reasons.append("内容语义相似")
        
        return " | ".join(reasons)
    
    def recommend_related_entities(self, query_entities: List[str],
                                   top_k: int = 10) -> List[EntityRecommendation]:
        recommendations = []
        
        for query_ent in query_entities:
            query_normalized = self._normalize_entity(query_ent)
            
            if query_normalized in self.kg.node_info:
                neighbors = list(self.kg.graph.neighbors(query_normalized))
                
                for neighbor in neighbors:
                    if neighbor in self.kg.node_info:
                        ni = self.kg.node_info[neighbor]
                        
                        edge_key = (query_normalized, neighbor)
                        connection_strength = 0.0
                        if edge_key in self.kg.edge_info:
                            confidences = [e.confidence for e in self.kg.edge_info[edge_key]]
                            connection_strength = max(confidences) if confidences else 0.5
                        
                        relevance_score = (
                            connection_strength * 0.4 +
                            ni.knowledge_density * 0.3 +
                            (1.0 if ni.is_weak_area else 0.5) * 0.3
                        )
                        
                        suggestion = self._generate_entity_suggestion(ni, query_ent)
                        
                        recommendations.append(EntityRecommendation(
                            entity_name=neighbor,
                            entity_type=ni.entity_type,
                            relevance_score=relevance_score,
                            connection_strength=connection_strength,
                            is_weak_area=ni.is_weak_area,
                            related_notes=ni.related_notes,
                            suggestion=suggestion
                        ))
                
                for other_entity in self.kg.node_info.keys():
                    if other_entity != query_normalized and other_entity not in neighbors:
                        path = self.kg.find_path(query_normalized, other_entity)
                        if path and len(path) <= 3:
                            ni = self.kg.node_info[other_entity]
                            
                            path_score = 1.0 / len(path)
                            relevance_score = path_score * 0.5 + ni.knowledge_density * 0.5
                            
                            if relevance_score > 0.3:
                                suggestion = self._generate_entity_suggestion(ni, query_ent, path)
                                
                                recommendations.append(EntityRecommendation(
                                    entity_name=other_entity,
                                    entity_type=ni.entity_type,
                                    relevance_score=relevance_score,
                                    connection_strength=path_score,
                                    is_weak_area=ni.is_weak_area,
                                    related_notes=ni.related_notes,
                                    suggestion=suggestion
                                ))
        
        seen = set()
        unique_recommendations = []
        for rec in recommendations:
            if rec.entity_name not in seen:
                seen.add(rec.entity_name)
                unique_recommendations.append(rec)
        
        unique_recommendations.sort(key=lambda x: (x.relevance_score, x.is_weak_area), reverse=True)
        return unique_recommendations[:top_k]
    
    def _normalize_entity(self, entity_name: str) -> str:
        name_lower = entity_name.lower()
        
        for canonical, synonyms in self.domain_synonyms.items():
            if name_lower in [s.lower() for s in synonyms]:
                return canonical
        
        return entity_name
    
    def _generate_entity_suggestion(self, node_info: NodeInfo, query_entity: str,
                                     path: List[str] = None) -> str:
        suggestions = []
        
        if node_info.is_weak_area:
            suggestions.append(f"⚠ 「{node_info.name}」是知识薄弱区")
            suggestions.append(f"建议补充更多关于{node_info.name}的笔记")
        
        if path and len(path) > 2:
            path_str = " → ".join(path)
            suggestions.append(f"通过路径关联: {path_str}")
        
        if node_info.note_count > 0:
            suggestions.append(f"已在{node_info.note_count}条笔记中提及")
        
        if not suggestions:
            suggestions.append(f"与「{query_entity}」相关联")
        
        return " | ".join(suggestions)
    
    def get_knowledge_gaps(self) -> List[Dict]:
        weak_areas = self.kg.get_weak_areas()
        
        gaps = []
        for node in weak_areas:
            related_entities = []
            if node.name in self.kg.graph:
                for neighbor in self.kg.graph.neighbors(node.name):
                    if neighbor in self.kg.node_info:
                        if not self.kg.node_info[neighbor].is_weak_area:
                            related_entities.append(neighbor)
            
            gaps.append({
                'entity': node.name,
                'entity_type': node.entity_type,
                'knowledge_density': node.knowledge_density,
                'degree': node.degree,
                'related_strong_entities': related_entities,
                'note_count': node.note_count,
                'suggestion': f"建议补充「{node.name}」与{', '.join(related_entities[:3]) if related_entities else '其他概念'}的关联笔记"
            })
        
        return gaps
    
    def get_context_aware_recommendation(self, current_text: str, current_entities: List[str]) -> Dict:
        notes = self.recommend_related_notes(
            "当前输入", current_text, current_entities, top_k=5
        )
        
        entities = self.recommend_related_entities(current_entities, top_k=8)
        
        knowledge_gaps = self.get_knowledge_gaps()
        
        weak_entities = [e for e in entities if e.is_weak_area]
        strong_entities = [e for e in entities if not e.is_weak_area]
        
        return {
            'related_notes': notes,
            'related_entities': {
                'weak_areas': weak_entities,
                'strong_connections': strong_entities
            },
            'knowledge_gaps': knowledge_gaps,
            'suggested_actions': self._generate_suggested_actions(notes, entities, knowledge_gaps)
        }
    
    def _generate_suggested_actions(self, notes: List[RecommendationResult],
                                    entities: List[EntityRecommendation],
                                    gaps: List[Dict]) -> List[str]:
        actions = []
        
        if notes:
            actions.append(f"发现{len(notes)}条相关笔记，建议查看历史关联内容")
        
        weak_entities = [e for e in entities if e.is_weak_area]
        if weak_entities:
            actions.append(f"发现{len(weak_entities)}个知识薄弱区，建议补充: {', '.join([e.entity_name for e in weak_entities[:3]])}")
        
        if gaps:
            actions.append(f"存在{len(gaps)}个知识缺口，建议扩展知识网络")
        
        if not actions:
            actions.append("当前知识网络较为完整，继续记录新内容")
        
        return actions
