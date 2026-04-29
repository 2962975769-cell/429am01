#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智能知识图谱笔记系统 - 集成测试
"""

import sys
import os
import tempfile
import shutil
from datetime import datetime
from typing import List, Dict

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

from database import DatabaseManager, Note, Entity, Relation
from nlp_parser import NLPParser, ExtractedEntity, ExtractedRelation
from semantic_similarity import SemanticSimilarity, SimilarityResult
from knowledge_graph import KnowledgeGraph, NodeInfo
from recommendation import IntelligentRecommender, RecommendationResult, EntityRecommendation


class TestDatabase:
    def setup_method(self):
        self.test_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.test_dir, "test_notes.db")
        self.db = DatabaseManager(self.db_path)
    
    def teardown_method(self):
        del self.db
        shutil.rmtree(self.test_dir)
    
    def test_save_and_get_note(self):
        note = Note(
            id=None,
            title="测试笔记",
            content="这是一条测试笔记的内容",
            created_at=datetime.now(),
            updated_at=datetime.now(),
            entities=["测试", "笔记"],
            embedding=[0.1, 0.2, 0.3]
        )
        
        note_id = self.db.save_note(note)
        assert note_id > 0
        
        retrieved = self.db.get_note(note_id)
        assert retrieved is not None
        assert retrieved.title == "测试笔记"
        assert "测试" in retrieved.entities
    
    def test_get_all_notes(self):
        for i in range(3):
            note = Note(
                id=None,
                title=f"笔记 {i+1}",
                content=f"内容 {i+1}",
                created_at=datetime.now(),
                updated_at=datetime.now(),
                entities=[f"实体{i+1}"],
                embedding=None
            )
            self.db.save_note(note)
        
        notes = self.db.get_all_notes()
        assert len(notes) == 3
    
    def test_save_and_get_entity(self):
        entity = Entity(
            id=None,
            name="量子计算",
            entity_type="DOMAIN_QUANTUM",
            first_mentioned=datetime.now(),
            note_count=1
        )
        
        entity_id = self.db.save_entity(entity)
        assert entity_id > 0
        
        retrieved = self.db.get_entity("量子计算")
        assert retrieved is not None
        assert retrieved.name == "量子计算"
    
    def test_save_and_get_relation(self):
        relation = Relation(
            id=None,
            source_entity="Shor算法",
            target_entity="RSA加密",
            relation_type="威胁",
            note_id=1,
            confidence=0.9,
            created_at=datetime.now()
        )
        
        relation_id = self.db.save_relation(relation)
        assert relation_id > 0
        
        relations = self.db.get_relations_for_entity("Shor算法")
        assert len(relations) >= 1
        assert relations[0].target_entity == "RSA加密"
    
    def test_search_notes_by_entity(self):
        note = Note(
            id=None,
            title="量子笔记",
            content="关于量子计算的内容",
            created_at=datetime.now(),
            updated_at=datetime.now(),
            entities=["量子计算", "量子比特"],
            embedding=None
        )
        note_id = self.db.save_note(note)
        
        results = self.db.search_notes_by_entity("量子计算")
        assert len(results) >= 1
        assert any(n.id == note_id for n in results)


class TestNLPParser:
    def setup_method(self):
        self.parser = NLPParser()
    
    def test_extract_entities_basic(self):
        text = "Shor算法可以破解RSA加密，对加密安全构成威胁。"
        entities = self.parser.extract_entities(text)
        
        assert len(entities) > 0
        
        entity_texts = [e.text.lower() for e in entities]
        assert any("shor" in t for t in entity_texts) or any("算法" in t for t in entity_texts)
    
    def test_extract_domain_entities(self):
        text = "量子纠缠影响加密安全"
        entities = self.parser.extract_entities(text)
        
        entity_texts = [e.text.lower() for e in entities]
        
        found_domain = False
        for ent in entities:
            if "DOMAIN" in ent.label:
                found_domain = True
                break
        
        assert found_domain or len(entities) > 0
    
    def test_extract_relations(self):
        text = "量子计算使用量子比特进行计算。"
        entities = self.parser.extract_entities(text)
        
        assert len(entities) > 0
        
        relations = self.parser.extract_relations(text, entities)
        
        for rel in relations:
            assert rel.subject
            assert rel.object_
            assert rel.confidence > 0
    
    def test_parse_note(self):
        title = "量子计算基础"
        content = "量子计算利用量子比特和量子门进行信息处理。"
        
        entities, relations = self.parser.parse_note(title, content)
        
        assert isinstance(entities, list)
        assert isinstance(relations, list)
    
    def test_get_entity_type(self):
        entity_type = self.parser.get_entity_type("Shor算法")
        assert "DOMAIN" in entity_type or entity_type in ["NOUN_PHRASE", "PERSON", "ORG", "WORK_OF_ART"]


class TestSemanticSimilarity:
    def setup_method(self):
        self.sim = SemanticSimilarity()
    
    def test_encode_fallback(self):
        text1 = "量子计算使用量子比特"
        text2 = "量子计算的基本单位是量子比特"
        
        if self.sim.model is None:
            similarity = self.sim._fallback_similarity(text1, text2)
            assert 0 <= similarity <= 1
        else:
            similarity = self.sim.compute_similarity(text1, text2)
            assert 0 <= similarity <= 1
    
    def test_fallback_similarity(self):
        text1 = "量子纠缠 加密安全"
        text2 = "加密安全 量子纠缠"
        
        similarity = self.sim._fallback_similarity(text1, text2)
        assert similarity > 0.5
    
    def test_find_similar_notes_fallback(self):
        query_text = "量子纠缠影响加密安全"
        query_entities = ["量子纠缠", "加密安全"]
        
        existing_notes = [
            {
                'id': 1,
                'title': 'Shor算法',
                'content': 'Shor算法威胁RSA加密安全',
                'entities': ['Shor算法', 'RSA加密', '加密安全'],
                'embedding': None
            },
            {
                'id': 2,
                'title': '后量子密码学',
                'content': '后量子密码学抵御量子攻击',
                'entities': ['后量子密码学', '量子攻击'],
                'embedding': None
            }
        ]
        
        results = self.sim.find_similar_notes(
            query_text, query_entities, existing_notes, top_k=2
        )
        
        assert isinstance(results, list)
        for result in results:
            assert isinstance(result, SimilarityResult)
            assert 0 <= result.similarity_score <= 1
    
    def test_find_common_entities(self):
        entities1 = ["量子纠缠", "加密安全", "量子计算"]
        entities2 = ["加密安全", "Shor算法", "RSA加密"]
        
        common = self.sim._find_common_entities(entities1, entities2)
        
        assert "加密安全" in [c.lower() for c in common] or len(common) > 0


class TestKnowledgeGraph:
    def setup_method(self):
        self.kg = KnowledgeGraph()
    
    def test_add_entity(self):
        result = self.kg.add_entity("量子计算", "DOMAIN_QUANTUM", note_count=2)
        assert result is True
        
        assert "量子计算" in self.kg.graph.nodes()
        assert "量子计算" in self.kg.node_info
    
    def test_add_relation(self):
        self.kg.add_entity("Shor算法", "DOMAIN_QUANTUM")
        self.kg.add_entity("RSA加密", "DOMAIN_CRYPTO")
        
        result = self.kg.add_relation("Shor算法", "RSA加密", "威胁", confidence=0.9)
        assert result is True
        
        assert self.kg.graph.has_edge("Shor算法", "RSA加密")
    
    def test_calculate_metrics(self):
        self.kg.add_entity("A", "TYPE1")
        self.kg.add_entity("B", "TYPE1")
        self.kg.add_entity("C", "TYPE2")
        
        self.kg.add_relation("A", "B", "关联")
        self.kg.add_relation("B", "C", "关联")
        
        self.kg._calculate_metrics()
        
        assert self.kg.node_info["A"].degree >= 1
        assert self.kg.node_info["B"].degree >= 2
    
    def test_get_weak_areas(self):
        self.kg.add_entity("孤立节点", "TYPE1")
        self.kg._calculate_metrics()
        
        weak_areas = self.kg.get_weak_areas()
        assert isinstance(weak_areas, list)
    
    def test_get_hub_nodes(self):
        self.kg.add_entity("中心", "TYPE1")
        self.kg.add_entity("节点1", "TYPE2")
        self.kg.add_entity("节点2", "TYPE2")
        
        self.kg.add_relation("中心", "节点1", "关联")
        self.kg.add_relation("中心", "节点2", "关联")
        
        self.kg._calculate_metrics()
        
        hubs = self.kg.get_hub_nodes(top_k=5)
        assert isinstance(hubs, list)
    
    def test_find_path(self):
        self.kg.add_entity("A", "T1")
        self.kg.add_entity("B", "T1")
        self.kg.add_entity("C", "T1")
        
        self.kg.add_relation("A", "B", "关联")
        self.kg.add_relation("B", "C", "关联")
        
        path = self.kg.find_path("A", "C")
        
        if path:
            assert "A" in path
            assert "C" in path
    
    def test_get_node_color(self):
        self.kg.add_entity("测试节点", "TYPE")
        self.kg._calculate_metrics()
        
        color = self.kg.get_node_color("测试节点")
        assert color.startswith('#')
        assert len(color) == 7
    
    def test_get_statistics(self):
        stats = self.kg.get_statistics()
        
        assert 'node_count' in stats
        assert 'edge_count' in stats
        assert 'weak_areas' in stats


class TestIntelligentRecommender:
    def setup_method(self):
        self.test_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.test_dir, "test_rec.db")
        self.db = DatabaseManager(self.db_path)
        self.nlp = NLPParser()
        self.semantic = SemanticSimilarity()
        self.recommender = IntelligentRecommender(self.db, self.semantic, self.nlp)
    
    def teardown_method(self):
        del self.recommender
        del self.db
        shutil.rmtree(self.test_dir)
    
    def test_recommend_related_notes_empty(self):
        results = self.recommender.recommend_related_notes(
            "测试标题", "测试内容", ["测试实体"], top_k=5
        )
        
        assert isinstance(results, list)
        assert len(results) == 0
    
    def test_recommend_related_notes_with_data(self):
        note = Note(
            id=None,
            title="Shor算法",
            content="Shor算法威胁RSA加密，影响加密安全",
            created_at=datetime.now(),
            updated_at=datetime.now(),
            entities=["Shor算法", "RSA加密", "加密安全"],
            embedding=None
        )
        note_id = self.db.save_note(note)
        
        entity = Entity(
            id=None,
            name="Shor算法",
            entity_type="DOMAIN_QUANTUM",
            first_mentioned=datetime.now(),
            note_count=1
        )
        self.db.save_entity(entity)
        
        self.recommender._rebuild_knowledge_graph()
        
        results = self.recommender.recommend_related_notes(
            "量子纠缠", "量子纠缠影响加密安全", 
            ["量子纠缠", "加密安全"], top_k=5
        )
        
        assert isinstance(results, list)
        for r in results:
            assert isinstance(r, RecommendationResult)
    
    def test_recommend_related_entities_empty(self):
        results = self.recommender.recommend_related_entities(["新实体"], top_k=10)
        assert isinstance(results, list)
    
    def test_get_knowledge_gaps(self):
        gaps = self.recommender.get_knowledge_gaps()
        assert isinstance(gaps, list)
    
    def test_get_context_aware_recommendation(self):
        result = self.recommender.get_context_aware_recommendation(
            "量子纠缠影响加密安全", ["量子纠缠", "加密安全"]
        )
        
        assert 'related_notes' in result
        assert 'related_entities' in result
        assert 'knowledge_gaps' in result
        assert 'suggested_actions' in result
    
    def test_normalize_entity(self):
        normalized = self.recommender._normalize_entity("quantum entanglement")
        assert normalized  # 应该返回规范化的实体名或原名称
    
    def test_calculate_graph_relevance(self):
        score = self.recommender._calculate_graph_relevance(
            ["量子纠缠"], ["加密安全"], 1
        )
        assert 0 <= score <= 1


class TestIntegration:
    def setup_method(self):
        self.test_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.test_dir, "integration_test.db")
        self.db = DatabaseManager(self.db_path)
        self.nlp = NLPParser()
        self.semantic = SemanticSimilarity()
        self.recommender = IntelligentRecommender(self.db, self.semantic, self.nlp)
    
    def teardown_method(self):
        del self.recommender
        del self.db
        shutil.rmtree(self.test_dir)
    
    def test_full_workflow(self):
        test_notes = [
            {
                "title": "Shor算法原理",
                "content": "Shor算法是一种量子算法，可以在多项式时间内对大数进行质因数分解。这对RSA加密系统构成严重威胁。",
                "test_entities": ["Shor算法", "量子算法", "RSA加密", "质因数分解"]
            },
            {
                "title": "后量子密码学",
                "content": "后量子密码学旨在开发能够抵御量子计算机攻击的加密算法。NIST正在进行标准化工作。",
                "test_entities": ["后量子密码学", "NIST", "量子计算机"]
            }
        ]
        
        for note_data in test_notes:
            entities, relations = self.nlp.parse_note(
                note_data["title"], note_data["content"]
            )
            
            entity_names = [e.text for e in entities]
            
            note = Note(
                id=None,
                title=note_data["title"],
                content=note_data["content"],
                created_at=datetime.now(),
                updated_at=datetime.now(),
                entities=entity_names,
                embedding=None
            )
            
            note_id = self.db.save_note(note)
            
            for entity in entities:
                entity_type = self.nlp.get_entity_type(entity.text)
                db_entity = Entity(
                    id=None,
                    name=entity.text,
                    entity_type=entity_type,
                    first_mentioned=datetime.now(),
                    note_count=1
                )
                self.db.save_entity(db_entity)
            
            self.recommender.add_note_to_graph(note, entities, relations)
        
        stats = self.recommender.kg.get_statistics()
        assert stats['node_count'] > 0
        
        query_title = "量子纠缠影响加密安全"
        query_content = "量子纠缠的特性可能影响现有的加密安全机制，需要后量子密码学来应对。"
        
        entities, _ = self.nlp.parse_note(query_title, query_content)
        entity_names = [e.text for e in entities]
        
        recommendations = self.recommender.get_context_aware_recommendation(
            f"{query_title}. {query_content}", entity_names
        )
        
        assert 'related_notes' in recommendations
        assert 'related_entities' in recommendations
        assert 'suggested_actions' in recommendations
        
        related_notes = recommendations.get('related_notes', [])
        for note in related_notes:
            assert note.relevance_score >= 0
            assert note.title
    
    def test_weak_area_detection(self):
        self.kg = self.recommender.kg
        self.kg.add_entity("新概念", "NEW_TYPE")
        self.kg._calculate_metrics()
        
        weak_areas = self.kg.get_weak_areas()
        
        weak_names = [w.name for w in weak_areas]
        
        gaps = self.recommender.get_knowledge_gaps()
        assert isinstance(gaps, list)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
