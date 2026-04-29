#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
接口抽象层
定义模块间通信的抽象接口，降低耦合度，支持依赖注入
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Any, Tuple, Protocol, runtime_checkable
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class NoteDTO:
    id: Optional[int]
    title: str
    content: str
    created_at: datetime
    updated_at: datetime
    entities: List[str] = field(default_factory=list)
    embedding: Optional[List[float]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EntityDTO:
    id: Optional[int]
    name: str
    entity_type: str
    first_mentioned: datetime
    note_count: int = 1
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RelationDTO:
    id: Optional[int]
    source_entity: str
    target_entity: str
    relation_type: str
    note_id: int
    confidence: float = 1.0
    created_at: Optional[datetime] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExtractedEntityDTO:
    text: str
    label: str
    start_char: int
    end_char: int
    confidence: float = 1.0


@dataclass
class ExtractedRelationDTO:
    subject: str
    predicate: str
    object_: str
    confidence: float = 1.0


@dataclass
class SimilarityResultDTO:
    note_id: int
    title: str
    content: str
    similarity_score: float
    common_entities: List[str]
    match_reason: str


@dataclass
class NodeInfoDTO:
    name: str
    entity_type: str
    note_count: int
    degree: int = 0
    betweenness_centrality: float = 0.0
    knowledge_density: float = 0.0
    is_weak_area: bool = False
    cluster_id: int = -1
    related_notes: List[int] = field(default_factory=list)
    color: str = "#999999"
    size: int = 300


@dataclass
class EdgeInfoDTO:
    source: str
    target: str
    relation_type: str
    confidence: float
    note_id: int
    weight: float = 1.0


@dataclass
class RecommendationResultDTO:
    note_id: int
    title: str
    content_preview: str
    relevance_score: float
    match_type: str
    common_entities: List[str]
    connected_entities: List[str]
    recommendation_reason: str


@dataclass
class EntityRecommendationDTO:
    entity_name: str
    entity_type: str
    relevance_score: float
    connection_strength: float
    is_weak_area: bool
    related_notes: List[int]
    suggestion: str


@dataclass
class GraphStatisticsDTO:
    node_count: int
    edge_count: int
    avg_degree: float
    max_degree: int
    weak_areas: int
    clusters: int
    hub_nodes: int


@dataclass
class OperationResult:
    success: bool
    data: Any = None
    error_message: Optional[str] = None
    error_type: Optional[str] = None
    
    @classmethod
    def ok(cls, data: Any = None) -> 'OperationResult':
        return cls(success=True, data=data)
    
    @classmethod
    def fail(cls, error_message: str, error_type: str = "UnknownError") -> 'OperationResult':
        return cls(success=False, error_message=error_message, error_type=error_type)


@runtime_checkable
class IDatabaseManager(Protocol):
    def save_note(self, note: NoteDTO) -> OperationResult: ...
    def get_note(self, note_id: int) -> OperationResult: ...
    def get_all_notes(self) -> OperationResult: ...
    def save_entity(self, entity: EntityDTO) -> OperationResult: ...
    def get_entity(self, name: str) -> OperationResult: ...
    def get_all_entities(self) -> OperationResult: ...
    def save_relation(self, relation: RelationDTO) -> OperationResult: ...
    def get_relations_for_entity(self, entity_name: str) -> OperationResult: ...
    def get_all_relations(self) -> OperationResult: ...
    def search_notes_by_entity(self, entity_name: str) -> OperationResult: ...
    def begin_transaction(self) -> bool: ...
    def commit_transaction(self) -> bool: ...
    def rollback_transaction(self) -> bool: ...


@runtime_checkable
class INLPParser(Protocol):
    def extract_entities(self, text: str) -> List[ExtractedEntityDTO]: ...
    def extract_relations(self, text: str, entities: List[ExtractedEntityDTO]) -> List[ExtractedRelationDTO]: ...
    def parse_note(self, title: str, content: str) -> Tuple[List[ExtractedEntityDTO], List[ExtractedRelationDTO]]: ...
    def get_entity_type(self, entity_text: str) -> str: ...
    def is_available(self) -> bool: ...


@runtime_checkable
class ISemanticSimilarity(Protocol):
    def encode(self, text: str) -> Optional[List[float]]: ...
    def encode_batch(self, texts: List[str]) -> Optional[List[List[float]]]: ...
    def compute_similarity(self, text1: str, text2: str) -> float: ...
    def find_similar_notes(
        self,
        query_text: str,
        query_entities: List[str],
        existing_notes: List[Dict],
        top_k: int = 5,
        similarity_threshold: float = 0.3
    ) -> List[SimilarityResultDTO]: ...
    def is_available(self) -> bool: ...


@runtime_checkable
class IKnowledgeGraph(Protocol):
    def add_entity(self, name: str, entity_type: str, note_count: int = 1, note_id: Optional[int] = None) -> bool: ...
    def add_relation(self, source: str, target: str, relation_type: str, confidence: float = 1.0, note_id: int = 0) -> bool: ...
    def build_from_database(self, entities: List[EntityDTO], relations: List[RelationDTO]) -> None: ...
    def get_weak_areas(self) -> List[NodeInfoDTO]: ...
    def get_hub_nodes(self, top_k: int = 10) -> List[NodeInfoDTO]: ...
    def get_neighbors(self, node_name: str, depth: int = 1) -> Dict[str, List[Tuple[str, str]]]: ...
    def find_path(self, source: str, target: str) -> Optional[List[str]]: ...
    def get_node_info(self, node_name: str) -> Optional[NodeInfoDTO]: ...
    def get_statistics(self) -> GraphStatisticsDTO: ...
    def get_all_nodes(self) -> List[NodeInfoDTO]: ...
    def get_all_edges(self) -> List[EdgeInfoDTO]: ...
    def is_empty(self) -> bool: ...


@runtime_checkable
class IRecommender(Protocol):
    def recommend_related_notes(
        self,
        query_title: str,
        query_content: str,
        query_entities: List[str] = None,
        top_k: int = 5
    ) -> List[RecommendationResultDTO]: ...
    def recommend_related_entities(
        self,
        query_entities: List[str],
        top_k: int = 10
    ) -> List[EntityRecommendationDTO]: ...
    def get_knowledge_gaps(self) -> List[Dict]: ...
    def get_context_aware_recommendation(
        self,
        current_text: str,
        current_entities: List[str]
    ) -> Dict: ...
    def add_note_to_graph(
        self,
        note: NoteDTO,
        extracted_entities: List[ExtractedEntityDTO],
        extracted_relations: List[ExtractedRelationDTO]
    ) -> bool: ...
    def refresh_graph(self) -> bool: ...


class AbstractDatabaseManager(ABC):
    @abstractmethod
    def save_note(self, note: NoteDTO) -> OperationResult:
        pass
    
    @abstractmethod
    def get_note(self, note_id: int) -> OperationResult:
        pass
    
    @abstractmethod
    def get_all_notes(self) -> OperationResult:
        pass
    
    @abstractmethod
    def begin_transaction(self) -> bool:
        pass
    
    @abstractmethod
    def commit_transaction(self) -> bool:
        pass
    
    @abstractmethod
    def rollback_transaction(self) -> bool:
        pass


class AbstractNLPParser(ABC):
    @abstractmethod
    def extract_entities(self, text: str) -> List[ExtractedEntityDTO]:
        pass
    
    @abstractmethod
    def extract_relations(self, text: str, entities: List[ExtractedEntityDTO]) -> List[ExtractedRelationDTO]:
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        pass


class AbstractSemanticSimilarity(ABC):
    @abstractmethod
    def encode(self, text: str) -> Optional[List[float]]:
        pass
    
    @abstractmethod
    def compute_similarity(self, text1: str, text2: str) -> float:
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        pass


class AbstractKnowledgeGraph(ABC):
    @abstractmethod
    def add_entity(self, name: str, entity_type: str, note_count: int = 1, note_id: Optional[int] = None) -> bool:
        pass
    
    @abstractmethod
    def add_relation(self, source: str, target: str, relation_type: str, confidence: float = 1.0, note_id: int = 0) -> bool:
        pass
    
    @abstractmethod
    def get_statistics(self) -> GraphStatisticsDTO:
        pass
    
    @abstractmethod
    def is_empty(self) -> bool:
        pass


def dto_to_note(dto: NoteDTO) -> Any:
    return dto


def note_to_dto(note: Any) -> NoteDTO:
    return NoteDTO(
        id=note.id,
        title=note.title,
        content=note.content,
        created_at=note.created_at,
        updated_at=note.updated_at,
        entities=note.entities if hasattr(note, 'entities') else [],
        embedding=note.embedding if hasattr(note, 'embedding') else None
    )


def extracted_entity_to_dto(entity: Any) -> ExtractedEntityDTO:
    return ExtractedEntityDTO(
        text=entity.text,
        label=entity.label,
        start_char=entity.start_char,
        end_char=entity.end_char
    )


def extracted_relation_to_dto(relation: Any) -> ExtractedRelationDTO:
    return ExtractedRelationDTO(
        subject=relation.subject,
        predicate=relation.predicate,
        object_=relation.object_,
        confidence=relation.confidence
    )
