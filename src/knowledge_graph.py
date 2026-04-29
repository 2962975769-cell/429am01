import networkx as nx
from typing import Dict, List, Optional, Tuple, Set
from dataclasses import dataclass, field
from collections import defaultdict
import numpy as np


@dataclass
class NodeInfo:
    name: str
    entity_type: str
    note_count: int
    degree: int = 0
    betweenness_centrality: float = 0.0
    knowledge_density: float = 0.0
    is_weak_area: bool = False
    cluster_id: int = -1
    related_notes: List[int] = field(default_factory=list)


@dataclass
class EdgeInfo:
    source: str
    target: str
    relation_type: str
    confidence: float
    note_id: int
    weight: float = 1.0


class KnowledgeGraph:
    def __init__(self):
        self.graph = nx.DiGraph()
        self.node_info: Dict[str, NodeInfo] = {}
        self.edge_info: Dict[Tuple[str, str], List[EdgeInfo]] = {}
        self.clusters: Dict[int, Set[str]] = defaultdict(set)
    
    def add_entity(self, name: str, entity_type: str, note_count: int = 1, note_id: Optional[int] = None) -> bool:
        if name not in self.graph:
            self.graph.add_node(name)
            self.node_info[name] = NodeInfo(
                name=name,
                entity_type=entity_type,
                note_count=note_count
            )
        
        if note_id is not None and note_id not in self.node_info[name].related_notes:
            self.node_info[name].related_notes.append(note_id)
            self.node_info[name].note_count = len(self.node_info[name].related_notes)
        
        return True
    
    def add_relation(self, source: str, target: str, relation_type: str, 
                     confidence: float = 1.0, note_id: int = 0) -> bool:
        if source not in self.graph:
            return False
        if target not in self.graph:
            return False
        
        edge_key = (source, target)
        
        if edge_key not in self.edge_info:
            self.edge_info[edge_key] = []
        
        existing = [e for e in self.edge_info[edge_key] 
                   if e.relation_type == relation_type and e.note_id == note_id]
        
        if not existing:
            edge_info = EdgeInfo(
                source=source,
                target=target,
                relation_type=relation_type,
                confidence=confidence,
                note_id=note_id,
                weight=confidence
            )
            self.edge_info[edge_key].append(edge_info)
            
            if self.graph.has_edge(source, target):
                current_weight = self.graph[source][target].get('weight', 0)
                new_weight = max(current_weight, confidence)
                self.graph[source][target]['weight'] = new_weight
                self.graph[source][target]['relation_count'] = len(self.edge_info[edge_key])
            else:
                self.graph.add_edge(source, target, weight=confidence, relation_count=1)
        
        return True
    
    def build_from_database(self, entities: List, relations: List):
        for entity in entities:
            self.add_entity(
                name=entity.name,
                entity_type=entity.entity_type,
                note_count=entity.note_count
            )
        
        for relation in relations:
            self.add_relation(
                source=relation.source_entity,
                target=relation.target_entity,
                relation_type=relation.relation_type,
                confidence=relation.confidence,
                note_id=relation.note_id
            )
        
        self._calculate_metrics()
    
    def _calculate_metrics(self):
        if not self.graph.nodes():
            return
        
        for node in self.graph.nodes():
            if node in self.node_info:
                self.node_info[node].degree = self.graph.degree(node)
        
        try:
            if len(self.graph.nodes()) > 1:
                betweenness = nx.betweenness_centrality(self.graph, weight='weight')
                for node, centrality in betweenness.items():
                    if node in self.node_info:
                        self.node_info[node].betweenness_centrality = centrality
        except Exception as e:
            print(f"Warning: Betweenness centrality calculation failed: {e}")
        
        try:
            undirected = self.graph.to_undirected()
            if len(undirected.nodes()) > 1:
                communities = nx.algorithms.community.greedy_modularity_communities(undirected)
                for cluster_id, community in enumerate(communities):
                    self.clusters[cluster_id] = community
                    for node in community:
                        if node in self.node_info:
                            self.node_info[node].cluster_id = cluster_id
        except Exception as e:
            print(f"Warning: Community detection failed: {e}")
        
        self._calculate_knowledge_density()
    
    def _calculate_knowledge_density(self):
        if not self.graph.nodes():
            return
        
        degrees = [self.graph.degree(n) for n in self.graph.nodes()]
        if not degrees:
            return
        
        max_degree = max(degrees) if max(degrees) > 0 else 1
        
        centralities = [ni.betweenness_centrality for ni in self.node_info.values()]
        max_centrality = max(centralities) if centralities and max(centralities) > 0 else 1
        
        for node_name, node_info in self.node_info.items():
            degree_factor = node_info.degree / max_degree if max_degree > 0 else 0
            centrality_factor = node_info.betweenness_centrality / max_centrality if max_centrality > 0 else 0
            note_factor = min(node_info.note_count / 5.0, 1.0)
            
            density = (degree_factor * 0.4 + centrality_factor * 0.3 + note_factor * 0.3)
            node_info.knowledge_density = density
            
            node_info.is_weak_area = density < 0.3 and node_info.degree <= 2
    
    def get_weak_areas(self) -> List[NodeInfo]:
        return [ni for ni in self.node_info.values() if ni.is_weak_area]
    
    def get_hub_nodes(self, top_k: int = 10) -> List[NodeInfo]:
        sorted_nodes = sorted(
            self.node_info.values(),
            key=lambda x: (x.betweenness_centrality, x.degree),
            reverse=True
        )
        return sorted_nodes[:top_k]
    
    def get_neighbors(self, node_name: str, depth: int = 1) -> Dict[str, List[Tuple[str, str]]]:
        if node_name not in self.graph:
            return {}
        
        result = {node_name: []}
        
        if depth >= 1:
            for neighbor in self.graph.neighbors(node_name):
                edge_key = (node_name, neighbor)
                relation_types = [e.relation_type for e in self.edge_info.get(edge_key, [])]
                result[node_name].append((neighbor, ", ".join(relation_types) if relation_types else "关联"))
        
        if depth >= 2:
            for neighbor in list(self.graph.neighbors(node_name)):
                if neighbor not in result:
                    result[neighbor] = []
                for second_neighbor in self.graph.neighbors(neighbor):
                    if second_neighbor != node_name and second_neighbor not in result:
                        edge_key = (neighbor, second_neighbor)
                        relation_types = [e.relation_type for e in self.edge_info.get(edge_key, [])]
                        result[neighbor].append((second_neighbor, ", ".join(relation_types) if relation_types else "关联"))
        
        return result
    
    def find_path(self, source: str, target: str) -> Optional[List[str]]:
        if source not in self.graph or target not in self.graph:
            return None
        
        try:
            undirected = self.graph.to_undirected()
            path = nx.shortest_path(undirected, source, target)
            return path
        except nx.NetworkXNoPath:
            return None
    
    def get_subgraph(self, nodes: List[str]) -> 'KnowledgeGraph':
        subgraph = KnowledgeGraph()
        
        for node in nodes:
            if node in self.node_info:
                ni = self.node_info[node]
                subgraph.add_entity(ni.name, ni.entity_type, ni.note_count)
        
        for (source, target), edges in self.edge_info.items():
            if source in nodes and target in nodes:
                for edge in edges:
                    subgraph.add_relation(
                        source, target, edge.relation_type,
                        edge.confidence, edge.note_id
                    )
        
        subgraph._calculate_metrics()
        return subgraph
    
    def get_node_color(self, node_name: str) -> str:
        if node_name not in self.node_info:
            return '#999999'
        
        ni = self.node_info[node_name]
        
        if ni.is_weak_area:
            return '#FF6B6B'
        
        density = ni.knowledge_density
        
        if density > 0.7:
            return '#4ECDC4'
        elif density > 0.4:
            return '#45B7D1'
        else:
            return '#96CEB4'
    
    def get_node_size(self, node_name: str) -> int:
        if node_name not in self.node_info:
            return 300
        
        ni = self.node_info[node_name]
        base_size = 300
        size_increment = ni.degree * 50 + int(ni.betweenness_centrality * 500)
        
        return min(base_size + size_increment, 1500)
    
    def get_statistics(self) -> Dict:
        if not self.graph.nodes():
            return {
                'node_count': 0,
                'edge_count': 0,
                'avg_degree': 0,
                'weak_areas': 0,
                'clusters': 0,
                'hub_nodes': 0
            }
        
        degrees = [d for n, d in self.graph.degree()]
        
        return {
            'node_count': len(self.graph.nodes()),
            'edge_count': len(self.graph.edges()),
            'avg_degree': np.mean(degrees) if degrees else 0,
            'max_degree': max(degrees) if degrees else 0,
            'weak_areas': len(self.get_weak_areas()),
            'clusters': len(self.clusters),
            'hub_nodes': len([n for n in self.node_info.values() if n.betweenness_centrality > 0.1])
        }
    
    def get_all_nodes(self) -> List[NodeInfo]:
        return list(self.node_info.values())
    
    def get_all_edges(self) -> List[Tuple[EdgeInfo, float]]:
        result = []
        for (source, target), edges in self.edge_info.items():
            for edge in edges:
                weight = self.graph[source][target].get('weight', 1.0) if self.graph.has_edge(source, target) else 1.0
                result.append((edge, weight))
        return result
