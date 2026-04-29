#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置管理模块
集中管理系统所有配置参数，支持运行时调整
"""

import os
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from pathlib import Path


@dataclass
class DatabaseConfig:
    db_path: str = "knowledge_notes.db"
    timeout: float = 30.0
    isolation_level: Optional[str] = "EXCLUSIVE"
    enable_wal: bool = True
    synchronous: str = "FULL"
    cache_size: int = 10000
    journal_size_limit: int = 1024 * 1024 * 100


@dataclass
class NLPConfig:
    spacy_model: str = "en_core_web_sm"
    enable_ner: bool = True
    enable_noun_chunks: bool = True
    enable_domain_entities: bool = True
    relation_confidence_threshold: float = 0.3
    max_entity_length: int = 50


@dataclass
class SemanticConfig:
    transformer_model: str = "all-MiniLM-L6-v2"
    enable_semantic: bool = True
    fallback_enabled: bool = True
    similarity_threshold: float = 0.3
    top_k_recommendations: int = 5
    batch_size: int = 32
    device: str = "cpu"
    cache_embeddings: bool = True


@dataclass
class GraphConfig:
    layout_algorithm: str = "spring"
    spring_k: float = 2.0
    spring_iterations: int = 100
    knowledge_density_threshold: float = 0.3
    weak_area_degree_threshold: int = 2
    enable_community_detection: bool = True
    enable_betweenness: bool = True


@dataclass
class GUIConfig:
    window_width: int = 1400
    window_height: int = 900
    auto_save_interval_ms: int = 30000
    enable_status_bar: bool = True
    graph_dpi: int = 100
    graph_figsize: tuple = (10, 8)
    theme: str = "Fusion"


@dataclass
class LoggingConfig:
    log_level: str = "INFO"
    log_file: Optional[str] = "knowledge_notes.log"
    max_file_size_mb: int = 10
    backup_count: int = 5
    enable_console: bool = True
    enable_file: bool = True
    format_string: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"


@dataclass
class SystemConfig:
    app_name: str = "智能知识图谱笔记系统"
    version: str = "1.0.0"
    data_dir: str = "."
    enable_demo_data: bool = True
    check_updates: bool = False
    
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    nlp: NLPConfig = field(default_factory=NLPConfig)
    semantic: SemanticConfig = field(default_factory=SemanticConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    gui: GUIConfig = field(default_factory=GUIConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    
    _instance: Optional['SystemConfig'] = field(default=None, init=False, repr=False)
    
    @classmethod
    def get_instance(cls) -> 'SystemConfig':
        if cls._instance is None:
            cls._instance = cls()
            cls._instance._init_from_env()
        return cls._instance
    
    def _init_from_env(self):
        env_mappings = {
            'KNOWLEDGE_DB_PATH': ('database', 'db_path'),
            'KNOWLEDGE_SPACY_MODEL': ('nlp', 'spacy_model'),
            'KNOWLEDGE_TRANSFORMER_MODEL': ('semantic', 'transformer_model'),
            'KNOWLEDGE_LOG_LEVEL': ('logging', 'log_level'),
            'KNOWLEDGE_LOG_FILE': ('logging', 'log_file'),
        }
        
        for env_var, (section, key) in env_mappings.items():
            value = os.environ.get(env_var)
            if value:
                section_config = getattr(self, section)
                if hasattr(section_config, key):
                    current_type = type(getattr(section_config, key))
                    try:
                        if current_type == bool:
                            converted = value.lower() in ('true', '1', 'yes', 'on')
                        elif current_type == int:
                            converted = int(value)
                        elif current_type == float:
                            converted = float(value)
                        else:
                            converted = value
                        setattr(section_config, key, converted)
                    except (ValueError, TypeError):
                        pass
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'app_name': self.app_name,
            'version': self.version,
            'data_dir': self.data_dir,
            'database': {
                'db_path': self.database.db_path,
                'timeout': self.database.timeout,
            },
            'nlp': {
                'spacy_model': self.nlp.spacy_model,
            },
            'semantic': {
                'transformer_model': self.semantic.transformer_model,
            },
        }
    
    def validate(self) -> List[str]:
        errors = []
        
        if self.database.timeout <= 0:
            errors.append("database.timeout must be positive")
        
        if self.nlp.relation_confidence_threshold < 0 or self.nlp.relation_confidence_threshold > 1:
            errors.append("nlp.relation_confidence_threshold must be between 0 and 1")
        
        if self.semantic.similarity_threshold < 0 or self.semantic.similarity_threshold > 1:
            errors.append("semantic.similarity_threshold must be between 0 and 1")
        
        if self.gui.auto_save_interval_ms < 1000:
            errors.append("gui.auto_save_interval_ms must be at least 1000ms")
        
        if self.graph.knowledge_density_threshold < 0 or self.graph.knowledge_density_threshold > 1:
            errors.append("graph.knowledge_density_threshold must be between 0 and 1")
        
        return errors


def get_config() -> SystemConfig:
    return SystemConfig.get_instance()


def validate_config() -> bool:
    config = get_config()
    errors = config.validate()
    if errors:
        for error in errors:
            print(f"Config Error: {error}")
        return False
    return True
