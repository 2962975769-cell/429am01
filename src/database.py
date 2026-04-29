#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据库管理模块 - 重构版
增加事务机制、完整异常处理、一致性保证、日志记录
"""

import sqlite3
import json
import threading
from contextlib import contextmanager
from datetime import datetime
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass, asdict
from enum import Enum
from pathlib import Path


try:
    from .config import get_config
    from .logger import get_logger, get_null_logger
    from .interfaces import (
        NoteDTO, EntityDTO, RelationDTO, OperationResult,
        IDatabaseManager, Note, Entity, Relation
    )
    HAS_DEPENDENCIES = True
except ImportError:
    HAS_DEPENDENCIES = False
    get_logger = get_null_logger


class TransactionState(Enum):
    IDLE = "idle"
    ACTIVE = "active"
    COMMITTED = "committed"
    ROLLED_BACK = "rolled_back"


class DatabaseError(Exception):
    def __init__(self, message: str, error_type: str = "DatabaseError", original_error: Optional[Exception] = None):
        super().__init__(message)
        self.message = message
        self.error_type = error_type
        self.original_error = original_error


class ConnectionPool:
    def __init__(self, db_path: str, max_connections: int = 5, timeout: float = 30.0):
        self.db_path = db_path
        self.max_connections = max_connections
        self.timeout = timeout
        self._connections: Dict[int, sqlite3.Connection] = {}
        self._lock = threading.Lock()
    
    def get_connection(self) -> sqlite3.Connection:
        thread_id = threading.get_ident()
        
        with self._lock:
            if thread_id in self._connections:
                return self._connections[thread_id]
        
        try:
            conn = sqlite3.connect(
                self.db_path,
                timeout=self.timeout,
                isolation_level=None,
                check_same_thread=False
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=FULL")
            conn.execute("PRAGMA foreign_keys=ON")
            
            with self._lock:
                self._connections[thread_id] = conn
            
            return conn
        except sqlite3.Error as e:
            raise DatabaseError(
                f"无法创建数据库连接: {str(e)}",
                error_type="ConnectionError",
                original_error=e
            )
    
    def return_connection(self, conn: sqlite3.Connection) -> None:
        pass
    
    def close_all(self) -> None:
        with self._lock:
            for conn in self._connections.values():
                try:
                    conn.close()
                except:
                    pass
            self._connections.clear()


class DatabaseManager:
    _instance: Optional['DatabaseManager'] = None
    _instance_lock = threading.Lock()
    
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance
    
    def __init__(self, db_path: Optional[str] = None):
        if self._initialized:
            return
        
        if HAS_DEPENDENCIES:
            self.config = get_config()
            self.db_path = db_path or self.config.database.db_path
            self.logger = get_logger("database")
        else:
            self.db_path = db_path or "knowledge_notes.db"
            self.logger = get_null_logger()
        
        self._connection_pool: Optional[ConnectionPool] = None
        self._transaction_state = TransactionState.IDLE
        self._transaction_conn: Optional[sqlite3.Connection] = None
        self._lock = threading.RLock()
        
        self._init_connection_pool()
        self._init_database_safe()
        
        self._initialized = True
        self.logger.info(f"数据库初始化成功: {Path(self.db_path).absolute()}")
    
    @classmethod
    def get_instance(cls, db_path: Optional[str] = None) -> 'DatabaseManager':
        return cls(db_path)
    
    @classmethod
    def reset_instance(cls):
        with cls._instance_lock:
            if cls._instance is not None and cls._instance._connection_pool is not None:
                cls._instance._connection_pool.close_all()
            cls._instance = None
    
    def _init_connection_pool(self):
        try:
            if HAS_DEPENDENCIES:
                timeout = self.config.database.timeout
            else:
                timeout = 30.0
            
            self._connection_pool = ConnectionPool(
                self.db_path,
                max_connections=5,
                timeout=timeout
            )
        except Exception as e:
            self.logger.error(f"连接池初始化失败: {str(e)}", exc_info=True)
            raise DatabaseError(
                f"连接池初始化失败: {str(e)}",
                error_type="InitializationError",
                original_error=e
            )
    
    def _get_connection(self) -> sqlite3.Connection:
        if self._transaction_state == TransactionState.ACTIVE and self._transaction_conn is not None:
            return self._transaction_conn
        
        if self._connection_pool is None:
            raise DatabaseError("连接池未初始化", error_type="ConnectionError")
        
        return self._connection_pool.get_connection()
    
    def _init_database_safe(self):
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                
                cursor.execute('''
                CREATE TABLE IF NOT EXISTS notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    entities TEXT,
                    embedding TEXT
                )
                ''')
                
                cursor.execute('''
                CREATE TABLE IF NOT EXISTS entities (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    entity_type TEXT NOT NULL,
                    first_mentioned TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    note_count INTEGER DEFAULT 1
                )
                ''')
                
                cursor.execute('''
                CREATE TABLE IF NOT EXISTS relations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_entity TEXT NOT NULL,
                    target_entity TEXT NOT NULL,
                    relation_type TEXT NOT NULL,
                    note_id INTEGER,
                    confidence REAL DEFAULT 1.0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (note_id) REFERENCES notes (id),
                    UNIQUE(source_entity, target_entity, relation_type, note_id)
                )
                ''')
                
                cursor.execute('CREATE INDEX IF NOT EXISTS idx_relations_source ON relations(source_entity)')
                cursor.execute('CREATE INDEX IF NOT EXISTS idx_relations_target ON relations(target_entity)')
                cursor.execute('CREATE INDEX IF NOT EXISTS idx_entities_name ON entities(name)')
                cursor.execute('CREATE INDEX IF NOT EXISTS idx_notes_created ON notes(created_at)')
                
                conn.commit()
                
        except sqlite3.Error as e:
            self.logger.error(f"数据库初始化失败: {str(e)}", exc_info=True)
            raise DatabaseError(
                f"数据库初始化失败: {str(e)}",
                error_type="InitializationError",
                original_error=e
            )
    
    @contextmanager
    def transaction(self):
        with self._lock:
            if self._transaction_state == TransactionState.ACTIVE:
                self.logger.warning("嵌套事务不支持，使用当前事务")
                yield
                return
            
            conn = self._get_connection()
            self._transaction_conn = conn
            self._transaction_state = TransactionState.ACTIVE
            
            try:
                conn.execute("BEGIN TRANSACTION")
                self.logger.debug("事务开始")
                
                yield
                
                conn.execute("COMMIT")
                self._transaction_state = TransactionState.COMMITTED
                self.logger.debug("事务提交成功")
                
            except Exception as e:
                try:
                    conn.execute("ROLLBACK")
                    self._transaction_state = TransactionState.ROLLED_BACK
                    self.logger.warning(f"事务回滚: {str(e)}")
                except Exception as rollback_err:
                    self.logger.error(f"回滚失败: {str(rollback_err)}", exc_info=True)
                raise DatabaseError(
                    f"事务执行失败: {str(e)}",
                    error_type="TransactionError",
                    original_error=e
                )
            finally:
                self._transaction_conn = None
                self._transaction_state = TransactionState.IDLE
    
    def begin_transaction(self) -> bool:
        with self._lock:
            if self._transaction_state == TransactionState.ACTIVE:
                self.logger.warning("事务已存在")
                return False
            
            try:
                conn = self._get_connection()
                self._transaction_conn = conn
                conn.execute("BEGIN TRANSACTION")
                self._transaction_state = TransactionState.ACTIVE
                self.logger.debug("手动事务开始")
                return True
            except Exception as e:
                self.logger.error(f"开始事务失败: {str(e)}", exc_info=True)
                return False
    
    def commit_transaction(self) -> bool:
        with self._lock:
            if self._transaction_state != TransactionState.ACTIVE:
                self.logger.warning("没有活动的事务可提交")
                return False
            
            try:
                if self._transaction_conn:
                    self._transaction_conn.execute("COMMIT")
                self._transaction_state = TransactionState.COMMITTED
                self.logger.debug("手动事务提交成功")
                return True
            except Exception as e:
                self.logger.error(f"提交事务失败: {str(e)}", exc_info=True)
                return False
            finally:
                self._transaction_conn = None
                self._transaction_state = TransactionState.IDLE
    
    def rollback_transaction(self) -> bool:
        with self._lock:
            if self._transaction_state != TransactionState.ACTIVE:
                self.logger.warning("没有活动的事务可回滚")
                return False
            
            try:
                if self._transaction_conn:
                    self._transaction_conn.execute("ROLLBACK")
                self._transaction_state = TransactionState.ROLLED_BACK
                self.logger.debug("手动事务回滚成功")
                return True
            except Exception as e:
                self.logger.error(f"回滚事务失败: {str(e)}", exc_info=True)
                return False
            finally:
                self._transaction_conn = None
                self._transaction_state = TransactionState.IDLE
    
    def save_note(self, note: Note) -> int:
        with self.logger.log_operation(f"保存笔记: {note.title[:30] if note.title else '无标题'}"):
            try:
                conn = self._get_connection()
                cursor = conn.cursor()
                
                entities_json = json.dumps(note.entities, ensure_ascii=False) if note.entities else json.dumps([])
                embedding_json = json.dumps(note.embedding) if note.embedding else None
                
                current_time = datetime.now().isoformat()
                
                if note.id:
                    cursor.execute('''
                    UPDATE notes 
                    SET title=?, content=?, updated_at=?, entities=?, embedding=?
                    WHERE id=?
                    ''', (note.title, note.content, current_time, 
                          entities_json, embedding_json, note.id))
                    note_id = note.id
                    self.logger.info(f"更新笔记 ID={note_id}")
                else:
                    cursor.execute('''
                    INSERT INTO notes (title, content, created_at, updated_at, entities, embedding)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ''', (note.title, note.content, current_time, current_time,
                          entities_json, embedding_json))
                    note_id = cursor.lastrowid
                    self.logger.info(f"创建新笔记 ID={note_id}")
                
                if self._transaction_state != TransactionState.ACTIVE:
                    conn.commit()
                
                return note_id
                
            except sqlite3.IntegrityError as e:
                self.logger.error(f"数据完整性错误: {str(e)}", exc_info=True)
                raise DatabaseError(
                    f"保存笔记失败，数据完整性错误: {str(e)}",
                    error_type="IntegrityError",
                    original_error=e
                )
            except sqlite3.Error as e:
                self.logger.error(f"数据库错误: {str(e)}", exc_info=True)
                raise DatabaseError(
                    f"保存笔记失败: {str(e)}",
                    error_type="DatabaseError",
                    original_error=e
                )
            except Exception as e:
                self.logger.error(f"保存笔记时发生未知错误: {str(e)}", exc_info=True)
                raise DatabaseError(
                    f"保存笔记时发生未知错误: {str(e)}",
                    error_type="UnknownError",
                    original_error=e
                )
    
    def get_note(self, note_id: int) -> Optional[Note]:
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            cursor.execute('SELECT * FROM notes WHERE id=?', (note_id,))
            row = cursor.fetchone()
            
            if row:
                return self._row_to_note(row)
            return None
            
        except Exception as e:
            self.logger.error(f"获取笔记 ID={note_id} 失败: {str(e)}", exc_info=True)
            return None
    
    def get_all_notes(self) -> List[Note]:
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            cursor.execute('SELECT * FROM notes ORDER BY created_at DESC')
            rows = cursor.fetchall()
            
            notes = []
            for row in rows:
                try:
                    note = self._row_to_note(row)
                    notes.append(note)
                except Exception as e:
                    self.logger.warning(f"解析笔记行失败: {str(e)}")
            
            return notes
            
        except Exception as e:
            self.logger.error(f"获取所有笔记失败: {str(e)}", exc_info=True)
            return []
    
    def _row_to_note(self, row: sqlite3.Row) -> Note:
        try:
            entities = json.loads(row['entities']) if row['entities'] else []
        except (json.JSONDecodeError, TypeError):
            entities = []
            self.logger.warning(f"笔记 ID={row['id']} 的entities字段解析失败，使用空列表")
        
        try:
            embedding = json.loads(row['embedding']) if row['embedding'] else None
        except (json.JSONDecodeError, TypeError):
            embedding = None
            self.logger.warning(f"笔记 ID={row['id']} 的embedding字段解析失败，使用None")
        
        try:
            created_at = datetime.fromisoformat(row['created_at'])
        except (ValueError, TypeError):
            created_at = datetime.now()
            self.logger.warning(f"笔记 ID={row['id']} 的created_at字段解析失败，使用当前时间")
        
        try:
            updated_at = datetime.fromisoformat(row['updated_at'])
        except (ValueError, TypeError):
            updated_at = created_at
            self.logger.warning(f"笔记 ID={row['id']} 的updated_at字段解析失败，使用创建时间")
        
        return Note(
            id=row['id'],
            title=row['title'],
            content=row['content'],
            created_at=created_at,
            updated_at=updated_at,
            entities=entities,
            embedding=embedding
        )
    
    def save_entity(self, entity: Entity) -> int:
        with self.logger.log_operation(f"保存实体: {entity.name}"):
            try:
                conn = self._get_connection()
                cursor = conn.cursor()
                
                try:
                    cursor.execute('''
                    INSERT INTO entities (name, entity_type, first_mentioned, note_count)
                    VALUES (?, ?, ?, ?)
                    ''', (entity.name, entity.entity_type, 
                          entity.first_mentioned.isoformat(), entity.note_count))
                    entity_id = cursor.lastrowid
                    self.logger.debug(f"创建新实体: {entity.name}")
                except sqlite3.IntegrityError:
                    cursor.execute('''
                    UPDATE entities SET note_count = note_count + 1 WHERE name=?
                    ''', (entity.name,))
                    cursor.execute('SELECT id FROM entities WHERE name=?', (entity.name,))
                    result = cursor.fetchone()
                    entity_id = result['id'] if result else None
                    self.logger.debug(f"更新实体计数: {entity.name}")
                
                if self._transaction_state != TransactionState.ACTIVE:
                    conn.commit()
                
                return entity_id if entity_id is not None else 0
                
            except Exception as e:
                self.logger.error(f"保存实体失败: {str(e)}", exc_info=True)
                raise DatabaseError(
                    f"保存实体失败: {str(e)}",
                    error_type="DatabaseError",
                    original_error=e
                )
    
    def get_entity(self, name: str) -> Optional[Entity]:
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            cursor.execute('SELECT * FROM entities WHERE name=?', (name,))
            row = cursor.fetchone()
            
            if row:
                return Entity(
                    id=row['id'],
                    name=row['name'],
                    entity_type=row['entity_type'],
                    first_mentioned=datetime.fromisoformat(row['first_mentioned']),
                    note_count=row['note_count']
                )
            return None
            
        except Exception as e:
            self.logger.error(f"获取实体 {name} 失败: {str(e)}", exc_info=True)
            return None
    
    def get_all_entities(self) -> List[Entity]:
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            cursor.execute('SELECT * FROM entities')
            rows = cursor.fetchall()
            
            entities = []
            for row in rows:
                try:
                    entity = Entity(
                        id=row['id'],
                        name=row['name'],
                        entity_type=row['entity_type'],
                        first_mentioned=datetime.fromisoformat(row['first_mentioned']),
                        note_count=row['note_count']
                    )
                    entities.append(entity)
                except Exception as e:
                    self.logger.warning(f"解析实体行失败: {str(e)}")
            
            return entities
            
        except Exception as e:
            self.logger.error(f"获取所有实体失败: {str(e)}", exc_info=True)
            return []
    
    def save_relation(self, relation: Relation) -> int:
        with self.logger.log_operation(f"保存关系: {relation.source_entity} -> {relation.target_entity}"):
            try:
                conn = self._get_connection()
                cursor = conn.cursor()
                
                created_at_str = relation.created_at.isoformat() if relation.created_at else datetime.now().isoformat()
                
                try:
                    cursor.execute('''
                    INSERT INTO relations (source_entity, target_entity, relation_type, note_id, confidence, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ''', (relation.source_entity, relation.target_entity, relation.relation_type,
                          relation.note_id, relation.confidence, created_at_str))
                    relation_id = cursor.lastrowid
                    self.logger.debug(f"创建新关系: {relation.source_entity} --[{relation.relation_type}]--> {relation.target_entity}")
                except sqlite3.IntegrityError:
                    cursor.execute('''
                    UPDATE relations SET confidence = MAX(confidence, ?)
                    WHERE source_entity=? AND target_entity=? AND relation_type=? AND note_id=?
                    ''', (relation.confidence, relation.source_entity, relation.target_entity,
                          relation.relation_type, relation.note_id))
                    cursor.execute('''
                    SELECT id FROM relations 
                    WHERE source_entity=? AND target_entity=? AND relation_type=? AND note_id=?
                    ''', (relation.source_entity, relation.target_entity, relation.relation_type, relation.note_id))
                    result = cursor.fetchone()
                    relation_id = result['id'] if result else None
                    self.logger.debug(f"更新关系置信度: {relation.source_entity} -> {relation.target_entity}")
                
                if self._transaction_state != TransactionState.ACTIVE:
                    conn.commit()
                
                return relation_id if relation_id is not None else 0
                
            except Exception as e:
                self.logger.error(f"保存关系失败: {str(e)}", exc_info=True)
                raise DatabaseError(
                    f"保存关系失败: {str(e)}",
                    error_type="DatabaseError",
                    original_error=e
                )
    
    def get_relations_for_entity(self, entity_name: str) -> List[Relation]:
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            cursor.execute('''
            SELECT * FROM relations 
            WHERE source_entity=? OR target_entity=?
            ORDER BY confidence DESC
            ''', (entity_name, entity_name))
            rows = cursor.fetchall()
            
            relations = []
            for row in rows:
                try:
                    relation = self._row_to_relation(row)
                    relations.append(relation)
                except Exception as e:
                    self.logger.warning(f"解析关系行失败: {str(e)}")
            
            return relations
            
        except Exception as e:
            self.logger.error(f"获取实体 {entity_name} 的关系失败: {str(e)}", exc_info=True)
            return []
    
    def get_all_relations(self) -> List[Relation]:
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            cursor.execute('SELECT * FROM relations')
            rows = cursor.fetchall()
            
            relations = []
            for row in rows:
                try:
                    relation = self._row_to_relation(row)
                    relations.append(relation)
                except Exception as e:
                    self.logger.warning(f"解析关系行失败: {str(e)}")
            
            return relations
            
        except Exception as e:
            self.logger.error(f"获取所有关系失败: {str(e)}", exc_info=True)
            return []
    
    def _row_to_relation(self, row: sqlite3.Row) -> Relation:
        try:
            created_at = datetime.fromisoformat(row['created_at'])
        except (ValueError, TypeError):
            created_at = datetime.now()
        
        return Relation(
            id=row['id'],
            source_entity=row['source_entity'],
            target_entity=row['target_entity'],
            relation_type=row['relation_type'],
            note_id=row['note_id'],
            confidence=row['confidence'],
            created_at=created_at
        )
    
    def search_notes_by_entity(self, entity_name: str) -> List[Note]:
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            cursor.execute('''
            SELECT DISTINCT n.* FROM notes n
            WHERE n.entities LIKE ?
            ''', (f'%{entity_name}%',))
            rows = cursor.fetchall()
            
            notes = []
            for row in rows:
                try:
                    note = self._row_to_note(row)
                    if entity_name in note.entities:
                        notes.append(note)
                except Exception as e:
                    self.logger.warning(f"解析笔记行失败: {str(e)}")
            
            return notes
            
        except Exception as e:
            self.logger.error(f"按实体搜索笔记失败: {str(e)}", exc_info=True)
            return []
    
    def save_note_with_entities_and_relations(
        self,
        note: Note,
        entities: List[Entity],
        relations: List[Relation]
    ) -> Tuple[bool, str]:
        try:
            with self.transaction():
                note_id = self.save_note(note)
                note.id = note_id
                
                for entity in entities:
                    self.save_entity(entity)
                
                for relation in relations:
                    relation.note_id = note_id
                    self.save_relation(relation)
            
            self.logger.info(f"原子保存笔记成功: ID={note_id}")
            return True, "保存成功"
            
        except DatabaseError as e:
            self.logger.error(f"原子保存笔记失败: {e.message}", exc_info=True)
            return False, e.message
        except Exception as e:
            self.logger.error(f"原子保存笔记时发生未知错误: {str(e)}", exc_info=True)
            return False, f"保存失败: {str(e)}"
    
    def close(self):
        try:
            if self._connection_pool:
                self._connection_pool.close_all()
            self.logger.info("数据库连接已关闭")
        except Exception as e:
            self.logger.error(f"关闭数据库时发生错误: {str(e)}", exc_info=True)
    
    def __del__(self):
        try:
            self.close()
        except:
            pass
