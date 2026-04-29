import sqlite3
import json
from datetime import datetime
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, asdict


@dataclass
class Note:
    id: Optional[int]
    title: str
    content: str
    created_at: datetime
    updated_at: datetime
    entities: List[str]
    embedding: Optional[List[float]] = None


@dataclass
class Entity:
    id: Optional[int]
    name: str
    entity_type: str
    first_mentioned: datetime
    note_count: int = 1


@dataclass
class Relation:
    id: Optional[int]
    source_entity: str
    target_entity: str
    relation_type: str
    note_id: int
    confidence: float
    created_at: datetime


class DatabaseManager:
    def __init__(self, db_path: str = "knowledge_notes.db"):
        self.db_path = db_path
        self._init_database()
    
    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn
    
    def _init_database(self):
        conn = self._get_connection()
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
        
        cursor.execute('''
        CREATE INDEX IF NOT EXISTS idx_relations_source 
        ON relations(source_entity)
        ''')
        
        cursor.execute('''
        CREATE INDEX IF NOT EXISTS idx_relations_target 
        ON relations(target_entity)
        ''')
        
        cursor.execute('''
        CREATE INDEX IF NOT EXISTS idx_entities_name 
        ON entities(name)
        ''')
        
        conn.commit()
        conn.close()
    
    def save_note(self, note: Note) -> int:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        entities_json = json.dumps(note.entities)
        embedding_json = json.dumps(note.embedding) if note.embedding else None
        
        if note.id:
            cursor.execute('''
            UPDATE notes 
            SET title=?, content=?, updated_at=?, entities=?, embedding=?
            WHERE id=?
            ''', (note.title, note.content, datetime.now(), 
                  entities_json, embedding_json, note.id))
            note_id = note.id
        else:
            cursor.execute('''
            INSERT INTO notes (title, content, created_at, updated_at, entities, embedding)
            VALUES (?, ?, ?, ?, ?, ?)
            ''', (note.title, note.content, datetime.now(), datetime.now(),
                  entities_json, embedding_json))
            note_id = cursor.lastrowid
        
        conn.commit()
        conn.close()
        return note_id
    
    def get_note(self, note_id: int) -> Optional[Note]:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM notes WHERE id=?', (note_id,))
        row = cursor.fetchone()
        
        conn.close()
        
        if row:
            return self._row_to_note(row)
        return None
    
    def get_all_notes(self) -> List[Note]:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM notes ORDER BY created_at DESC')
        rows = cursor.fetchall()
        
        conn.close()
        
        return [self._row_to_note(row) for row in rows]
    
    def _row_to_note(self, row: sqlite3.Row) -> Note:
        entities = json.loads(row['entities']) if row['entities'] else []
        embedding = json.loads(row['embedding']) if row['embedding'] else None
        
        return Note(
            id=row['id'],
            title=row['title'],
            content=row['content'],
            created_at=datetime.fromisoformat(row['created_at']),
            updated_at=datetime.fromisoformat(row['updated_at']),
            entities=entities,
            embedding=embedding
        )
    
    def save_entity(self, entity: Entity) -> int:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        try:
            cursor.execute('''
            INSERT INTO entities (name, entity_type, first_mentioned, note_count)
            VALUES (?, ?, ?, ?)
            ''', (entity.name, entity.entity_type, entity.first_mentioned, entity.note_count))
            entity_id = cursor.lastrowid
        except sqlite3.IntegrityError:
            cursor.execute('''
            UPDATE entities SET note_count = note_count + 1 WHERE name=?
            ''', (entity.name,))
            cursor.execute('SELECT id FROM entities WHERE name=?', (entity.name,))
            entity_id = cursor.fetchone()['id']
        
        conn.commit()
        conn.close()
        return entity_id
    
    def get_entity(self, name: str) -> Optional[Entity]:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM entities WHERE name=?', (name,))
        row = cursor.fetchone()
        
        conn.close()
        
        if row:
            return Entity(
                id=row['id'],
                name=row['name'],
                entity_type=row['entity_type'],
                first_mentioned=datetime.fromisoformat(row['first_mentioned']),
                note_count=row['note_count']
            )
        return None
    
    def get_all_entities(self) -> List[Entity]:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM entities')
        rows = cursor.fetchall()
        
        conn.close()
        
        return [Entity(
            id=row['id'],
            name=row['name'],
            entity_type=row['entity_type'],
            first_mentioned=datetime.fromisoformat(row['first_mentioned']),
            note_count=row['note_count']
        ) for row in rows]
    
    def save_relation(self, relation: Relation) -> int:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        try:
            cursor.execute('''
            INSERT INTO relations (source_entity, target_entity, relation_type, note_id, confidence, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ''', (relation.source_entity, relation.target_entity, relation.relation_type,
                  relation.note_id, relation.confidence, relation.created_at))
            relation_id = cursor.lastrowid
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
        
        conn.commit()
        conn.close()
        return relation_id
    
    def get_relations_for_entity(self, entity_name: str) -> List[Relation]:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
        SELECT * FROM relations 
        WHERE source_entity=? OR target_entity=?
        ORDER BY confidence DESC
        ''', (entity_name, entity_name))
        rows = cursor.fetchall()
        
        conn.close()
        
        return [self._row_to_relation(row) for row in rows]
    
    def get_all_relations(self) -> List[Relation]:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM relations')
        rows = cursor.fetchall()
        
        conn.close()
        
        return [self._row_to_relation(row) for row in rows]
    
    def _row_to_relation(self, row: sqlite3.Row) -> Relation:
        return Relation(
            id=row['id'],
            source_entity=row['source_entity'],
            target_entity=row['target_entity'],
            relation_type=row['relation_type'],
            note_id=row['note_id'],
            confidence=row['confidence'],
            created_at=datetime.fromisoformat(row['created_at'])
        )
    
    def search_notes_by_entity(self, entity_name: str) -> List[Note]:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
        SELECT DISTINCT n.* FROM notes n
        WHERE n.entities LIKE ?
        ''', (f'%{entity_name}%',))
        rows = cursor.fetchall()
        
        conn.close()
        
        notes = []
        for row in rows:
            note = self._row_to_note(row)
            if entity_name in note.entities:
                notes.append(note)
        
        return notes
