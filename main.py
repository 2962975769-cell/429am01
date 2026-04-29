#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智能知识图谱笔记系统
基于轻量级知识图谱的智能笔记系统

功能特性:
- 自动解析自然语言笔记，提取实体和关系
- 动态构建知识网络
- 语义相似度算法实现跨笔记智能关联推荐
- NetworkX+PyQt5可视化图谱
- 颜色编码标记知识密度薄弱区
- 全本地化SQLite存储
"""

import sys
import os

src_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src')
sys.path.insert(0, src_path)


def print_welcome():
    print("=" * 60)
    print("      智能知识图谱笔记系统 v1.0")
    print("=" * 60)
    print()
    print("功能特性:")
    print("  ✓ 自动解析自然语言，提取实体和关系")
    print("  ✓ 动态构建知识图谱网络")
    print("  ✓ Sentence-BERT语义相似度推荐")
    print("  ✓ 交互式可视化图谱 (NetworkX + PyQt5)")
    print("  ✓ 颜色编码标记知识密度薄弱区")
    print("  ✓ 全本地化SQLite数据存储")
    print()
    print("使用场景示例:")
    print("  当输入: '量子纠缠影响加密安全'")
    print("  系统自动关联: Shor算法、后量子密码学等节点")
    print()
    print("=" * 60)
    print()


def initialize_demo_data():
    try:
        from src.database import DatabaseManager, Note, Entity, Relation
        from datetime import datetime
        
        db = DatabaseManager()
        
        notes = db.get_all_notes()
        if notes:
            print("检测到现有数据，跳过演示数据初始化")
            return
        
        print("正在初始化演示数据...")
        
        demo_notes = [
            {
                "title": "量子计算基础",
                "content": "量子计算利用量子力学原理进行信息处理。量子比特可以处于叠加态，同时表示0和1。量子门用于操作量子比特的状态。量子测量会导致量子态坍缩到确定的状态。",
                "entities": ["量子计算", "量子比特", "量子叠加", "量子门", "量子测量"]
            },
            {
                "title": "Shor算法原理",
                "content": "Shor算法是一种量子算法，能够在多项式时间内对大数进行质因数分解。这对传统的RSA加密系统构成了严重威胁。Shor算法利用量子傅里叶变换和量子并行性来实现高效计算。",
                "entities": ["Shor算法", "RSA加密", "质因数分解", "量子傅里叶变换", "量子并行性"]
            },
            {
                "title": "后量子密码学概述",
                "content": "后量子密码学（PQC）旨在开发能够抵御量子计算机攻击的加密系统。NIST正在标准化后量子密码算法。主要候选方案包括基于格的密码学、基于哈希的密码学、基于代码的密码学和多元多项式密码学。",
                "entities": ["后量子密码学", "NIST", "基于格的密码学", "基于哈希的密码学", "量子安全"]
            },
            {
                "title": "加密安全基础",
                "content": "加密安全是信息安全的核心领域。对称加密和非对称加密是两种主要的加密方式。数字签名用于验证数据完整性和身份认证。密钥管理是加密系统安全的关键环节。",
                "entities": ["加密安全", "对称加密", "非对称加密", "数字签名", "密钥管理"]
            }
        ]
        
        for note_data in demo_notes:
            note = Note(
                id=None,
                title=note_data["title"],
                content=note_data["content"],
                created_at=datetime.now(),
                updated_at=datetime.now(),
                entities=note_data["entities"],
                embedding=None
            )
            note_id = db.save_note(note)
            
            for entity in note_data["entities"]:
                db_entity = Entity(
                    id=None,
                    name=entity,
                    entity_type="DOMAIN_QUANTUM" if "量子" in entity or "Shor" in entity else "DOMAIN_CRYPTO",
                    first_mentioned=datetime.now(),
                    note_count=1
                )
                db.save_entity(db_entity)
        
        demo_relations = [
            ("Shor算法", "RSA加密", "威胁", 0.9),
            ("Shor算法", "量子计算", "基于", 0.95),
            ("后量子密码学", "Shor算法", "抵御", 0.85),
            ("后量子密码学", "加密安全", "保护", 0.9),
            ("量子计算", "量子比特", "使用", 0.95),
            ("RSA加密", "加密安全", "属于", 0.8),
            ("量子叠加", "量子比特", "特性", 0.9),
            ("量子傅里叶变换", "Shor算法", "组成", 0.85)
        ]
        
        notes = db.get_all_notes()
        note_id_map = {n.title: n.id for n in notes}
        
        for source, target, rel_type, confidence in demo_relations:
            for note in notes:
                if source in note.entities and target in note.entities:
                    relation = Relation(
                        id=None,
                        source_entity=source,
                        target_entity=target,
                        relation_type=rel_type,
                        note_id=note.id,
                        confidence=confidence,
                        created_at=datetime.now()
                    )
                    db.save_relation(relation)
                    break
        
        print("演示数据初始化完成！")
        print(f"  - 创建了 {len(demo_notes)} 条示例笔记")
        print(f"  - 创建了约 {len(demo_relations)} 个知识关系")
        print()
        
    except Exception as e:
        print(f"演示数据初始化警告: {e}")
        print("将继续启动应用...")
        print()


def run_gui():
    try:
        from src.gui import run_app
        run_app()
    except ImportError as e:
        print(f"错误: 无法导入GUI模块 - {e}")
        print("请确保已安装所有依赖: pip install -r requirements.txt")
        sys.exit(1)
    except Exception as e:
        print(f"GUI运行错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


def main():
    print_welcome()
    
    import argparse
    parser = argparse.ArgumentParser(description='智能知识图谱笔记系统')
    parser.add_argument('--no-demo', action='store_true', help='不加载演示数据')
    parser.add_argument('--cli', action='store_true', help='运行命令行模式（测试用）')
    
    args = parser.parse_args()
    
    if not args.no_demo:
        initialize_demo_data()
    
    if args.cli:
        run_cli_demo()
    else:
        print("正在启动GUI应用...")
        print()
        run_gui()


def run_cli_demo():
    print("=== 命令行演示模式 ===")
    print()
    
    try:
        from src.database import DatabaseManager
        from src.nlp_parser import NLPParser
        from src.semantic_similarity import SemanticSimilarity
        from src.recommendation import IntelligentRecommender
        
        db = DatabaseManager()
        nlp = NLPParser()
        semantic = SemanticSimilarity()
        recommender = IntelligentRecommender(db, semantic, nlp)
        
        test_inputs = [
            "量子纠缠影响加密安全",
            "后量子密码学如何抵抗Shor算法的攻击",
            "RSA加密的安全性依赖于大数分解难题"
        ]
        
        for test_input in test_inputs:
            print(f"测试输入: \"{test_input}\"")
            print("-" * 50)
            
            entities, relations = nlp.parse_note("测试", test_input)
            
            print(f"提取的实体 ({len(entities)}个):")
            for ent in entities:
                print(f"  - {ent.text} ({ent.label})")
            
            if relations:
                print(f"\n提取的关系 ({len(relations)}个):")
                for rel in relations:
                    print(f"  - {rel.subject} --[{rel.predicate}]--> {rel.object_} (置信度: {rel.confidence:.0%})")
            
            entity_names = [e.text for e in entities]
            
            if entity_names:
                print(f"\n智能推荐:")
                recommendations = recommender.get_context_aware_recommendation(
                    test_input, entity_names
                )
                
                related_notes = recommendations.get('related_notes', [])
                if related_notes:
                    print(f"  相关笔记 ({len(related_notes)}条):")
                    for note in related_notes[:3]:
                        print(f"    - [{note.match_type}] {note.title} (相关度: {note.relevance_score:.0%})")
                
                related_entities = recommendations.get('related_entities', {})
                weak_areas = related_entities.get('weak_areas', [])
                strong_ents = related_entities.get('strong_connections', [])
                
                if weak_areas:
                    print(f"\n  ⚠ 知识薄弱区:")
                    for ent in weak_areas[:3]:
                        print(f"    - {ent.entity_name} ({ent.suggestion})")
                
                if strong_ents:
                    print(f"\n  🔗 强关联实体:")
                    for ent in strong_ents[:3]:
                        print(f"    - {ent.entity_name} (相关度: {ent.relevance_score:.0%})")
            
            print("\n" + "=" * 50 + "\n")
        
        stats = recommender.kg.get_statistics()
        print("知识图谱统计:")
        print(f"  节点数: {stats['node_count']}")
        print(f"  边数: {stats['edge_count']}")
        print(f"  知识薄弱区: {stats['weak_areas']}")
        print(f"  社群数: {stats['clusters']}")
        
    except Exception as e:
        print(f"命令行演示错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
