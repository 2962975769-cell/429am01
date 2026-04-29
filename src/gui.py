import sys
from typing import List, Dict, Optional
from datetime import datetime

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTextEdit, QLabel, QPushButton, QSplitter, QListWidget,
    QListWidgetItem, QGroupBox, QScrollArea, QFrame, QMessageBox,
    QTabWidget, QTableWidget, QTableWidgetItem, QHeaderView
)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QFont, QColor, QPalette

import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import networkx as nx

from .database import DatabaseManager, Note, Entity, Relation
from .nlp_parser import NLPParser
from .semantic_similarity import SemanticSimilarity
from .knowledge_graph import KnowledgeGraph, NodeInfo
from .recommendation import IntelligentRecommender, RecommendationResult, EntityRecommendation


class GraphCanvas(FigureCanvas):
    node_clicked = pyqtSignal(str)
    
    def __init__(self, parent=None, width=10, height=8, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = self.fig.add_subplot(111)
        super(GraphCanvas, self).__init__(self.fig)
        
        self.kg: Optional[KnowledgeGraph] = None
        self.pos = None
        self.node_positions = {}
        self._highlighted_node = None
        
        self.fig.patch.set_facecolor('#f5f5f5')
        self.axes.set_facecolor('#f5f5f5')
        self.axes.axis('off')
        
        self.mpl_connect('button_press_event', self._on_click)
    
    def set_graph(self, kg: KnowledgeGraph):
        self.kg = kg
        self._draw_graph()
    
    def _draw_graph(self):
        self.axes.clear()
        
        if not self.kg or not self.kg.graph.nodes():
            self.axes.text(0.5, 0.5, '暂无知识图谱数据\n请先添加笔记', 
                          fontsize=14, ha='center', va='center', color='#888888')
            self.draw()
            return
        
        G = self.kg.graph.to_undirected()
        
        if len(G.nodes()) > 1:
            try:
                self.pos = nx.spring_layout(G, k=2, iterations=100, seed=42)
            except:
                self.pos = nx.circular_layout(G)
        else:
            self.pos = {node: (0.5, 0.5) for node in G.nodes()}
        
        self.node_positions = self.pos.copy()
        
        node_colors = []
        node_sizes = []
        node_labels = {}
        
        for node in G.nodes():
            color = self.kg.get_node_color(node)
            node_colors.append(color)
            
            size = self.kg.get_node_size(node)
            node_sizes.append(size)
            
            node_labels[node] = node
        
        edge_weights = []
        for u, v, data in G.edges(data=True):
            weight = data.get('weight', 1.0)
            edge_weights.append(weight * 2 + 0.5)
        
        nx.draw_networkx_nodes(
            G, self.pos,
            node_color=node_colors,
            node_size=node_sizes,
            alpha=0.85,
            ax=self.axes
        )
        
        nx.draw_networkx_edges(
            G, self.pos,
            width=edge_weights,
            alpha=0.5,
            edge_color='#666666',
            ax=self.axes
        )
        
        nx.draw_networkx_labels(
            G, self.pos,
            labels=node_labels,
            font_size=9,
            font_weight='bold',
            ax=self.axes
        )
        
        edge_labels = {}
        for (source, target), edges in self.kg.edge_info.items():
            if edges:
                rel_types = set(e.relation_type for e in edges)
                edge_labels[(source, target)] = ", ".join(list(rel_types)[:2])
        
        if edge_labels:
            try:
                nx.draw_networkx_edge_labels(
                    G, self.pos,
                    edge_labels=edge_labels,
                    font_size=7,
                    font_color='#555555',
                    ax=self.axes
                )
            except:
                pass
        
        self.axes.axis('off')
        self.fig.tight_layout()
        self.draw()
    
    def _on_click(self, event):
        if event.inaxes != self.axes or not self.kg:
            return
        
        click_x, click_y = event.xdata, event.ydata
        if click_x is None or click_y is None:
            return
        
        for node, (pos_x, pos_y) in self.node_positions.items():
            dist = ((click_x - pos_x) ** 2 + (click_y - pos_y) ** 2) ** 0.5
            
            if node in self.kg.node_info:
                node_size = self.kg.get_node_size(node)
                threshold = (node_size / 300) * 0.15
            else:
                threshold = 0.1
            
            if dist < threshold:
                self._highlight_node(node)
                self.node_clicked.emit(node)
                return
    
    def _highlight_node(self, node_name: str):
        if node_name == self._highlighted_node:
            return
        
        self._highlighted_node = node_name
        self._draw_graph()
    
    def highlight_path(self, nodes: List[str]):
        if not self.kg:
            return
        
        self.axes.clear()
        G = self.kg.graph.to_undirected()
        
        if not self.pos:
            if len(G.nodes()) > 1:
                self.pos = nx.spring_layout(G, k=2, iterations=100, seed=42)
            else:
                self.pos = {node: (0.5, 0.5) for node in G.nodes()}
        
        path_edges = []
        for i in range(len(nodes) - 1):
            if G.has_edge(nodes[i], nodes[i+1]):
                path_edges.append((nodes[i], nodes[i+1]))
        
        non_path_nodes = [n for n in G.nodes() if n not in nodes]
        non_path_edges = [e for e in G.edges() if e not in path_edges and (e[1], e[0]) not in path_edges]
        
        if non_path_nodes:
            nx.draw_networkx_nodes(
                G, self.pos,
                nodelist=non_path_nodes,
                node_color='#cccccc',
                node_size=200,
                alpha=0.3,
                ax=self.axes
            )
        
        if nodes:
            node_colors = [self.kg.get_node_color(n) if n in self.kg.node_info else '#FFD93D' for n in nodes]
            node_sizes = [self.kg.get_node_size(n) * 1.5 if n in self.kg.node_info else 500 for n in nodes]
            
            nx.draw_networkx_nodes(
                G, self.pos,
                nodelist=nodes,
                node_color=node_colors,
                node_size=node_sizes,
                alpha=1.0,
                ax=self.axes
            )
        
        if non_path_edges:
            nx.draw_networkx_edges(
                G, self.pos,
                edgelist=non_path_edges,
                width=0.5,
                alpha=0.2,
                ax=self.axes
            )
        
        if path_edges:
            nx.draw_networkx_edges(
                G, self.pos,
                edgelist=path_edges,
                width=3,
                alpha=0.9,
                edge_color='#FF6B6B',
                ax=self.axes
            )
        
        all_labels = {n: n for n in G.nodes()}
        nx.draw_networkx_labels(
            G, self.pos,
            labels=all_labels,
            font_size=9,
            ax=self.axes
        )
        
        self.axes.axis('off')
        self.draw()
    
    def get_legend_info(self) -> Dict[str, str]:
        return {
            '#FF6B6B': '知识薄弱区',
            '#96CEB4': '低密度节点',
            '#45B7D1': '中密度节点',
            '#4ECDC4': '高密度节点'
        }


class MainWindow(QMainWindow):
    def __init__(self):
        super(MainWindow, self).__init__()
        
        self.setWindowTitle("智能知识图谱笔记系统")
        self.setGeometry(100, 100, 1400, 900)
        
        self._init_components()
        self._create_ui()
        self._connect_signals()
    
    def _init_components(self):
        self.db = DatabaseManager("knowledge_notes.db")
        self.nlp_parser = NLPParser()
        self.semantic_sim = SemanticSimilarity()
        self.recommender = IntelligentRecommender(self.db, self.semantic_sim, self.nlp_parser)
        
        self.current_note_id: Optional[int] = None
        self._auto_save_timer = QTimer()
        self._auto_save_timer.setSingleShot(True)
    
    def _create_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QHBoxLayout(central_widget)
        
        left_splitter = QSplitter(Qt.Vertical)
        
        notes_group = QGroupBox("笔记列表")
        notes_layout = QVBoxLayout(notes_group)
        
        self.notes_list = QListWidget()
        self.notes_list.itemClicked.connect(self._on_note_selected)
        notes_layout.addWidget(self.notes_list)
        
        notes_btn_layout = QHBoxLayout()
        self.new_note_btn = QPushButton("新建笔记")
        self.delete_note_btn = QPushButton("删除笔记")
        notes_btn_layout.addWidget(self.new_note_btn)
        notes_btn_layout.addWidget(self.delete_note_btn)
        notes_layout.addLayout(notes_btn_layout)
        
        left_splitter.addWidget(notes_group)
        
        stats_group = QGroupBox("知识图谱统计")
        stats_layout = QVBoxLayout(stats_group)
        
        self.stats_table = QTableWidget()
        self.stats_table.setColumnCount(2)
        self.stats_table.setHorizontalHeaderLabels(["项目", "数值"])
        self.stats_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.stats_table.setEditTriggers(QTableWidget.NoEditTriggers)
        stats_layout.addWidget(self.stats_table)
        
        self.weak_areas_label = QLabel("知识薄弱区: 无")
        self.weak_areas_label.setStyleSheet("color: #FF6B6B; font-weight: bold;")
        stats_layout.addWidget(self.weak_areas_label)
        
        legend_group = QGroupBox("图例说明")
        legend_layout = QVBoxLayout(legend_group)
        
        legend_text = QLabel(
            '<span style="color: #FF6B6B;">■</span> 知识薄弱区<br>'
            '<span style="color: #96CEB4;">■</span> 低密度节点<br>'
            '<span style="color: #45B7D1;">■</span> 中密度节点<br>'
            '<span style="color: #4ECDC4;">■</span> 高密度节点'
        )
        legend_layout.addWidget(legend_text)
        stats_layout.addWidget(legend_group)
        
        left_splitter.addWidget(stats_group)
        left_splitter.setSizes([300, 200])
        
        main_layout.addWidget(left_splitter, 1)
        
        center_splitter = QSplitter(Qt.Vertical)
        
        editor_group = QGroupBox("笔记编辑器")
        editor_layout = QVBoxLayout(editor_group)
        
        toolbar_layout = QHBoxLayout()
        self.parse_btn = QPushButton("🔍 解析并构建图谱")
        self.parse_btn.setStyleSheet("font-weight: bold; background-color: #4ECDC4; color: white;")
        self.recommend_btn = QPushButton("💡 获取智能推荐")
        toolbar_layout.addWidget(self.parse_btn)
        toolbar_layout.addWidget(self.recommend_btn)
        toolbar_layout.addStretch()
        editor_layout.addLayout(toolbar_layout)
        
        title_label = QLabel("标题:")
        editor_layout.addWidget(title_label)
        
        self.title_edit = QTextEdit()
        self.title_edit.setMaximumHeight(50)
        self.title_edit.setPlaceholderText("输入笔记标题...")
        editor_layout.addWidget(self.title_edit)
        
        content_label = QLabel("内容:")
        editor_layout.addWidget(content_label)
        
        self.content_edit = QTextEdit()
        self.content_edit.setPlaceholderText("输入笔记内容，例如：\n量子纠缠影响加密安全\n\n系统将自动提取实体和关系，构建知识图谱...")
        self.content_edit.setMinimumHeight(150)
        editor_layout.addWidget(self.content_edit)
        
        entities_label = QLabel("提取的实体:")
        editor_layout.addWidget(entities_label)
        
        self.entities_display = QTextEdit()
        self.entities_display.setReadOnly(True)
        self.entities_display.setMaximumHeight(80)
        self.entities_display.setPlaceholderText("点击「解析并构建图谱」后显示提取的实体...")
        editor_layout.addWidget(self.entities_display)
        
        center_splitter.addWidget(editor_group)
        
        recommendations_group = QGroupBox("智能推荐")
        recommendations_layout = QVBoxLayout(recommendations_group)
        
        self.recommendations_tabs = QTabWidget()
        
        self.related_notes_list = QListWidget()
        self.related_notes_list.itemClicked.connect(self._on_recommended_note_clicked)
        self.recommendations_tabs.addTab(self.related_notes_list, "相关笔记")
        
        self.related_entities_list = QListWidget()
        self.related_entities_list.itemClicked.connect(self._on_recommended_entity_clicked)
        self.recommendations_tabs.addTab(self.related_entities_list, "关联实体")
        
        self.suggestions_text = QTextEdit()
        self.suggestions_text.setReadOnly(True)
        self.recommendations_tabs.addTab(self.suggestions_text, "智能建议")
        
        recommendations_layout.addWidget(self.recommendations_tabs)
        center_splitter.addWidget(recommendations_group)
        
        center_splitter.setSizes([350, 200])
        
        main_layout.addWidget(center_splitter, 2)
        
        right_group = QGroupBox("知识图谱")
        right_layout = QVBoxLayout(right_group)
        
        graph_toolbar = QHBoxLayout()
        self.refresh_graph_btn = QPushButton("🔄 刷新图谱")
        self.reset_view_btn = QPushButton("👁 重置视图")
        self.search_path_btn = QPushButton("🔗 查找路径")
        graph_toolbar.addWidget(self.refresh_graph_btn)
        graph_toolbar.addWidget(self.reset_view_btn)
        graph_toolbar.addWidget(self.search_path_btn)
        graph_toolbar.addStretch()
        right_layout.addLayout(graph_toolbar)
        
        self.graph_canvas = GraphCanvas(self, width=8, height=6)
        right_layout.addWidget(self.graph_canvas)
        
        node_info_group = QGroupBox("节点信息")
        node_info_layout = QVBoxLayout(node_info_group)
        
        self.node_info_text = QTextEdit()
        self.node_info_text.setReadOnly(True)
        self.node_info_text.setMaximumHeight(100)
        self.node_info_text.setPlaceholderText("点击图谱中的节点查看详情...")
        node_info_layout.addWidget(self.node_info_text)
        right_layout.addWidget(node_info_group)
        
        main_layout.addWidget(right_group, 3)
        
        left_splitter.setSizes([300, 200])
        
        self._refresh_notes_list()
        self._refresh_graph()
        self._refresh_statistics()
    
    def _connect_signals(self):
        self.new_note_btn.clicked.connect(self._new_note)
        self.delete_note_btn.clicked.connect(self._delete_note)
        self.parse_btn.clicked.connect(self._parse_and_save)
        self.recommend_btn.clicked.connect(self._get_recommendations)
        self.refresh_graph_btn.clicked.connect(self._refresh_graph)
        self.reset_view_btn.clicked.connect(self._reset_graph_view)
        self.search_path_btn.clicked.connect(self._search_path)
        self.graph_canvas.node_clicked.connect(self._on_node_clicked)
        
        self.content_edit.textChanged.connect(self._on_content_changed)
        self.title_edit.textChanged.connect(self._on_content_changed)
    
    def _on_content_changed(self):
        self._auto_save_timer.start(2000)
    
    def _new_note(self):
        self.current_note_id = None
        self.title_edit.clear()
        self.content_edit.clear()
        self.entities_display.clear()
        self.node_info_text.clear()
    
    def _delete_note(self):
        if self.current_note_id is None:
            QMessageBox.warning(self, "提示", "请先选择要删除的笔记")
            return
        
        reply = QMessageBox.question(
            self, "确认删除",
            f"确定要删除这条笔记吗？\n相关的知识图谱关联也将受到影响。",
            QMessageBox.Yes | QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            self._new_note()
            self._refresh_notes_list()
            self._refresh_graph()
            self._refresh_statistics()
    
    def _parse_and_save(self):
        title = self.title_edit.toPlainText().strip()
        content = self.content_edit.toPlainText().strip()
        
        if not title and not content:
            QMessageBox.warning(self, "提示", "请输入笔记标题或内容")
            return
        
        if not title:
            title = content[:50] + "..." if len(content) > 50 else content
        
        entities, relations = self.nlp_parser.parse_note(title, content)
        
        entity_names = [e.text for e in entities]
        
        embedding = self.semantic_sim.encode(f"{title}. {content}")
        embedding_list = embedding.tolist() if embedding is not None else None
        
        from datetime import datetime
        note = Note(
            id=self.current_note_id,
            title=title,
            content=content,
            created_at=datetime.now(),
            updated_at=datetime.now(),
            entities=entity_names,
            embedding=embedding_list
        )
        
        note_id = self.db.save_note(note)
        self.current_note_id = note_id
        
        for entity in entities:
            entity_type = self.nlp_parser.get_entity_type(entity.text)
            self.db.save_entity(Entity(
                id=None,
                name=entity.text,
                entity_type=entity_type,
                first_mentioned=datetime.now(),
                note_count=1
            ))
        
        self.recommender.add_note_to_graph(note, entities, relations)
        
        if entities:
            entities_text = "提取的实体:\n"
            for e in entities:
                entities_text += f"  • {e.text} ({e.label})\n"
            self.entities_display.setText(entities_text)
        else:
            self.entities_display.setText("未识别到命名实体")
        
        self._refresh_notes_list()
        self._refresh_graph()
        self._refresh_statistics()
        
        QMessageBox.information(self, "成功", f"笔记已保存并构建到知识图谱中！\n提取了 {len(entities)} 个实体，{len(relations)} 个关系")
    
    def _get_recommendations(self):
        title = self.title_edit.toPlainText().strip()
        content = self.content_edit.toPlainText().strip()
        
        if not title and not content:
            QMessageBox.warning(self, "提示", "请先输入笔记内容以获取推荐")
            return
        
        entities, _ = self.nlp_parser.parse_note(title, content)
        entity_names = [e.text for e in entities]
        
        recommendations = self.recommender.get_context_aware_recommendation(
            f"{title}. {content}", entity_names
        )
        
        self._display_recommended_notes(recommendations.get('related_notes', []))
        self._display_recommended_entities(recommendations.get('related_entities', {}))
        self._display_suggestions(recommendations)
    
    def _display_recommended_notes(self, notes: List[RecommendationResult]):
        self.related_notes_list.clear()
        
        if not notes:
            item = QListWidgetItem("暂无相关笔记推荐")
            item.setFlags(item.flags() & ~Qt.ItemIsSelectable)
            self.related_notes_list.addItem(item)
            return
        
        for note in notes:
            item_text = (
                f"📝 {note.title}\n"
                f"   相关度: {note.relevance_score:.1%} | {note.match_type}\n"
                f"   {note.recommendation_reason[:50]}..."
            )
            item = QListWidgetItem(item_text)
            item.setData(Qt.UserRole, note.note_id)
            
            if note.match_type == "强关联":
                item.setBackground(QColor("#E8F5E9"))
            elif note.match_type == "中等关联":
                item.setBackground(QColor("#FFF3E0"))
            
            self.related_notes_list.addItem(item)
    
    def _display_recommended_entities(self, entities: Dict):
        self.related_entities_list.clear()
        
        weak_areas = entities.get('weak_areas', [])
        strong_connections = entities.get('strong_connections', [])
        
        if weak_areas:
            header = QListWidgetItem("⚠️ 知识薄弱区 (建议补充):")
            header.setBackground(QColor("#FFEBEE"))
            header.setFlags(header.flags() & ~Qt.ItemIsSelectable)
            self.related_entities_list.addItem(header)
            
            for ent in weak_areas:
                item_text = (
                    f"🔴 {ent.entity_name}\n"
                    f"   相关度: {ent.relevance_score:.1%}\n"
                    f"   {ent.suggestion}"
                )
                item = QListWidgetItem(item_text)
                item.setData(Qt.UserRole, ent.entity_name)
                item.setBackground(QColor("#FFEBEE"))
                self.related_entities_list.addItem(item)
        
        if strong_connections:
            header = QListWidgetItem("🔗 强关联实体:")
            header.setBackground(QColor("#E3F2FD"))
            header.setFlags(header.flags() & ~Qt.ItemIsSelectable)
            self.related_entities_list.addItem(header)
            
            for ent in strong_connections:
                item_text = (
                    f"🟢 {ent.entity_name}\n"
                    f"   相关度: {ent.relevance_score:.1%}\n"
                    f"   {ent.suggestion}"
                )
                item = QListWidgetItem(item_text)
                item.setData(Qt.UserRole, ent.entity_name)
                self.related_entities_list.addItem(item)
        
        if not weak_areas and not strong_connections:
            item = QListWidgetItem("暂无关联实体推荐")
            item.setFlags(item.flags() & ~Qt.ItemIsSelectable)
            self.related_entities_list.addItem(item)
    
    def _display_suggestions(self, recommendations: Dict):
        suggestions = recommendations.get('suggested_actions', [])
        knowledge_gaps = recommendations.get('knowledge_gaps', [])
        
        text = "=== 智能建议 ===\n\n"
        
        if suggestions:
            text += "📌 建议行动:\n"
            for i, suggestion in enumerate(suggestions, 1):
                text += f"{i}. {suggestion}\n"
            text += "\n"
        
        if knowledge_gaps:
            text += "⚠️ 知识缺口分析:\n"
            for gap in knowledge_gaps[:5]:
                text += f"  • 实体: {gap['entity']}\n"
                text += f"    知识密度: {gap['knowledge_density']:.1%}\n"
                text += f"    建议: {gap['suggestion']}\n\n"
        
        if not suggestions and not knowledge_gaps:
            text += "当前知识网络状态良好，继续添加新笔记来扩展知识图谱！"
        
        self.suggestions_text.setText(text)
    
    def _on_note_selected(self, item: QListWidgetItem):
        note_id = item.data(Qt.UserRole)
        if note_id:
            note = self.db.get_note(note_id)
            if note:
                self.current_note_id = note.id
                self.title_edit.setPlainText(note.title)
                self.content_edit.setPlainText(note.content)
                
                if note.entities:
                    entities_text = "已存储的实体:\n"
                    for e in note.entities:
                        entities_text += f"  • {e}\n"
                    self.entities_display.setText(entities_text)
    
    def _on_recommended_note_clicked(self, item: QListWidgetItem):
        note_id = item.data(Qt.UserRole)
        if note_id:
            note = self.db.get_note(note_id)
            if note:
                self.current_note_id = note.id
                self.title_edit.setPlainText(note.title)
                self.content_edit.setPlainText(note.content)
                
                for i in range(self.notes_list.count()):
                    list_item = self.notes_list.item(i)
                    if list_item.data(Qt.UserRole) == note_id:
                        self.notes_list.setCurrentItem(list_item)
                        break
    
    def _on_recommended_entity_clicked(self, item: QListWidgetItem):
        entity_name = item.data(Qt.UserRole)
        if entity_name:
            self._highlight_entity(entity_name)
    
    def _on_node_clicked(self, node_name: str):
        if not self.recommender.kg or node_name not in self.recommender.kg.node_info:
            return
        
        ni = self.recommender.kg.node_info[node_name]
        
        info_text = f"节点: {node_name}\n"
        info_text += f"类型: {ni.entity_type}\n"
        info_text += f"知识密度: {ni.knowledge_density:.1%}\n"
        info_text += f"连接度: {ni.degree}\n"
        info_text += f"是否薄弱区: {'是' if ni.is_weak_area else '否'}\n"
        
        if ni.related_notes:
            info_text += f"出现在 {len(ni.related_notes)} 条笔记中"
        
        self.node_info_text.setText(info_text)
    
    def _highlight_entity(self, entity_name: str):
        normalized = self.recommender._normalize_entity(entity_name)
        
        if normalized in self.recommender.kg.graph:
            neighbors = list(self.recommender.kg.graph.neighbors(normalized))
            highlight_nodes = [normalized] + neighbors
            
            self.graph_canvas.highlight_path(highlight_nodes)
            
            self._on_node_clicked(normalized)
    
    def _search_path(self):
        items = [self.notes_list.item(i) for i in range(self.notes_list.count())]
        if len(items) < 2:
            QMessageBox.information(self, "提示", "需要至少两个实体才能查找路径")
            return
        
        all_nodes = list(self.recommender.kg.graph.nodes()) if self.recommender.kg else []
        
        if len(all_nodes) < 2:
            QMessageBox.information(self, "提示", "知识图谱中节点不足，无法查找路径")
            return
        
        if len(all_nodes) >= 2:
            source = all_nodes[0]
            target = all_nodes[-1]
            
            path = self.recommender.kg.find_path(source, target)
            
            if path:
                self.graph_canvas.highlight_path(path)
                
                path_text = " → ".join(path)
                QMessageBox.information(self, "找到路径", f"路径: {path_text}")
            else:
                QMessageBox.information(self, "未找到路径", f"在 {source} 和 {target} 之间没有找到路径")
    
    def _refresh_notes_list(self):
        self.notes_list.clear()
        
        notes = self.db.get_all_notes()
        
        if not notes:
            item = QListWidgetItem("暂无笔记，点击「新建笔记」开始")
            item.setFlags(item.flags() & ~Qt.ItemIsSelectable)
            self.notes_list.addItem(item)
            return
        
        for note in notes:
            entity_count = len(note.entities) if note.entities else 0
            item_text = (
                f"📝 {note.title[:30]}{'...' if len(note.title) > 30 else ''}\n"
                f"   实体数: {entity_count} | {note.created_at.strftime('%Y-%m-%d %H:%M')}"
            )
            item = QListWidgetItem(item_text)
            item.setData(Qt.UserRole, note.id)
            self.notes_list.addItem(item)
    
    def _refresh_graph(self):
        self.graph_canvas.set_graph(self.recommender.kg)
    
    def _reset_graph_view(self):
        self._refresh_graph()
        self.node_info_text.clear()
    
    def _refresh_statistics(self):
        stats = self.recommender.kg.get_statistics()
        
        self.stats_table.setRowCount(0)
        
        stat_items = [
            ("实体节点数", str(stats['node_count'])),
            ("关系边数", str(stats['edge_count'])),
            ("平均连接度", f"{stats['avg_degree']:.2f}"),
            ("知识社群数", str(stats['clusters'])),
            ("知识薄弱区", str(stats['weak_areas'])),
            ("核心节点数", str(stats['hub_nodes']))
        ]
        
        self.stats_table.setRowCount(len(stat_items))
        for i, (key, value) in enumerate(stat_items):
            self.stats_table.setItem(i, 0, QTableWidgetItem(key))
            self.stats_table.setItem(i, 1, QTableWidgetItem(value))
        
        weak_areas = self.recommender.kg.get_weak_areas()
        if weak_areas:
            weak_names = [w.name for w in weak_areas[:3]]
            self.weak_areas_label.setText(f"知识薄弱区: {', '.join(weak_names)}{'...' if len(weak_areas) > 3 else ''}")
        else:
            self.weak_areas_label.setText("知识薄弱区: 无")


def run_app():
    app = QApplication(sys.argv)
    
    app.setStyle('Fusion')
    
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(245, 245, 245))
    palette.setColor(QPalette.WindowText, Qt.black)
    palette.setColor(QPalette.Base, Qt.white)
    palette.setColor(QPalette.Text, Qt.black)
    palette.setColor(QPalette.Button, QColor(225, 225, 225))
    palette.setColor(QPalette.ButtonText, Qt.black)
    palette.setColor(QPalette.Highlight, QColor(78, 205, 196))
    palette.setColor(QPalette.HighlightedText, Qt.white)
    app.setPalette(palette)
    
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec_())


if __name__ == "__main__":
    run_app()
