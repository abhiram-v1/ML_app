from __future__ import annotations

import uuid
import random
from typing import Dict, List, Optional, Tuple

from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QGraphicsBlurEffect,
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsPathItem,
    QGraphicsProxyWidget,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
    QMenu,
    QWidget,
    QHBoxLayout,
    QVBoxLayout,
    QPushButton,
)
from PySide6.QtCore import Qt

from ..core.nodes import Connection, NodeDefinition, NodeInstance, NodeRegistry, PortDirection, PortSpec, NodeStatus
from ..core.pipeline import GraphModel
from .constants import DATASET_MIME_TYPE, MODEL_MIME_TYPE, NODE_MIME_TYPE
from .styles import Colors
from .undo_manager import UndoManager
from PySide6.QtWidgets import QInputDialog, QColorDialog


class PortItem(QGraphicsEllipseItem):
    """Port connection point on a node."""
    RADIUS = 7.0

    def __init__(self, node: "NodeItem", port_spec: PortSpec, index: int) -> None:
        super().__init__(-PortItem.RADIUS, -PortItem.RADIUS, PortItem.RADIUS * 2, PortItem.RADIUS * 2, node)
        self.node_item = node
        self.port_spec = port_spec
        self.index = index
        
        # Port colors based on direction
        port_color = QColor(Colors.PORT_INPUT) if port_spec.direction == PortDirection.INPUT else QColor(Colors.PORT_OUTPUT)
        self.setBrush(QBrush(port_color))
        self.setPen(QPen(QColor(Colors.BACKGROUND_PRIMARY), 2))
        self._base_color = port_color
        self._hover_color = QColor(Colors.PORT_HOVER)
        self._is_hovered = False
        
        # Calculate port position using NodeItem's layout constants
        # Y position: from node top, offset by title area + gap + spacing per port
        port_y = NodeItem._first_port_y_offset() + index * NodeItem.PORT_SPACING
        
        # X position: inset from node edge
        if port_spec.direction == PortDirection.INPUT:
            port_x = -node.width / 2 + NodeItem.PORT_INSET
        else:
            port_x = node.width / 2 - NodeItem.PORT_INSET
        
        # Position is relative to node center (since node's bounding rect is centered)
        self.setPos(QPointF(port_x, -node.height / 2 + port_y))
        
        self.setFlag(QGraphicsItem.ItemSendsScenePositionChanges)
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setZValue(1)
    
    def hoverEnterEvent(self, event) -> None:
        self._is_hovered = True
        self.setBrush(QBrush(self._hover_color))
        self.update()
        super().hoverEnterEvent(event)
    
    def hoverLeaveEvent(self, event) -> None:
        self._is_hovered = False
        self.setBrush(QBrush(self._base_color))
        self.update()
        super().hoverLeaveEvent(event)

    def mousePressEvent(self, event) -> None:
        scene: NodeGraphScene = self.scene()  # type: ignore[assignment]
        if event.button() == Qt.LeftButton:
            scene.handle_port_pressed(self)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        scene: NodeGraphScene = self.scene()  # type: ignore[assignment]
        if event.button() == Qt.LeftButton:
            scene.handle_port_released(self)
            event.accept()
            return
        super().mouseReleaseEvent(event)


class ConnectionItem(QGraphicsPathItem):
    def __init__(self, source_port: PortItem, target_port: Optional[PortItem] = None) -> None:
        super().__init__()
        self.source_port = source_port
        self.target_port = target_port
        self.setZValue(-1)
        self.setPen(QPen(QColor(Colors.CONNECTION_NORMAL), 2.5))
        self.setAcceptHoverEvents(True)
        self._is_hovered = False
        self.update_path()
    
    def hoverEnterEvent(self, event) -> None:
        self._is_hovered = True
        self.setPen(QPen(QColor(Colors.CONNECTION_HOVER), 3))
        self.update()
        super().hoverEnterEvent(event)
    
    def hoverLeaveEvent(self, event) -> None:
        self._is_hovered = False
        self.setPen(QPen(QColor(Colors.CONNECTION_NORMAL), 2.5))
        self.update()
        super().hoverLeaveEvent(event)

    def set_target_pos(self, pos: QPointF) -> None:
        self.target_pos = pos
        self.update_path()

    def update_path(self) -> None:
        start = self.source_port.scenePos()
        end = self.target_port.scenePos() if self.target_port else getattr(self, "target_pos", start)
        path = QPainterPath(start)
        dx = (end.x() - start.x()) * 0.5
        c1 = QPointF(start.x() + dx, start.y())
        c2 = QPointF(end.x() - dx, end.y())
        path.cubicTo(c1, c2, end)
        self.setPath(path)


class CommentBoxItem(QGraphicsItem):
    """Comment box that groups nodes together, similar to Unreal Engine comment boxes."""
    
    # Predefined colors that suit the dark environment (semi-transparent)
    COMMENT_COLORS = [
        QColor(100, 150, 255, 30),   # Blue - semi-opaque
        QColor(150, 100, 255, 30),   # Purple - semi-opaque
        QColor(255, 150, 100, 30),   # Orange - semi-opaque
        QColor(100, 255, 150, 30),   # Green - semi-opaque
        QColor(255, 200, 100, 30),   # Yellow - semi-opaque
        QColor(255, 100, 150, 30),   # Pink - semi-opaque
        QColor(100, 255, 255, 30),   # Cyan - semi-opaque
        QColor(200, 150, 255, 30),   # Light Purple - semi-opaque
    ]
    
    PADDING = 20  # Padding around nodes
    TITLE_HEIGHT = 30  # Height for title bar
    CORNER_RADIUS = 8
    
    def __init__(self, comment_id: str, name: str = "Comment", color: Optional[QColor] = None) -> None:
        super().__init__()
        self.comment_id = comment_id
        self.name = name
        # Ensure color is semi-transparent (alpha 30-40)
        if color is None:
            color = random.choice(self.COMMENT_COLORS)
        else:
            # Make sure alpha is set correctly for semi-transparency
            if color.alpha() > 50:
                color.setAlpha(30)
        self.color = color
        self.contained_nodes: List[str] = []  # List of node IDs
        self.width = 300
        self.height = 200
        self._last_position = QPointF(0, 0)  # Track last position for moving nodes
        self._updating_bounds = False  # Flag to prevent recursive updates
        self._moving_nodes = False  # Flag to prevent recursive node movement
        
        # Set flags - make it movable like nodes
        self.setFlags(
            QGraphicsItem.ItemIsSelectable
            | QGraphicsItem.ItemIsMovable
            | QGraphicsItem.ItemSendsGeometryChanges
        )
        self.setAcceptHoverEvents(True)
        self.setZValue(-2)  # Behind nodes but above connections
    
    def add_node(self, node_id: str) -> None:
        """Add a node to this comment box."""
        if node_id not in self.contained_nodes:
            self.contained_nodes.append(node_id)
            self.update_bounds()
    
    def remove_node(self, node_id: str) -> None:
        """Remove a node from this comment box."""
        if node_id in self.contained_nodes:
            self.contained_nodes.remove(node_id)
            self.update_bounds()
    
    def update_bounds(self, skip_position_update: bool = False) -> None:
        """Update comment box bounds to contain all nodes based on their distribution.
        
        Args:
            skip_position_update: If True, only update size, don't change position (prevents recursion)
        """
        if self._updating_bounds:
            return  # Prevent recursive calls
        
        self._updating_bounds = True
        try:
            scene: NodeGraphScene = self.scene()  # type: ignore[assignment]
            if not isinstance(scene, NodeGraphScene) or not self.contained_nodes:
                return
            
            # Find bounding rect of all contained nodes
            min_x = float('inf')
            min_y = float('inf')
            max_x = float('-inf')
            max_y = float('-inf')
            
            valid_nodes = []
            for node_id in self.contained_nodes:
                node_item = scene._node_items.get(node_id)
                if node_item:
                    valid_nodes.append(node_id)
                    node_rect = node_item.boundingRect()
                    node_pos = node_item.pos()
                    scene_rect = node_rect.translated(node_pos)
                    
                    min_x = min(min_x, scene_rect.left())
                    min_y = min(min_y, scene_rect.top())
                    max_x = max(max_x, scene_rect.right())
                    max_y = max(max_y, scene_rect.bottom())
            
            # Remove invalid nodes
            if len(valid_nodes) != len(self.contained_nodes):
                self.contained_nodes = valid_nodes
            
            if min_x != float('inf') and valid_nodes:
                # Calculate dimensions with padding based on node distribution
                self.width = max(200, max_x - min_x + self.PADDING * 2)
                self.height = max(100, max_y - min_y + self.PADDING * 2 + self.TITLE_HEIGHT)
                
                # Only update position if not skipping (prevents recursion when comment box is being moved)
                if not skip_position_update:
                    # Position comment box to center on nodes
                    center_x = (min_x + max_x) / 2
                    center_y = (min_y + max_y) / 2
                    
                    # Adjust for title bar - center the main area on nodes
                    new_pos = QPointF(center_x, center_y - self.TITLE_HEIGHT / 2)
                    if (self.pos() - new_pos).manhattanLength() > 1.0:  # Only move if significant change
                        # Temporarily set flag to prevent itemChange from moving nodes
                        old_moving = self._moving_nodes
                        self._moving_nodes = True
                        try:
                            self.prepareGeometryChange()
                            QGraphicsItem.setPos(self, new_pos)  # Use base class setPos
                            self._last_position = new_pos
                        finally:
                            self._moving_nodes = old_moving
                
                self.update()
                
                # Update graph model
                if isinstance(scene, NodeGraphScene):
                    position = (self.pos().x(), self.pos().y())
                    scene.graph_model.update_comment_box(self.comment_id, position=position, node_ids=valid_nodes)
        finally:
            self._updating_bounds = False
    
    def constrain_node(self, node_item: "NodeItem") -> bool:
        """Constrain a node to stay within the comment box. Returns True if constraint was applied."""
        if node_item.instance.node_id not in self.contained_nodes:
            return False
        
        # Skip constraint if we're currently moving nodes (prevents recursion)
        if self._moving_nodes or self._updating_bounds:
            return False
        
        node_rect = node_item.boundingRect()
        node_pos = node_item.pos()
        node_scene_rect = node_rect.translated(node_pos)
        
        # Comment box bounds in scene coordinates
        box_rect = self.boundingRect()
        box_pos = self.pos()
        box_scene_rect = box_rect.translated(box_pos)
        
        # Account for title bar - nodes should be in the main area
        main_area = QRectF(
            box_scene_rect.left(),
            box_scene_rect.top() + self.TITLE_HEIGHT,
            box_scene_rect.width(),
            box_scene_rect.height() - self.TITLE_HEIGHT
        )
        
        # Check if node is outside bounds
        constrained = False
        new_pos = node_pos
        
        # Constrain horizontally
        if node_scene_rect.left() < main_area.left():
            new_pos.setX(main_area.left() - node_rect.left())
            constrained = True
        elif node_scene_rect.right() > main_area.right():
            new_pos.setX(main_area.right() - node_rect.right())
            constrained = True
        
        # Constrain vertically
        if node_scene_rect.top() < main_area.top():
            new_pos.setY(main_area.top() - node_rect.top())
            constrained = True
        elif node_scene_rect.bottom() > main_area.bottom():
            new_pos.setY(main_area.bottom() - node_rect.bottom())
            constrained = True
        
        if constrained:
            # Temporarily disable itemChange to prevent recursion
            node_item.setFlag(QGraphicsItem.ItemSendsGeometryChanges, False)
            node_item.setPos(new_pos)
            node_item.instance.position = (new_pos.x(), new_pos.y())
            node_item.setFlag(QGraphicsItem.ItemSendsGeometryChanges, True)
            
            # Refresh connections after constraining node
            scene: NodeGraphScene = self.scene()  # type: ignore[assignment]
            if isinstance(scene, NodeGraphScene):
                scene.refresh_connections()
        
        return constrained
    
    def boundingRect(self) -> QRectF:
        return QRectF(-self.width / 2, -self.height / 2, self.width, self.height)
    
    def paint(self, painter, option, widget=None) -> None:  # noqa: D401
        rect = self.boundingRect()
        painter.setRenderHint(QPainter.Antialiasing)
        
        # Draw background with semi-transparent color
        bg_rect = QRectF(
            rect.left(),
            rect.top() + self.TITLE_HEIGHT,
            rect.width(),
            rect.height() - self.TITLE_HEIGHT
        )
        
        # Background fill
        painter.setBrush(QBrush(self.color))
        painter.setPen(Qt.NoPen)
        painter.drawRoundedRect(bg_rect, self.CORNER_RADIUS, self.CORNER_RADIUS)
        
        # Title bar (slightly more opaque than background)
        title_rect = QRectF(
            rect.left(),
            rect.top(),
            rect.width(),
            self.TITLE_HEIGHT
        )
        title_color = QColor(self.color)
        title_color.setAlpha(min(80, self.color.alpha() + 50))  # More visible but still semi-transparent
        painter.setBrush(QBrush(title_color))
        painter.drawRoundedRect(
            QRectF(title_rect.left(), title_rect.top(), title_rect.width(), title_rect.height() + self.CORNER_RADIUS),
            self.CORNER_RADIUS, self.CORNER_RADIUS
        )
        
        # Border (more visible for contrast)
        border_color = QColor(self.color)
        border_color.setAlpha(min(150, self.color.alpha() + 100))  # More visible border
        if self.isSelected():
            border_width = 3
        else:
            border_width = 2
        painter.setPen(QPen(border_color, border_width))
        painter.setBrush(Qt.NoBrush)
        painter.drawRoundedRect(rect, self.CORNER_RADIUS, self.CORNER_RADIUS)
        
        # Title text
        painter.setPen(QColor(Colors.TEXT_PRIMARY))
        font = QFont("Segoe UI", 11, QFont.Bold)
        painter.setFont(font)
        text_rect = QRectF(
            title_rect.left() + 10,
            title_rect.top(),
            title_rect.width() - 20,
            title_rect.height()
        )
        painter.drawText(text_rect, Qt.AlignLeft | Qt.AlignVCenter | Qt.TextSingleLine, self.name)
    
    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemPositionHasChanged:
            # When comment box moves, move all contained nodes with it
            # But only if we're not already updating bounds (prevents recursion)
            if self._updating_bounds or self._moving_nodes:
                return super().itemChange(change, value)
            
            scene: NodeGraphScene = self.scene()  # type: ignore[assignment]
            if isinstance(scene, NodeGraphScene):
                current_pos = self.pos()
                if hasattr(self, '_last_position') and self._last_position != QPointF(0, 0):
                    delta = current_pos - self._last_position
                    
                    # Only move nodes if there's a significant delta
                    if delta.manhattanLength() > 0.1:
                        self._moving_nodes = True
                        try:
                            # Move all contained nodes by the same delta
                            moved_nodes = []
                            for node_id in self.contained_nodes:
                                node_item = scene._node_items.get(node_id)
                                if node_item:
                                    new_node_pos = node_item.pos() + delta
                                    # Temporarily disable itemChange callbacks to prevent recursion
                                    node_item.setFlag(QGraphicsItem.ItemSendsGeometryChanges, False)
                                    node_item.setPos(new_node_pos)
                                    node_item.instance.position = (new_node_pos.x(), new_node_pos.y())
                                    node_item.setFlag(QGraphicsItem.ItemSendsGeometryChanges, True)
                                    moved_nodes.append(node_item)
                            
                            # Refresh connections after moving all nodes
                            # This ensures connection lines update properly
                            scene.refresh_connections()
                        finally:
                            self._moving_nodes = False
                
                # Update last position for next movement
                self._last_position = current_pos
                
                # Update graph model with new position
                position = (current_pos.x(), current_pos.y())
                scene.graph_model.update_comment_box(self.comment_id, position=position)
        return super().itemChange(change, value)
    
    def contextMenuEvent(self, event) -> None:
        """Show context menu for comment box."""
        scene: NodeGraphScene = self.scene()  # type: ignore[assignment]
        if not isinstance(scene, NodeGraphScene):
            return
        
        event.accept()
        menu = QMenu()
        menu.setStyleSheet("""
            QMenu {
                background-color: #252526;
                border: 1px solid #3c3c3c;
                padding: 4px;
            }
            QMenu::item {
                padding: 6px 20px;
                color: #cccccc;
            }
            QMenu::item:selected {
                background-color: #094771;
                color: #ffffff;
            }
            QMenu::separator {
                height: 1px;
                background: #3c3c3c;
                margin: 4px 0px;
            }
        """)
        
        # Change name
        change_name_action = menu.addAction("Change Name")
        change_name_action.triggered.connect(lambda: scene._change_comment_name(self.comment_id))
        
        # Change color
        change_color_action = menu.addAction("Change Color")
        change_color_action.triggered.connect(lambda: scene._change_comment_color(self.comment_id))
        
        menu.addSeparator()
        
        # Delete
        delete_action = menu.addAction("Delete")
        delete_action.triggered.connect(lambda: scene._delete_comment_box(self.comment_id))
        
        menu.exec(event.screenPos())





class NodeItem(QGraphicsItem):
    """
    Node visual representation with consistent layout system.
    
    Layout Structure (top to bottom):
    ┌─────────────────────────────────────┐
    │  PADDING_TOP (8px)                  │
    │  ┌─────────────────────────────────┐│
    │  │  TITLE (height: 24px)           ││
    │  └─────────────────────────────────┘│
    │  TITLE_PORT_GAP (12px)              │
    │  ○ Port 0 (label)      (label) ○   │
    │  PORT_SPACING (24px)                │
    │  ○ Port 1 (label)      (label) ○   │
    │  PADDING_BOTTOM (12px)              │
    └─────────────────────────────────────┘
    
    Horizontal Layout:
    │ PADDING_H │ PORT │ LABEL_GAP │ ... │ LABEL_GAP │ PORT │ PADDING_H │
    """
    
    # === Layout Constants (all in pixels) ===
    # Node dimensions
    NODE_WIDTH = 200
    MIN_NODE_HEIGHT = 80
    CORNER_RADIUS = 12
    
    # Vertical spacing
    PADDING_TOP = 8
    TITLE_HEIGHT = 24
    TITLE_PORT_GAP = 12  # Space between title and first port
    PORT_SPACING = 24    # Vertical distance between port centers
    PADDING_BOTTOM = 12
    
    # Horizontal spacing
    PADDING_HORIZONTAL = 12
    PORT_INSET = 6       # How far port center is from node edge
    PORT_LABEL_GAP = 8   # Space between port circle and label
    
    # Calculated positions
    @classmethod
    def _title_y_offset(cls) -> float:
        """Y offset from node top to title center."""
        return cls.PADDING_TOP + cls.TITLE_HEIGHT / 2
    
    @classmethod
    def _first_port_y_offset(cls) -> float:
        """Y offset from node top to first port center."""
        return cls.PADDING_TOP + cls.TITLE_HEIGHT + cls.TITLE_PORT_GAP
    
    @classmethod
    def _calculate_height(cls, num_ports: int) -> float:
        """Calculate node height based on number of ports."""
        if num_ports <= 0:
            return cls.MIN_NODE_HEIGHT
        
        content_height = (
            cls.PADDING_TOP +
            cls.TITLE_HEIGHT +
            cls.TITLE_PORT_GAP +
            (num_ports - 1) * cls.PORT_SPACING +
            cls.PADDING_BOTTOM
        )
        return max(cls.MIN_NODE_HEIGHT, content_height)
    
    def __init__(self, instance: NodeInstance) -> None:
        super().__init__()
        self.instance = instance
        self.width = self.NODE_WIDTH
        self.height = self.MIN_NODE_HEIGHT
        self.input_ports: Dict[str, PortItem] = {}
        self.output_ports: Dict[str, PortItem] = {}
        self.setFlags(
            QGraphicsItem.ItemIsMovable
            | QGraphicsItem.ItemIsSelectable
            | QGraphicsItem.ItemSendsGeometryChanges
        )
        self.setAcceptHoverEvents(True)
        self._update_size()
        self._update_ports()
        self.update_paused_state()

    def update_paused_state(self) -> None:
        """Update visual state based on paused property."""
        is_paused = self.instance.is_paused
        self.setOpacity(0.4 if is_paused else 1.0)
        self.update()

    def _update_ports(self) -> None:
        """Update ports based on current instance definition and properties."""
        # Remove old ports
        for port_item in list(self.input_ports.values()) + list(self.output_ports.values()):
            if port_item.scene():
                port_item.scene().removeItem(port_item)
        self.input_ports.clear()
        self.output_ports.clear()
        
        # Add input ports
        effective_inputs = self.instance.get_effective_inputs() if hasattr(self.instance, 'get_effective_inputs') else self.instance.definition.inputs
        for idx, spec in enumerate(effective_inputs):
            port_item = PortItem(self, spec, idx)
            self.input_ports[spec.name] = port_item
        
        # Add output ports
        effective_outputs = self.instance.get_effective_outputs()
        for idx, spec in enumerate(effective_outputs):
            port_item = PortItem(self, spec, idx)
            self.output_ports[spec.name] = port_item
    
    def _update_size(self) -> None:
        """Update node size based on current ports."""
        effective_outputs = self.instance.get_effective_outputs()
        effective_inputs = self.instance.get_effective_inputs() if hasattr(self.instance, 'get_effective_inputs') else self.instance.definition.inputs
        max_ports = max(len(effective_inputs), len(effective_outputs))
        self.height = self._calculate_height(max_ports)
    
    def refresh_ports(self) -> None:
        """Refresh ports when properties change (for dynamic outputs)."""
        old_output_port_names = set(self.output_ports.keys())
        old_input_port_names = set(self.input_ports.keys())
        
        self._update_size()  # Update size first, then ports
        self._update_ports()
        
        new_output_port_names = set(self.output_ports.keys())
        new_input_port_names = set(self.input_ports.keys())
        
        # If ports changed, notify scene to update connections
        scene = self.scene()
        if isinstance(scene, NodeGraphScene):
            removed_outputs = old_output_port_names - new_output_port_names
            removed_inputs = old_input_port_names - new_input_port_names
            
            # Remove connections from output ports that no longer exist
            if removed_outputs:
                to_remove = []
                for key, conn_item in list(scene._connection_items.items()):
                    source_node, source_port, target_node, target_port = key
                    # Check if this connection is from a removed output port
                    if source_node == self.instance.node_id and source_port in removed_outputs:
                        to_remove.append(key)
                        if conn_item.scene():
                            scene.removeItem(conn_item)
                
                # Remove from data structures
                for key in to_remove:
                    scene._connection_items.pop(key, None)
                
                # Remove from graph model
                scene.graph_model.connections = [
                    c for c in scene.graph_model.connections
                    if not (c.source_node == self.instance.node_id and c.source_port in removed_outputs)
                ]
            
            # Remove connections to input ports that no longer exist
            if removed_inputs:
                to_remove = []
                for key, conn_item in list(scene._connection_items.items()):
                    source_node, source_port, target_node, target_port = key
                    # Check if this connection is to a removed input port
                    if target_node == self.instance.node_id and target_port in removed_inputs:
                        to_remove.append(key)
                        if conn_item.scene():
                            scene.removeItem(conn_item)
                
                # Remove from data structures
                for key in to_remove:
                    scene._connection_items.pop(key, None)
                
                # Remove from graph model
                scene.graph_model.connections = [
                    c for c in scene.graph_model.connections
                    if not (c.target_node == self.instance.node_id and c.target_port in removed_inputs)
                ]
            
            # Rebuild connections for remaining ports (update port references)
            if old_output_port_names != new_output_port_names or old_input_port_names != new_input_port_names:
                # Update connection items to point to new port items
                connections_to_rebuild = []
                for conn in scene.graph_model.connections:
                    if conn.source_node == self.instance.node_id or conn.target_node == self.instance.node_id:
                        connections_to_rebuild.append(conn)
                
                # Remove old connection items
                for conn in connections_to_rebuild:
                    key = (conn.source_node, conn.source_port, conn.target_node, conn.target_port)
                    if key in scene._connection_items:
                        conn_item = scene._connection_items.pop(key)
                        if conn_item.scene():
                            scene.removeItem(conn_item)
                
                # Recreate connection items with new port references
                for conn in connections_to_rebuild:
                    source_item = scene._node_items.get(conn.source_node)
                    target_item = scene._node_items.get(conn.target_node)
                    
                    if source_item and target_item:
                        source_port = source_item.output_ports.get(conn.source_port)
                        target_port = target_item.input_ports.get(conn.target_port)
                        
                        if source_port and target_port:
                            conn_item = ConnectionItem(source_port, target_port)
                            scene.addItem(conn_item)
                            key = (conn.source_node, conn.source_port, conn.target_node, conn.target_port)
                            scene._connection_items[key] = conn_item
            
            scene.refresh_connections()
        self.update()

    def boundingRect(self) -> QRectF:
        return QRectF(-self.width / 2, -self.height / 2, self.width, self.height)
    
    def shape(self) -> QPainterPath:
        """Return the shape of the node for hit testing."""
        path = QPainterPath()
        path.addRoundedRect(self.boundingRect(), self.CORNER_RADIUS, self.CORNER_RADIUS)
        return path

    def paint(self, painter, option, widget=None) -> None:  # noqa: D401
        rect = self.boundingRect()
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        
        # Draw shadow for depth
        shadow_rect = rect.translated(0, 2)
        shadow_path = QPainterPath()
        shadow_path.addRoundedRect(shadow_rect, self.CORNER_RADIUS, self.CORNER_RADIUS)
        painter.setBrush(QBrush(QColor(0, 0, 0, 80)))
        painter.setPen(Qt.NoPen)
        painter.drawPath(shadow_path)
        
        # Check if node is paused using proper state-driven property
        is_paused = self.instance.is_paused
        
        # Draw node background with gradient
        gradient = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        if self.isSelected():
            gradient.setColorAt(0, QColor(42, 45, 62))
            gradient.setColorAt(1, QColor(35, 38, 52))
            border_color = QColor(Colors.NODE_BORDER_SELECTED)
            border_width = 3
        else:
            gradient.setColorAt(0, QColor(42, 45, 62))
            gradient.setColorAt(1, QColor(30, 33, 45))
            border_color = QColor(Colors.NODE_BORDER)
            border_width = 2
        
        # Indicate paused state with border
        if is_paused:
            border_color = QColor("#888888")  # Gray border for paused
            border_width = 2
            # Darken the gradient for paused nodes
            gradient.setColorAt(0, QColor(35, 35, 45))
            gradient.setColorAt(1, QColor(25, 25, 35))
        
        # Check for highlight color (user-defined)
        highlight_color = self.instance.properties.get("_highlight_color", "")
        if highlight_color:
            try:
                highlight_qcolor = QColor(highlight_color)
                if highlight_qcolor.isValid():
                    # Draw highlight border (outer border)
                    highlight_pen = QPen(highlight_qcolor, 4)
                    highlight_rect = rect.adjusted(-2, -2, 2, 2)
                    painter.setPen(highlight_pen)
                    painter.setBrush(Qt.NoBrush)
                    painter.drawRoundedRect(highlight_rect, 14, 14)
            except Exception:
                pass
        
        # Override border color based on status
        # But if node is paused, keep it gray (don't show SUCCESS green)
        if is_paused:
            border_color = QColor("#666666")  # Gray for paused
            border_width = 2
        elif self.instance.status == NodeStatus.RUNNING:
            border_color = QColor("#FFD700")  # Gold
            border_width = 3
        elif self.instance.status == NodeStatus.SUCCESS:
            border_color = QColor("#32CD32")  # Lime Green
            border_width = 3
        elif self.instance.status == NodeStatus.ERROR:
            border_color = QColor("#FF4500")  # Orange Red
            border_width = 3
        elif self.instance.status == NodeStatus.PAUSED:
            border_color = QColor("#666666")  # Dark Gray for paused
            border_width = 2
        elif self.instance.status == NodeStatus.SKIPPED:
            border_color = QColor("#555555")  # Darker Gray for skipped
            border_width = 2
        
        painter.setBrush(QBrush(gradient))
        painter.setPen(QPen(border_color, border_width))
        painter.drawRoundedRect(rect, self.CORNER_RADIUS, self.CORNER_RADIUS)
        
        
        # Draw pause icon/badge if paused
        if is_paused:
            # Draw pause icon (two vertical bars) in top-right corner
            icon_size = 16
            icon_x = rect.right() - icon_size - 8
            icon_y = rect.top() + 8
            icon_rect = QRectF(icon_x, icon_y, icon_size, icon_size)
            
            # Draw semi-transparent background for icon
            painter.setBrush(QBrush(QColor(100, 100, 100, 200)))
            painter.setPen(QPen(QColor(200, 200, 200), 1))
            painter.drawRoundedRect(icon_rect, 3, 3)
            
            # Draw two vertical bars (pause symbol)
            bar_width = 3
            bar_height = 10
            bar_spacing = 2
            center_x = icon_rect.center().x()
            center_y = icon_rect.center().y()
            
            # Left bar
            left_bar = QRectF(center_x - bar_spacing/2 - bar_width, center_y - bar_height/2, bar_width, bar_height)
            painter.setBrush(QBrush(QColor(255, 255, 255)))
            painter.setPen(Qt.NoPen)
            painter.drawRect(left_bar)
            
            # Right bar
            right_bar = QRectF(center_x + bar_spacing/2, center_y - bar_height/2, bar_width, bar_height)
            painter.drawRect(right_bar)
        
        # Draw title text
        painter.setPen(QColor(Colors.TEXT_PRIMARY))
        font = QFont("Segoe UI", 11, QFont.Bold)
        painter.setFont(font)
        title_rect = QRectF(
            rect.left() + self.PADDING_HORIZONTAL,
            rect.top() + self.PADDING_TOP,
            rect.width() - 2 * self.PADDING_HORIZONTAL,
            self.TITLE_HEIGHT
        )
        painter.drawText(title_rect, Qt.AlignLeft | Qt.AlignVCenter | Qt.TextSingleLine, self.instance.definition.display_name)
        
        # Draw port labels next to ports
        painter.setPen(QColor(Colors.TEXT_SECONDARY))
        font = QFont("Segoe UI", 9)
        painter.setFont(font)
        
        # Port label dimensions
        label_height = 14
        port_radius = PortItem.RADIUS
        label_x_offset = self.PORT_INSET + port_radius + self.PORT_LABEL_GAP  # From node edge to label start
        label_width = self.width / 2 - label_x_offset - self.PADDING_HORIZONTAL
        
        # Input port labels (left side)
        for idx, (name, port) in enumerate(self.input_ports.items()):
            port_y = -self.height / 2 + self._first_port_y_offset() + idx * self.PORT_SPACING
            label_rect = QRectF(
                -self.width / 2 + label_x_offset,
                port_y - label_height / 2,
                label_width,
                label_height
            )
            painter.drawText(label_rect, Qt.AlignLeft | Qt.AlignVCenter | Qt.TextSingleLine, name)
        
        # Output port labels (right side)
        for idx, (name, port) in enumerate(self.output_ports.items()):
            port_y = -self.height / 2 + self._first_port_y_offset() + idx * self.PORT_SPACING
            label_rect = QRectF(
                self.PADDING_HORIZONTAL,
                port_y - label_height / 2,
                label_width,
                label_height
            )
            painter.drawText(label_rect, Qt.AlignRight | Qt.AlignVCenter | Qt.TextSingleLine, name)

    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemPositionHasChanged:
            self.instance.position = (self.pos().x(), self.pos().y())
            scene = self.scene()
            if isinstance(scene, NodeGraphScene):
                # Always refresh connections when node moves
                scene.refresh_connections()
                # Constrain node in comment boxes during movement
                scene._constrain_node_in_comment_boxes(self.instance.node_id)
                # Update comment box bounds during movement (real-time)
                scene._update_comment_boxes_for_node(self.instance.node_id)
        return super().itemChange(change, value)

    def update_status(self, status: NodeStatus) -> None:
        """Update the visual status of the node."""
        self.instance.status = status
        self.update()
    
    def mousePressEvent(self, event) -> None:
        """Handle mouse press - right-click selects node, left-click handled by parent."""
        if event.button() == Qt.RightButton:
            # Right-click selects the node (like left-click)
            scene: NodeGraphScene = self.scene()  # type: ignore[assignment]
            if isinstance(scene, NodeGraphScene):
                if not self.isSelected():
                    scene.clearSelection()
                    self.setSelected(True)
                    scene.node_selected.emit(self.instance.node_id)
                # Store that we clicked on a node (view will check for drag)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        super().mouseReleaseEvent(event)
        # Final update of comment box bounds after node movement completes
        # This time we can update position since movement is complete
        scene = self.scene()
        if isinstance(scene, NodeGraphScene):
            # Refresh connections one final time after movement completes
            scene.refresh_connections()
            
            for comment_box in scene._comment_boxes.values():
                if self.instance.node_id in comment_box.contained_nodes:
                    # Final update with position adjustment
                    comment_box.update_bounds(skip_position_update=False)
    
    def contextMenuEvent(self, event) -> None:
        """Show context menu for single node (when right-clicked without drag)."""
        scene: NodeGraphScene = self.scene()  # type: ignore[assignment]
        if not isinstance(scene, NodeGraphScene):
            return
        
        event.accept()
        
        menu = QMenu()
        
        # For dataset nodes, add "Generate Default Pipeline" option at the top
        if self.instance.definition.type_name == "dataset":
            generate_pipeline_action = menu.addAction("Generate Default Pipeline")
            generate_pipeline_action.triggered.connect(
                lambda: scene.generate_pipeline_requested.emit(self.instance.node_id)
            )
            menu.addSeparator()
        
        # Delete node action
        delete_action = menu.addAction("Delete Node")
        delete_action.triggered.connect(lambda: scene._delete_node(self.instance.node_id))
        
        # Disconnect all connections action
        disconnect_action = menu.addAction("Disconnect All")
        disconnect_action.triggered.connect(lambda: scene._disconnect_node(self.instance.node_id))
        
        menu.addSeparator()
        
        # Duplicate node action
        duplicate_action = menu.addAction("Duplicate Node")
        duplicate_action.triggered.connect(lambda: scene._duplicate_node(self.instance.node_id))
        
        # Reset properties action
        reset_action = menu.addAction("Reset Properties")
        reset_action.triggered.connect(lambda: scene._reset_node_properties(self.instance.node_id))
        
        menu.addSeparator()
        
        # Highlight/Color submenu
        highlight_menu = menu.addMenu("Highlight")
        highlight_none_action = highlight_menu.addAction("None (Remove Highlight)")
        highlight_none_action.triggered.connect(lambda: scene._set_node_highlight(self.instance.node_id, ""))
        highlight_menu.addSeparator()
        
        # Predefined highlight colors
        highlight_colors = [
            ("Yellow", "#FFD700"),
            ("Green", "#32CD32"),
            ("Blue", "#007ACC"),
            ("Red", "#FF4500"),
            ("Purple", "#9B59B6"),
            ("Orange", "#FF8C00"),
            ("Cyan", "#00CED1"),
            ("Pink", "#FF69B4"),
        ]
        for color_name, color_hex in highlight_colors:
            color_action = highlight_menu.addAction(color_name)
            color_action.triggered.connect(lambda checked, c=color_hex: scene._set_node_highlight(self.instance.node_id, c))
        
        highlight_custom_action = highlight_menu.addAction("Custom Color...")
        highlight_custom_action.triggered.connect(lambda: scene._set_node_highlight_custom(self.instance.node_id))
        
        menu.addSeparator()
        
        # Select connected nodes action
        select_connected_action = menu.addAction("Select Connected Nodes")
        select_connected_action.triggered.connect(lambda: scene._select_connected_nodes(self.instance.node_id))
        
        # Center view on node action
        center_action = menu.addAction("Center View on Node")
        center_action.triggered.connect(lambda: scene._center_view_on_node(self.instance.node_id))
        
        # Show menu at cursor position
        menu.exec(event.screenPos())


class NodeGraphScene(QGraphicsScene):
    node_selected = Signal(object)
    connection_created = Signal(object)  # Emits Connection object
    state_changed = Signal()  # Emitted when state changes (for undo/redo)
    generate_pipeline_requested = Signal(str)  # Emits node_id for dataset nodes requesting pipeline generation

    def __init__(self, registry: NodeRegistry) -> None:
        super().__init__()
        self.registry = registry
        self.graph_model = GraphModel()
        self._node_items: Dict[str, NodeItem] = {}
        self._connection_items: Dict[Tuple[str, str, str, str], ConnectionItem] = {}
        self._comment_boxes: Dict[str, CommentBoxItem] = {}
        self._drag_connection: Optional[ConnectionItem] = None
        self._drag_source_port: Optional[PortItem] = None
        self._undo_manager: Optional[UndoManager] = None
        # Large scene rect like Unreal Engine Blueprints - effectively infinite workspace
        # Using a very large rect that expands as needed
        self.setSceneRect(-50000, -50000, 100000, 100000)
        self.setBackgroundBrush(QBrush(QColor(Colors.BACKGROUND_PRIMARY)))
        self.selectionChanged.connect(self._notify_selection)
        self._selection_toolbar_proxy: Optional[QGraphicsProxyWidget] = None
    
    def set_undo_manager(self, undo_manager: UndoManager) -> None:
        """Set the undo manager for this scene."""
        self._undo_manager = undo_manager
    
    def _save_state(self) -> None:
        """Save current state for undo/redo."""
        if self._undo_manager:
            self._undo_manager.save_state(self.graph_model, self.registry)
            self.state_changed.emit()
    
    def drawBackground(self, painter: QPainter, rect: QRectF) -> None:
        """Draw modern grid background - supports infinite scrolling like Unreal Blueprints."""
        super().drawBackground(painter, rect)
        
        # Draw subtle grid pattern that extends infinitely
        grid_size = 20
        left = int(rect.left()) - (int(rect.left()) % grid_size)
        top = int(rect.top()) - (int(rect.top()) % grid_size)
        
        lines = []
        # Vertical lines - draw only what's visible
        x = left
        while x < rect.right():
            lines.append((QPointF(x, rect.top()), QPointF(x, rect.bottom())))
            x += grid_size
        
        # Horizontal lines - draw only what's visible
        y = top
        while y < rect.bottom():
            lines.append((QPointF(rect.left(), y), QPointF(rect.right(), y)))
            y += grid_size
        
        # Draw major grid lines (every 10th line) slightly more visible
        major_grid_size = grid_size * 10
        major_left = int(rect.left()) - (int(rect.left()) % major_grid_size)
        major_top = int(rect.top()) - (int(rect.top()) % major_grid_size)
        
        major_lines = []
        # Major vertical lines
        x = major_left
        while x < rect.right():
            major_lines.append((QPointF(x, rect.top()), QPointF(x, rect.bottom())))
            x += major_grid_size
        
        # Major horizontal lines
        y = major_top
        while y < rect.bottom():
            major_lines.append((QPointF(rect.left(), y), QPointF(rect.right(), y)))
            y += major_grid_size
        
        # Draw minor grid lines
        painter.setPen(QPen(QColor(Colors.BORDER_LIGHT), 1))
        for line in lines:
            painter.drawLine(line[0], line[1])
        
        # Draw major grid lines (slightly more visible)
        painter.setPen(QPen(QColor(Colors.BORDER_LIGHT).lighter(120), 1.5))
        for line in major_lines:
            painter.drawLine(line[0], line[1])

    def create_node(self, definition: NodeDefinition, position: QPointF, properties: Optional[Dict[str, str]] = None) -> NodeInstance:
        self._save_state()
        node_id = uuid.uuid4().hex
        instance = NodeInstance(
            node_id=node_id,
            definition=definition,
            properties=dict(properties or {}),
            position=(position.x(), position.y()),
        )
        self.graph_model.add_node(instance)
        item = NodeItem(instance)
        item.setPos(position)
        self.addItem(item)
        self._node_items[node_id] = item
        
        # Expand scene rect if node is placed outside current bounds (like Unreal Blueprints)
        node_rect = item.boundingRect()
        node_scene_rect = node_rect.translated(position)
        current_scene_rect = self.sceneRect()
        if not current_scene_rect.contains(node_scene_rect):
            # Expand scene rect to include the new node with padding
            expanded_rect = current_scene_rect.united(node_scene_rect.adjusted(-1000, -1000, 1000, 1000))
            self.setSceneRect(expanded_rect)
        
        return instance

    def connect_nodes(self, source_node: str, source_port: str, target_node: str, target_port: str) -> None:
        source_item = self._node_items.get(source_node)
        target_item = self._node_items.get(target_node)
        if not source_item or not target_item:
            return
        source_port_item = source_item.output_ports.get(source_port)
        target_port_item = target_item.input_ports.get(target_port)
        if not source_port_item or not target_port_item:
            return
        connection = Connection(
            source_node=source_node,
            source_port=source_port,
            target_node=target_node,
            target_port=target_port,
        )
        self.graph_model.add_connection(connection)
        item = ConnectionItem(source_port_item, target_port_item)
        self.addItem(item)
        key = (connection.source_node, connection.source_port, connection.target_node, connection.target_port)
        self._connection_items[key] = item

    def handle_port_pressed(self, port_item: PortItem) -> None:
        if port_item.port_spec.direction == PortDirection.INPUT:
            # allow drag from input if a connection exists to break it later
            return
        self._drag_source_port = port_item
        self._drag_connection = ConnectionItem(port_item)
        self.addItem(self._drag_connection)

    def handle_port_released(self, port_item: PortItem) -> None:
        if self._drag_connection and self._drag_source_port:
            if (
                port_item.port_spec.direction == PortDirection.INPUT
                and port_item.node_item != self._drag_source_port.node_item
            ):
                self._finalize_connection(self._drag_source_port, port_item)
        self._clear_drag_connection()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_connection is not None:
            self._drag_connection.set_target_pos(event.scenePos())
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_connection and self._drag_source_port:
            target_port = self._port_at(event.scenePos())
            if target_port:
                self._finalize_connection(self._drag_source_port, target_port)
        self._clear_drag_connection()
        super().mouseReleaseEvent(event)

    def _port_at(self, pos: QPointF) -> Optional[PortItem]:
        for item in self.items(pos):
            if isinstance(item, PortItem) and item.port_spec.direction == PortDirection.INPUT:
                if item.node_item != self._drag_source_port.node_item:
                    return item
        return None

    def _clear_drag_connection(self) -> None:
        if self._drag_connection:
            self.removeItem(self._drag_connection)
        self._drag_connection = None
        self._drag_source_port = None

    def _finalize_connection(self, source_port: PortItem, target_port: PortItem) -> None:
        self._save_state()
        connection = Connection(
            source_node=source_port.node_item.instance.node_id,
            source_port=source_port.port_spec.name,
            target_node=target_port.node_item.instance.node_id,
            target_port=target_port.port_spec.name,
        )
        
        # Enforce one-to-one connections: one output can only connect to one input
        # Check if this source output is already connected to another input
        to_remove_source = []
        for key, conn_item in self._connection_items.items():
            # key format: (source_node, source_port, target_node, target_port)
            if key[0] == connection.source_node and key[1] == connection.source_port:
                # This output port is already connected, remove the old connection
                to_remove_source.append(key)
                self.removeItem(conn_item)
        
        # Remove old connections from data structures
        for key in to_remove_source:
            self._connection_items.pop(key, None)
        self.graph_model.connections = [
            c
            for c in self.graph_model.connections
            if not (c.source_node == connection.source_node and c.source_port == connection.source_port)
        ]
        
        # Ensure single incoming connection per target port (one input can only have one connection)
        to_remove_target = []
        for key, conn_item in self._connection_items.items():
            if key[2] == connection.target_node and key[3] == connection.target_port:
                to_remove_target.append(key)
                self.removeItem(conn_item)
        for key in to_remove_target:
            self._connection_items.pop(key, None)
        self.graph_model.connections = [
            c
            for c in self.graph_model.connections
            if not (c.target_node == connection.target_node and c.target_port == connection.target_port)
        ]
        
        # Prevent duplicate (same source and target)
        existing_key = (connection.source_node, connection.source_port, connection.target_node, connection.target_port)
        if existing_key in self._connection_items:
            return
        
        # Create the new connection
        self.graph_model.add_connection(connection)
        item = ConnectionItem(source_port, target_port)
        self.addItem(item)
        self._connection_items[existing_key] = item
        self.connection_created.emit(connection)

    def refresh_connections(self) -> None:
        for item in self._connection_items.values():
            item.update_path()

    def delete_selected(self) -> None:
        """Delete selected nodes (with undo support)."""
        selected_nodes = [item for item in self.selectedItems() if isinstance(item, NodeItem)]
        if selected_nodes:
            self._save_state()
        for item in selected_nodes:
            self._remove_node(item.instance.node_id)
        if not self.selectedItems():
            self.node_selected.emit(None)

    def _delete_node(self, node_id: str) -> None:
        """Delete a node (with undo support)."""
        self._save_state()
        self._remove_node(node_id)
        if not self.selectedItems():
            self.node_selected.emit(None)
    
    def _disconnect_node(self, node_id: str) -> None:
        """Disconnect all connections from a node without deleting it."""
        self._save_state()
        to_remove = []
        for key, conn_item in list(self._connection_items.items()):
            source_node, source_port, target_node, target_port = key
            if source_node == node_id or target_node == node_id:
                to_remove.append(key)
                self.removeItem(conn_item)
        
        for key in to_remove:
            self._connection_items.pop(key, None)
        
        self.graph_model.connections = [
            c for c in self.graph_model.connections 
            if c.source_node != node_id and c.target_node != node_id
        ]
        self.refresh_connections()
    
    def _duplicate_node(self, node_id: str) -> None:
        """Duplicate a node with its properties."""
        node = self.graph_model.nodes.get(node_id)
        if not node:
            return
        
        self._save_state()
        
        # Create new node instance with same properties
        new_node_id = uuid.uuid4().hex  # Use same format as create_node
        new_node = NodeInstance(
            node_id=new_node_id,
            definition=node.definition,
            properties=dict(node.properties),  # Copy properties
            position=(node.position[0] + 50, node.position[1] + 50),  # Offset position
            status=NodeStatus.IDLE,
        )
        
        self.graph_model.add_node(new_node)
        item = NodeItem(new_node)
        item.setPos(QPointF(new_node.position[0], new_node.position[1]))
        self.addItem(item)
        self._node_items[new_node_id] = item
        
        # Select the new node
        self.clearSelection()
        item.setSelected(True)
        self.node_selected.emit(new_node_id)
    
    def _reset_node_properties(self, node_id: str) -> None:
        """Reset node properties to defaults."""
        node = self.graph_model.nodes.get(node_id)
        if not node:
            return
        
        self._save_state()
        
        # Reset to default properties (empty dict uses defaults from schema)
        node.properties.clear()
        
        # Refresh the node item to reflect changes
        item = self._node_items.get(node_id)
        if item:
            item.refresh_ports()
            self.update()
        
        # Emit property change signal
        self.node_selected.emit(node_id)  # Trigger properties panel refresh
    
    def _select_connected_nodes(self, node_id: str) -> None:
        """Select all nodes connected to this node."""
        connected_node_ids = set()
        
        # Find all connected nodes
        for conn in self.graph_model.connections:
            if conn.source_node == node_id:
                connected_node_ids.add(conn.target_node)
            elif conn.target_node == node_id:
                connected_node_ids.add(conn.source_node)
        
        # Select connected nodes
        self.clearSelection()
        for connected_id in connected_node_ids:
            item = self._node_items.get(connected_id)
            if item:
                item.setSelected(True)
        
        # Also select the original node
        original_item = self._node_items.get(node_id)
        if original_item:
            original_item.setSelected(True)
    
    def _center_view_on_node(self, node_id: str) -> None:
        """Center the view on a specific node."""
        item = self._node_items.get(node_id)
        if item:
            # Find the view and center on the node
            views = self.views()
            if views:
                view = views[0]
                view.centerOn(item)
    
    def _set_node_highlight(self, node_id: str, color: str) -> None:
        """Set highlight color for a node."""
        node = self.graph_model.nodes.get(node_id)
        if not node:
            return
        
        self._save_state()
        
        if color:
            node.properties["_highlight_color"] = color
        else:
            node.properties.pop("_highlight_color", None)
        
        # Refresh the node visual
        item = self._node_items.get(node_id)
        if item:
            item.update()
    
    def _set_node_highlight_custom(self, node_id: str) -> None:
        """Open color picker for custom highlight color."""
        from PySide6.QtWidgets import QColorDialog
        
        node = self.graph_model.nodes.get(node_id)
        if not node:
            return
        
        current_color = node.properties.get("_highlight_color", "#007ACC")
        try:
            initial_color = QColor(current_color)
        except Exception:
            initial_color = QColor("#007ACC")
        
        color = QColorDialog.getColor(initial_color, None, "Select Highlight Color")
        if color.isValid():
            self._set_node_highlight(node_id, color.name())
    

    
    def _delete_selected_nodes(self, node_ids: List[str]) -> None:
        """Delete multiple nodes."""
        if not node_ids:
            return
        self._save_state()
        for node_id in node_ids:
            self._remove_node(node_id)
        if not self.selectedItems():
            self.node_selected.emit(None)
    
    def _disconnect_selected_nodes(self, node_ids: List[str]) -> None:
        """Disconnect all connections from selected nodes."""
        if not node_ids:
            return
        self._save_state()
        for node_id in node_ids:
            self._disconnect_node(node_id)
    
    def _set_nodes_paused(self, node_ids: List[str], paused: bool) -> None:
        """Set paused state for multiple nodes using state-driven mechanism."""
        if not node_ids:
            return
        
        self._save_state()
        for node_id in node_ids:
            node = self.graph_model.nodes.get(node_id)
            if node:
                # Use proper state-driven set_paused method
                node.set_paused(paused)
                # Update visual appearance
                node_item = self._node_items.get(node_id)
                if node_item:
                    node_item.update_paused_state()
        
        self.state_changed.emit()
        # Hide the context menu after action
        self._hide_selection_context_menu()
    
    def _hide_selection_context_menu(self) -> None:
        """Hide the selection context menu if visible."""
        # Clean up any proxy widgets if they exist
        if hasattr(self, '_selection_menu_proxy') and self._selection_menu_proxy:
            self.removeItem(self._selection_menu_proxy)
            self._selection_menu_proxy = None
        if hasattr(self, '_selection_toolbar_proxy') and self._selection_toolbar_proxy:
            self.removeItem(self._selection_toolbar_proxy)
            self._selection_toolbar_proxy = None
    
    def show_box_selection_menu(self, global_pos: QPoint, selected_items: List[NodeItem]) -> None:
        """Show simple context menu after box selection completes."""
        if not selected_items:
            return
        
        # Get node IDs
        node_ids = [item.instance.node_id for item in selected_items]
        paused_nodes = [nid for nid in node_ids if self.graph_model.nodes.get(nid) and self.graph_model.nodes[nid].is_paused]
        all_paused = len(paused_nodes) == len(node_ids)
        any_paused = len(paused_nodes) > 0
        
        # Create simple menu
        menu = QMenu()
        menu.setStyleSheet("""
            QMenu {
                background-color: #252526;
                border: 1px solid #3c3c3c;
                padding: 4px;
            }
            QMenu::item {
                padding: 6px 20px;
                color: #cccccc;
            }
            QMenu::item:selected {
                background-color: #094771;
                color: #ffffff;
            }
            QMenu::separator {
                height: 1px;
                background: #3c3c3c;
                margin: 4px 0px;
            }
        """)
        
        # Pause/Resume actions
        if all_paused:
            resume_action = menu.addAction("Resume Selected Pipelines")
            resume_action.triggered.connect(lambda: self._set_nodes_paused(node_ids, False))
        elif any_paused:
            resume_action = menu.addAction(f"Resume Paused ({len(paused_nodes)})")
            resume_action.triggered.connect(lambda: self._set_nodes_paused(paused_nodes, False))
            unpaused = [nid for nid in node_ids if nid not in paused_nodes]
            pause_action = menu.addAction(f"Pause Active ({len(unpaused)})")
            pause_action.triggered.connect(lambda: self._set_nodes_paused(unpaused, True))
        else:
            pause_action = menu.addAction("Pause Selected Pipelines")
            pause_action.triggered.connect(lambda: self._set_nodes_paused(node_ids, True))
        
        menu.addSeparator()
        
        # Group by (Comment Box) action
        group_action = menu.addAction("Group by")
        group_action.triggered.connect(lambda: self._create_comment_box_for_nodes(node_ids))
        
        menu.addSeparator()
        
        # Duplicate action
        duplicate_action = menu.addAction("Duplicate Selected")
        duplicate_action.triggered.connect(lambda: self._duplicate_selected_nodes(node_ids))
        
        menu.addSeparator()
        
        # Delete actions
        delete_action = menu.addAction("Delete Selected")
        delete_action.triggered.connect(lambda: self._delete_selected_nodes(node_ids))
        
        all_ids = list(self.graph_model.nodes.keys())
        delete_all_action = menu.addAction("Delete All Pipelines")
        delete_all_action.triggered.connect(lambda: self._delete_selected_nodes(all_ids))
        
        # Show menu at cursor
        menu.exec(global_pos)
    
    # Keep old method names for compatibility
    def _show_selection_context_menu_at_cursor(self, selected_items: List[NodeItem], pos: QPointF) -> None:
        """Deprecated - redirects to show_box_selection_menu."""
        # Convert scene pos to global pos through views
        views = self.views()
        if views:
            view = views[0]
            view_pos = view.mapFromScene(pos)
            global_pos = view.mapToGlobal(view_pos.toPoint())
            self.show_box_selection_menu(global_pos, selected_items)
    
    def _show_selection_toolbar(self, selected_items: List[NodeItem], pos: Optional[QPointF] = None) -> None:
        """Deprecated - redirects to show_box_selection_menu."""
        if pos:
            self._show_selection_context_menu_at_cursor(selected_items, pos)
    
    def _duplicate_selected_nodes(self, node_ids: List[str]) -> None:
        """Duplicate selected nodes."""
        if not node_ids:
            return
        
        self._save_state()
        
        new_node_ids = []
        for node_id in node_ids:
            node = self.graph_model.nodes.get(node_id)
            if not node:
                continue
            
            # Create new node instance with same properties
            new_node_id = uuid.uuid4().hex
            new_node = NodeInstance(
                node_id=new_node_id,
                definition=node.definition,
                properties=dict(node.properties),  # Copy properties
                position=(node.position[0] + 50, node.position[1] + 50),  # Offset position
                status=NodeStatus.IDLE,
            )
            
            self.graph_model.add_node(new_node)
            item = NodeItem(new_node)
            item.setPos(QPointF(new_node.position[0], new_node.position[1]))
            self.addItem(item)
            self._node_items[new_node_id] = item
            new_node_ids.append(new_node_id)
        
        # Select the new nodes
        self.clearSelection()
        for new_node_id in new_node_ids:
            item = self._node_items.get(new_node_id)
            if item:
                item.setSelected(True)
        
        if new_node_ids:
            self.node_selected.emit(new_node_ids[0])
    
    def _remove_node(self, node_id: str) -> None:
        item = self._node_items.pop(node_id, None)
        if item:
            self.removeItem(item)
        self.graph_model.nodes.pop(node_id, None)
        to_remove = []
        for key, conn_item in self._connection_items.items():
            source_node, _, target_node, _ = key
            if source_node == node_id or target_node == node_id:
                to_remove.append(key)
                self.removeItem(conn_item)
        for key in to_remove:
            self._connection_items.pop(key, None)
        self.graph_model.connections = [
            c for c in self.graph_model.connections if c.source_node != node_id and c.target_node != node_id
        ]
        
        # Remove node from comment boxes
        for comment_box in self._comment_boxes.values():
            comment_box.remove_node(node_id)
            # Update comment box bounds
            comment_box.update_bounds()
            # If comment box is empty, we could optionally delete it, but let's keep it for now
        
        # Update graph model comment boxes
        for comment_id, comment_data in list(self.graph_model.comment_boxes.items()):
            node_ids = comment_data.get("node_ids", [])
            if node_id in node_ids:
                node_ids.remove(node_id)
                self.graph_model.update_comment_box(comment_id, node_ids=node_ids)

    def set_graph_model(self, graph: GraphModel) -> None:
        """Set the graph model and rebuild the scene."""
        self.clear()
        self._node_items.clear()
        self._connection_items.clear()
        self._comment_boxes.clear()
        self.graph_model = graph
        
        # Recreate node items
        for node in graph.nodes.values():
            item = NodeItem(node)
            item.setPos(QPointF(node.position[0], node.position[1]))
            self.addItem(item)
            self._node_items[node.node_id] = item
        
        # Recreate comment boxes
        for comment_id, comment_data in graph.comment_boxes.items():
            color_hex = comment_data.get("color", "#6496FF")
            color = QColor(color_hex)
            color.setAlpha(30)  # Semi-transparent
            comment_box = CommentBoxItem(
                comment_id,
                comment_data.get("name", "Comment"),
                color
            )
            position = comment_data.get("position", (0.0, 0.0))
            pos = QPointF(position[0], position[1])
            comment_box.setPos(pos)
            comment_box._last_position = pos  # Initialize position tracking
            
            # Add nodes to comment box
            for node_id in comment_data.get("node_ids", []):
                comment_box.add_node(node_id)
            
            self.addItem(comment_box)
            self._comment_boxes[comment_id] = comment_box
            
        # Update comment box bounds after all items are added
        for comment_box in self._comment_boxes.values():
            comment_box.update_bounds()
            
        # Recreate connection items
        for conn in graph.connections:
            source_item = self._node_items.get(conn.source_node)
            target_item = self._node_items.get(conn.target_node)
            
            if source_item and target_item:
                source_port = source_item.output_ports.get(conn.source_port)
                target_port = target_item.input_ports.get(conn.target_port)
                
                if source_port and target_port:
                    item = ConnectionItem(source_port, target_port)
                    self.addItem(item)
                    key = (conn.source_node, conn.source_port, conn.target_node, conn.target_port)
                    self._connection_items[key] = item

    def _notify_selection(self) -> None:
        items = [item for item in self.selectedItems() if isinstance(item, NodeItem)]
        if not items:
            self.node_selected.emit(None)
            # Hide selection context menu when no selection
            self._hide_selection_context_menu()
            return
        self.node_selected.emit(items[-1].instance.node_id)
        # Don't show menu here - wait for mouse release
    
    def _create_comment_box_for_nodes(self, node_ids: List[str]) -> None:
        """Create a comment box containing the specified nodes."""
        if not node_ids:
            return
        
        # Check if any of these nodes are already in a comment box
        existing_comment_boxes = []
        for comment_box in self._comment_boxes.values():
            for node_id in node_ids:
                if node_id in comment_box.contained_nodes:
                    existing_comment_boxes.append(comment_box.name)
                    break
        
        if existing_comment_boxes:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.warning(
                None,
                "Nodes Already Grouped",
                f"Some selected nodes are already in comment box(es): {', '.join(existing_comment_boxes)}\n\n"
                "Please remove nodes from existing comment boxes first."
            )
            return
        
        # Ask for comment box name
        name, ok = QInputDialog.getText(
            None,
            "Create Comment Box",
            "Enter name for the comment box:",
            text=f"Group ({len(node_ids)} nodes)"
        )
        
        if not ok or not name.strip():
            return  # User cancelled or entered empty name
        
        self._save_state()
        
        # Calculate bounding area of selected nodes
        min_x = float('inf')
        min_y = float('inf')
        max_x = float('-inf')
        max_y = float('-inf')
        
        for node_id in node_ids:
            node_item = self._node_items.get(node_id)
            if node_item:
                node_rect = node_item.boundingRect()
                node_pos = node_item.pos()
                scene_rect = node_rect.translated(node_pos)
                
                min_x = min(min_x, scene_rect.left())
                min_y = min(min_y, scene_rect.top())
                max_x = max(max_x, scene_rect.right())
                max_y = max(max_y, scene_rect.bottom())
        
        if min_x == float('inf'):
            return  # No valid nodes found
        
        # Calculate dimensions with padding
        padding = CommentBoxItem.PADDING
        title_height = CommentBoxItem.TITLE_HEIGHT
        
        width = max(200, max_x - min_x + padding * 2)
        height = max(100, max_y - min_y + padding * 2 + title_height)
        
        # Calculate center position
        center_x = (min_x + max_x) / 2
        center_y = (min_y + max_y) / 2
        
        # Generate comment ID
        comment_id = uuid.uuid4().hex
        
        # Get a random color (semi-transparent)
        color = random.choice(CommentBoxItem.COMMENT_COLORS)
        color_hex = color.name()
        
        # Create comment box with calculated dimensions
        comment_box = CommentBoxItem(comment_id, name.strip(), color)
        comment_box.width = width
        comment_box.height = height
        comment_box.setPos(center_x, center_y - title_height / 2)
        comment_box._last_position = QPointF(center_x, center_y - title_height / 2)  # Initialize position tracking
        
        # Add nodes to comment box
        for node_id in node_ids:
            comment_box.add_node(node_id)
        
        # Add to scene
        self.addItem(comment_box)
        self._comment_boxes[comment_id] = comment_box
        
        # Store in graph model
        position = (comment_box.pos().x(), comment_box.pos().y())
        self.graph_model.add_comment_box(comment_id, name.strip(), color_hex, position, node_ids)
        
        # Select the comment box
        self.clearSelection()
        comment_box.setSelected(True)
    
    def _change_comment_name(self, comment_id: str) -> None:
        """Change the name of a comment box."""
        comment_box = self._comment_boxes.get(comment_id)
        if not comment_box:
            return
        
        self._save_state()
        
        # Show input dialog
        new_name, ok = QInputDialog.getText(
            None,
            "Change Comment Name",
            "Enter new name:",
            text=comment_box.name
        )
        
        if ok and new_name.strip():
            comment_box.name = new_name.strip()
            comment_box.update()
            
            # Update graph model
            if comment_id in self.graph_model.comment_boxes:
                self.graph_model.update_comment_box(comment_id, name=new_name.strip())
    
    def _change_comment_color(self, comment_id: str) -> None:
        """Change the color of a comment box."""
        comment_box = self._comment_boxes.get(comment_id)
        if not comment_box:
            return
        
        self._save_state()
        
        # Show color dialog
        current_color = comment_box.color
        # Make it fully opaque for the dialog
        dialog_color = QColor(current_color)
        dialog_color.setAlpha(255)
        
        color = QColorDialog.getColor(dialog_color, None, "Select Comment Box Color")
        if color.isValid():
            # Set alpha for semi-transparency (30 for semi-opaque)
            color.setAlpha(30)
            comment_box.color = color
            comment_box.update()
            
            # Update graph model
            if comment_id in self.graph_model.comment_boxes:
                # Store without alpha for persistence
                color_hex = color.name()
                self.graph_model.update_comment_box(comment_id, color=color_hex)
    
    def _delete_comment_box(self, comment_id: str) -> None:
        """Delete a comment box."""
        comment_box = self._comment_boxes.get(comment_id)
        if not comment_box:
            return
        
        self._save_state()
        
        # Remove from scene
        self.removeItem(comment_box)
        self._comment_boxes.pop(comment_id, None)
        
        # Remove from graph model
        self.graph_model.remove_comment_box(comment_id)
    
    def _constrain_node_in_comment_boxes(self, node_id: str) -> None:
        """Constrain a node to stay within its comment box(es)."""
        node_item = self._node_items.get(node_id)
        if not node_item:
            return
        
        # Check all comment boxes
        for comment_box in self._comment_boxes.values():
            # Skip if comment box is currently moving nodes (prevents recursion)
            if not comment_box._moving_nodes:
                comment_box.constrain_node(node_item)
    
    def _update_comment_boxes_for_node(self, node_id: str) -> None:
        """Update all comment boxes that contain this node (called during and after movement)."""
        for comment_box in self._comment_boxes.values():
            if node_id in comment_box.contained_nodes:
                # Skip if comment box is currently moving or updating (prevents recursion)
                if comment_box._moving_nodes or comment_box._updating_bounds:
                    continue
                
                # Update bounds to fit all nodes (real-time during movement)
                # Skip position update to prevent recursion - only update size
                comment_box.update_bounds(skip_position_update=True)
                
                # Constrain the node to ensure it stays within bounds
                node_item = self._node_items.get(node_id)
                if node_item:
                    comment_box.constrain_node(node_item)
        
        # Ensure connections are refreshed after updating comment boxes
        # This handles cases where nodes move and connections need to update
        self.refresh_connections()


class NodeGraphView(QGraphicsView):
    node_drop_requested = Signal(str, dict, QPointF)
    right_clicked = Signal(QPointF)  # Emits scene position on right click

    def __init__(self, scene: NodeGraphScene) -> None:
        super().__init__(scene)
        self.setViewportUpdateMode(QGraphicsView.FullViewportUpdate)
        self.setDragMode(QGraphicsView.RubberBandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        # Modern dark grid background
        self.setBackgroundBrush(QColor(Colors.BACKGROUND_PRIMARY))
        self.setRenderHint(QPainter.Antialiasing, True)
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.setAcceptDrops(True)
        self._panning = False
        self._last_pan_pos = QPoint()
        self._right_click_drag_start = None
        self._right_click_drag_active = False
        self._right_click_rubber_band = None
        
        # Enable smooth scrolling and ensure scrollbars are always available
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        
        # Center the view on origin (0, 0) initially
        self.centerOn(0, 0)

    def wheelEvent(self, event) -> None:
        # Discrete zoom levels (like Unreal Blueprints)
        zoom_levels = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0]
        
        # Get current scale
        current_scale = self.transform().m11()
        
        # Find current zoom level index
        current_index = 0
        for i, level in enumerate(zoom_levels):
            if abs(current_scale - level) < 0.1:  # Within tolerance
                current_index = i
                break
            elif current_scale < level:
                current_index = i
                break
        else:
            current_index = len(zoom_levels) - 1
        
        # Determine direction
        if event.angleDelta().y() > 0:
            # Zoom in
            new_index = min(current_index + 1, len(zoom_levels) - 1)
        else:
            # Zoom out
            new_index = max(current_index - 1, 0)
        
        # Get target zoom level
        target_zoom = zoom_levels[new_index]
        
        # Calculate scale factor needed
        scale_factor = target_zoom / current_scale
        
        # Apply zoom centered on mouse position
        self.scale(scale_factor, scale_factor)

    # Drag and drop ------------------------------------------------------
    def dragEnterEvent(self, event) -> None:
        if self._accepts_mime(event.mimeData()):
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:
        if self._accepts_mime(event.mimeData()):
            event.acceptProposedAction()
            return
        super().dragMoveEvent(event)

    def dropEvent(self, event) -> None:
        if not self._accepts_mime(event.mimeData()):
            super().dropEvent(event)
            return
        scene_pos = self.mapToScene(event.position().toPoint())
        mime = event.mimeData()
        if mime.hasFormat(DATASET_MIME_TYPE):
            dataset_id = bytes(mime.data(DATASET_MIME_TYPE)).decode("utf-8")
            self.node_drop_requested.emit("dataset", {"dataset_id": dataset_id}, scene_pos)
        elif mime.hasFormat(NODE_MIME_TYPE):
            type_name = bytes(mime.data(NODE_MIME_TYPE)).decode("utf-8")
            self.node_drop_requested.emit("node", {"type_name": type_name}, scene_pos)
        elif mime.hasFormat(MODEL_MIME_TYPE):
            model_id = bytes(mime.data(MODEL_MIME_TYPE)).decode("utf-8")
            self.node_drop_requested.emit("model", {"model_id": model_id}, scene_pos)
        event.acceptProposedAction()

    def _accepts_mime(self, mime) -> bool:
        return mime.hasFormat(DATASET_MIME_TYPE) or mime.hasFormat(NODE_MIME_TYPE) or mime.hasFormat(MODEL_MIME_TYPE)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MiddleButton:
            # Middle button for panning
            self._panning = True
            self._last_pan_pos = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        elif event.button() == Qt.RightButton:
            item = self.itemAt(event.pos())
            if item is None:
                # Start right-click drag selection
                self._right_click_drag_start = event.pos()
                self._right_click_drag_active = True
                # Create rubber band rectangle
                scene_pos = self.mapToScene(event.pos())
                self._right_click_rubber_band = QGraphicsRectItem()
                self._right_click_rubber_band.setRect(QRectF(scene_pos, scene_pos))
                self._right_click_rubber_band.setPen(QPen(QColor(100, 150, 255, 200), 2, Qt.DashLine))
                self._right_click_rubber_band.setBrush(QBrush(QColor(100, 150, 255, 50)))
                self.scene().addItem(self._right_click_rubber_band)
                event.accept()
                return
            else:
                # Right-click on item - let the item handle it (it will select itself)
                super().mousePressEvent(event)
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._panning:
            delta = event.pos() - self._last_pan_pos
            self._last_pan_pos = event.pos()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            event.accept()
            return
        elif self._right_click_drag_active and self._right_click_drag_start:
            # Update rubber band rectangle
            scene_start = self.mapToScene(self._right_click_drag_start)
            scene_current = self.mapToScene(event.pos())
            
            if self._right_click_rubber_band:
                rect = QRectF(scene_start, scene_current).normalized()
                self._right_click_rubber_band.setRect(rect)
                
                # Select items within the rectangle
                scene: NodeGraphScene = self.scene()  # type: ignore[assignment]
                if isinstance(scene, NodeGraphScene):
                    # Clear current selection
                    scene.clearSelection()
                    # Select nodes within rectangle
                    for item in scene.items(rect):
                        if isinstance(item, NodeItem):
                            item.setSelected(True)
            
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MiddleButton and self._panning:
            self._panning = False
            self.setCursor(Qt.ArrowCursor)
            event.accept()
            return
        elif event.button() == Qt.LeftButton:
            # Check if we just completed a box selection (multiple nodes selected)
            scene: NodeGraphScene = self.scene()  # type: ignore[assignment]
            if isinstance(scene, NodeGraphScene):
                selected_items = [item for item in scene.selectedItems() if isinstance(item, NodeItem)]
                # Only show context menu if multiple nodes are selected (box selection)
                if len(selected_items) > 1:
                    # Show context menu at global cursor position
                    global_pos = event.globalPos()
                    scene.show_box_selection_menu(global_pos, selected_items)
        elif event.button() == Qt.RightButton:
            if self._right_click_drag_active:
                # End right-click drag selection
                self._right_click_drag_active = False
                
                # Remove rubber band
                if self._right_click_rubber_band:
                    self.scene().removeItem(self._right_click_rubber_band)
                    self._right_click_rubber_band = None
                
                scene: NodeGraphScene = self.scene()  # type: ignore[assignment]
                if isinstance(scene, NodeGraphScene):
                    selected_items = [item for item in scene.selectedItems() if isinstance(item, NodeItem)]
                    
                    # Check if we did a box selection (drag distance)
                    drag_distance = 0
                    if self._right_click_drag_start:
                        drag_distance = (event.pos() - self._right_click_drag_start).manhattanLength()
                    
                    if drag_distance > 5 and len(selected_items) > 0:
                        # Box selection completed - show context menu at cursor
                        global_pos = event.globalPos()
                        scene.show_box_selection_menu(global_pos, selected_items)
                    elif drag_distance <= 5:
                        # Just a click, not a drag
                        item = self.itemAt(event.pos())
                        if isinstance(item, NodeItem) and item.isSelected():
                            # Right-clicked on a selected node - show context menu
                            selected_nodes = [n for n in scene.selectedItems() if isinstance(n, NodeItem)]
                            if selected_nodes:
                                global_pos = event.globalPos()
                                scene.show_box_selection_menu(global_pos, selected_nodes)
                        elif isinstance(item, NodeItem):
                            # Clicking on a non-selected node - let the node handle it
                            super().mouseReleaseEvent(event)
                        elif item is None:
                            # Empty space - show popup palette
                            scene_pos = self.mapToScene(event.pos())
                            self.right_clicked.emit(scene_pos)
                
                self._right_click_drag_start = None
                event.accept()
                return
            else:
                # Right-click without drag - check if clicking on a node
                item = self.itemAt(event.pos())
                if isinstance(item, NodeItem):
                    # Node will handle its own context menu
                    super().mouseReleaseEvent(event)
                    return
                elif item is None:
                    # Empty space - show popup palette
                    scene_pos = self.mapToScene(event.pos())
                    self.right_clicked.emit(scene_pos)
                    event.accept()
                    return
        super().mouseReleaseEvent(event)
