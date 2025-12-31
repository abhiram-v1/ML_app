#include "interaction_manager.h"
#include "renderer.h"
#include "scene_node.h"
#include <QApplication>
#include <QVector4D>
#include <cmath>
#include <limits>

InteractionManager::InteractionManager(QObject* parent)
    : QObject(parent)
    , m_renderer(nullptr)
    , m_interactionMode(InteractionMode::None)
    , m_panEnabled(true)
    , m_zoomEnabled(true)
    , m_selectionEnabled(true)
    , m_hoverEnabled(true)
    , m_panButton(Qt::MiddleButton)
    , m_isPanning(false)
    , m_zoomLevel(1.0f)
    , m_selectionMode(SelectionMode::Rectangle)
    , m_isSelecting(false)
    , m_hoveredIndex(-1)
{
    m_viewTransform.setToIdentity();
}

InteractionManager::~InteractionManager() {
}

void InteractionManager::setSceneRoot(std::shared_ptr<SceneNode> root) {
    m_sceneRoot = root;
}

void InteractionManager::setRenderer(Renderer* renderer) {
    m_renderer = renderer;
}

void InteractionManager::setViewport(const QRectF& viewport) {
    m_viewport = viewport;
}

void InteractionManager::setInteractionMode(InteractionMode mode) {
    m_interactionMode = mode;
}

void InteractionManager::pan(float dx, float dy) {
    m_viewTransform.translate(dx, dy);
    emit viewChanged(m_viewTransform);
    if (m_renderer) {
        m_renderer->update();
    }
}

void InteractionManager::zoom(float factor, const QPointF& center) {
    // Zoom around center point
    QPointF worldCenter = screenToWorld(center);
    
    // Translate to origin
    m_viewTransform.translate(-worldCenter.x(), -worldCenter.y());
    
    // Scale
    m_zoomLevel *= factor;
    m_zoomLevel = std::max(0.1f, std::min(10.0f, m_zoomLevel));
    m_viewTransform.scale(factor, factor);
    
    // Translate back
    m_viewTransform.translate(worldCenter.x(), worldCenter.y());
    
    emit viewChanged(m_viewTransform);
    if (m_renderer) {
        m_renderer->update();
    }
}

void InteractionManager::resetView() {
    m_viewTransform.setToIdentity();
    m_zoomLevel = 1.0f;
    emit viewChanged(m_viewTransform);
    if (m_renderer) {
        m_renderer->update();
    }
}

void InteractionManager::clearSelection() {
    m_selection.clear();
    emit selectionChanged(m_selection);
}

void InteractionManager::setSelection(const std::vector<int>& indices) {
    m_selection = indices;
    emit selectionChanged(m_selection);
}

bool InteractionManager::handleMousePress(QMouseEvent* event) {
    QPointF screenPos = event->pos();
    QPointF worldPos = screenToWorld(screenPos);
    
    if (event->button() == m_panButton && m_panEnabled) {
        m_isPanning = true;
        m_lastPanPos = screenPos;
        emit interactionStarted();
        return true;
    }
    
    if (event->button() == Qt::LeftButton && m_selectionEnabled) {
        m_isSelecting = true;
        m_selectionStart = screenPos;
        m_selectionRect = QRectF();
        emit interactionStarted();
        return true;
    }
    
    // Hit test for single selection
    if (event->button() == Qt::LeftButton && m_selectionMode == SelectionMode::Single) {
        auto hitNode = hitTest(worldPos);
        if (hitNode) {
            // For now, just clear and add (would need to get index from node)
            clearSelection();
            // In real implementation, would extract index from node
        }
        return true;
    }
    
    return false;
}

bool InteractionManager::handleMouseMove(QMouseEvent* event) {
    QPointF screenPos = event->pos();
    QPointF worldPos = screenToWorld(screenPos);
    
    if (m_isPanning && (event->buttons() & m_panButton)) {
        QPointF delta = screenPos - m_lastPanPos;
        pan(delta.x(), delta.y());
        m_lastPanPos = screenPos;
        return true;
    }
    
    if (m_isSelecting && (event->buttons() & Qt::LeftButton)) {
        // Update selection rectangle
        m_selectionRect = QRectF(
            std::min(m_selectionStart.x(), screenPos.x()),
            std::min(m_selectionStart.y(), screenPos.y()),
            std::abs(screenPos.x() - m_selectionStart.x()),
            std::abs(screenPos.y() - m_selectionStart.y())
        );
        
        if (m_selectionMode == SelectionMode::Rectangle) {
            QRectF worldRect = QRectF(
                screenToWorld(m_selectionRect.topLeft()),
                screenToWorld(m_selectionRect.bottomRight())
            );
            updateSelection(worldRect);
        }
        
        if (m_renderer) {
            m_renderer->update();
        }
        return true;
    }
    
    // Hover detection
    if (m_hoverEnabled && !m_isPanning && !m_isSelecting) {
        updateHover(screenPos);
    }
    
    return false;
}

bool InteractionManager::handleMouseRelease(QMouseEvent* event) {
    if (event->button() == m_panButton && m_isPanning) {
        m_isPanning = false;
        emit interactionFinished();
        return true;
    }
    
    if (event->button() == Qt::LeftButton && m_isSelecting) {
        m_isSelecting = false;
        emit interactionFinished();
        return true;
    }
    
    return false;
}

bool InteractionManager::handleWheel(QWheelEvent* event) {
    if (!m_zoomEnabled) return false;
    
    float delta = event->angleDelta().y() / 120.0f; // Normalize wheel delta
    float zoomFactor = 1.0f + (delta * 0.1f); // 10% per step
    
    QPointF center = event->position();
    zoom(zoomFactor, center);
    
    return true;
}

bool InteractionManager::handleKeyPress(QKeyEvent* event) {
    // Keyboard navigation
    switch (event->key()) {
        case Qt::Key_Home:
            resetView();
            return true;
        case Qt::Key_Plus:
        case Qt::Key_Equal:
            zoom(1.1f, m_viewport.center());
            return true;
        case Qt::Key_Minus:
            zoom(0.9f, m_viewport.center());
            return true;
        case Qt::Key_Escape:
            clearSelection();
            return true;
        default:
            return false;
    }
}

bool InteractionManager::handleKeyRelease(QKeyEvent* event) {
    return false;
}

QMatrix4x4 InteractionManager::getViewTransform() const {
    return m_viewTransform;
}

void InteractionManager::setViewTransform(const QMatrix4x4& transform) {
    m_viewTransform = transform;
    emit viewChanged(m_viewTransform);
    if (m_renderer) {
        m_renderer->update();
    }
}

QPointF InteractionManager::screenToWorld(const QPointF& screenPos) const {
    // Transform screen coordinates to world coordinates
    // This is a simplified version - in full implementation would use proper matrix inversion
    QMatrix4x4 invTransform = m_viewTransform.inverted();
    QVector4D screenVec(screenPos.x(), screenPos.y(), 0.0f, 1.0f);
    QVector4D worldVec = invTransform * screenVec;
    return QPointF(worldVec.x(), worldVec.y());
}

QPointF InteractionManager::worldToScreen(const QPointF& worldPos) const {
    QVector4D worldVec(worldPos.x(), worldPos.y(), 0.0f, 1.0f);
    QVector4D screenVec = m_viewTransform * worldVec;
    return QPointF(screenVec.x(), screenVec.y());
}

std::shared_ptr<SceneNode> InteractionManager::hitTest(const QPointF& worldPos) const {
    if (!m_sceneRoot) return nullptr;
    
    // Simple bounding box test (can be enhanced with more sophisticated spatial queries)
    if (m_sceneRoot->containsPoint(worldPos)) {
        // Recursively check children
        for (auto& child : m_sceneRoot->getChildren()) {
            auto hit = hitTestRecursive(child, worldPos);
            if (hit) return hit;
        }
        return m_sceneRoot;
    }
    
    return nullptr;
}

std::shared_ptr<SceneNode> InteractionManager::hitTestRecursive(std::shared_ptr<SceneNode> node, const QPointF& worldPos) const {
    if (!node || !node->isVisible()) return nullptr;
    
    if (node->containsPoint(worldPos)) {
        // Check children first (they're on top)
        for (auto& child : node->getChildren()) {
            auto hit = hitTestRecursive(child, worldPos);
            if (hit) return hit;
        }
        return node;
    }
    
    return nullptr;
}

std::vector<int> InteractionManager::getPointsInRect(const QRectF& worldRect) const {
    // This would need to be implemented based on the actual data structure
    // For now, return empty vector
    std::vector<int> indices;
    
    // In real implementation, would:
    // 1. Traverse scene graph
    // 2. Find point nodes within rectangle
    // 3. Extract indices from nodes
    // 4. Return list of indices
    
    return indices;
}

void InteractionManager::updateHover(const QPointF& screenPos) {
    QPointF worldPos = screenToWorld(screenPos);
    auto hitNode = hitTest(worldPos);
    
    int newHoveredIndex = -1;
    if (hitNode) {
        // Extract index from node (would need node to store index)
        // For now, just set to 0 if hit
        newHoveredIndex = 0;
    }
    
    if (newHoveredIndex != m_hoveredIndex) {
        m_hoveredIndex = newHoveredIndex;
        emit hoverChanged(m_hoveredIndex);
    }
}

void InteractionManager::updateSelection(const QRectF& rect) {
    std::vector<int> indices = getPointsInRect(rect);
    setSelection(indices);
}

