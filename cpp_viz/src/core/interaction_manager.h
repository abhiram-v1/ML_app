#ifndef INTERACTION_MANAGER_H
#define INTERACTION_MANAGER_H

#include <QObject>
#include <QMatrix4x4>
#include <QPointF>
#include <QRectF>
#include <QMouseEvent>
#include <QWheelEvent>
#include <QKeyEvent>
#include <vector>
#include <memory>
#include <functional>

class SceneNode;
class Renderer;

/**
 * Manages all user interactions with the visualization.
 * Handles pan, zoom, selection, hover, and keyboard navigation.
 */
class InteractionManager : public QObject {
    Q_OBJECT

public:
    enum class InteractionMode {
        None,
        Pan,
        Zoom,
        Select,
        Brush
    };

    enum class SelectionMode {
        Single,
        Multiple,
        Rectangle,
        Lasso
    };

    explicit InteractionManager(QObject* parent = nullptr);
    ~InteractionManager();

    // Setup
    void setSceneRoot(std::shared_ptr<SceneNode> root);
    void setRenderer(Renderer* renderer);
    void setViewport(const QRectF& viewport);

    // Interaction mode
    void setInteractionMode(InteractionMode mode);
    InteractionMode getInteractionMode() const { return m_interactionMode; }

    // Pan/Zoom
    void setPanEnabled(bool enabled) { m_panEnabled = enabled; }
    void setZoomEnabled(bool enabled) { m_zoomEnabled = enabled; }
    void setPanButton(Qt::MouseButton button) { m_panButton = button; }
    
    void pan(float dx, float dy);
    void zoom(float factor, const QPointF& center);
    void resetView();

    // Selection
    void setSelectionMode(SelectionMode mode) { m_selectionMode = mode; }
    void setSelectionEnabled(bool enabled) { m_selectionEnabled = enabled; }
    void clearSelection();
    void setSelection(const std::vector<int>& indices);
    std::vector<int> getSelection() const { return m_selection; }

    // Hover
    void setHoverEnabled(bool enabled) { m_hoverEnabled = enabled; }
    int getHoveredIndex() const { return m_hoveredIndex; }

    // View transform
    QMatrix4x4 getViewTransform() const;
    void setViewTransform(const QMatrix4x4& transform);

    // Event handlers (call from widget)
    bool handleMousePress(QMouseEvent* event);
    bool handleMouseMove(QMouseEvent* event);
    bool handleMouseRelease(QMouseEvent* event);
    bool handleWheel(QWheelEvent* event);
    bool handleKeyPress(QKeyEvent* event);
    bool handleKeyRelease(QKeyEvent* event);

signals:
    void selectionChanged(const std::vector<int>& indices);
    void hoverChanged(int index);
    void viewChanged(const QMatrix4x4& transform);
    void interactionStarted();
    void interactionFinished();

private:
    // Scene and rendering
    std::shared_ptr<SceneNode> m_sceneRoot;
    Renderer* m_renderer;
    QRectF m_viewport;

    // Interaction state
    InteractionMode m_interactionMode;
    bool m_panEnabled;
    bool m_zoomEnabled;
    bool m_selectionEnabled;
    bool m_hoverEnabled;
    Qt::MouseButton m_panButton;

    // Pan state
    bool m_isPanning;
    QPointF m_lastPanPos;
    QMatrix4x4 m_viewTransform;

    // Zoom state
    float m_zoomLevel;
    QPointF m_zoomCenter;

    // Selection state
    SelectionMode m_selectionMode;
    std::vector<int> m_selection;
    bool m_isSelecting;
    QPointF m_selectionStart;
    QRectF m_selectionRect;

    // Hover state
    int m_hoveredIndex;
    QPointF m_lastHoverPos;

    // Helper methods
    QPointF screenToWorld(const QPointF& screenPos) const;
    QPointF worldToScreen(const QPointF& worldPos) const;
    std::shared_ptr<SceneNode> hitTest(const QPointF& worldPos) const;
    std::shared_ptr<SceneNode> hitTestRecursive(std::shared_ptr<SceneNode> node, const QPointF& worldPos) const;
    std::vector<int> getPointsInRect(const QRectF& worldRect) const;
    void updateHover(const QPointF& screenPos);
    void updateSelection(const QRectF& rect);
};

#endif // INTERACTION_MANAGER_H

