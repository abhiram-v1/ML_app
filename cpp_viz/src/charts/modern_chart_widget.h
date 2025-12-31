#ifndef MODERN_CHART_WIDGET_H
#define MODERN_CHART_WIDGET_H

#include "../core/renderer.h"
#include "../core/interaction_manager.h"
#include "../core/animation_system.h"
#include "../core/scene_node.h"
#include <QWidget>
#include <QVBoxLayout>
#include <memory>

/**
 * Widget that wraps the modern GPU renderer and provides a Qt widget interface.
 */
class ModernChartWidget : public QWidget {
    Q_OBJECT

public:
    explicit ModernChartWidget(QWidget* parent = nullptr);
    ~ModernChartWidget();

    // Set the root scene node
    void setRootNode(std::shared_ptr<SceneNode> root);

    // Get renderer (for programmatic control)
    Renderer* getRenderer();

    // Get interaction manager
    InteractionManager* getInteractionManager();

    // Get animation manager
    AnimationManager* getAnimationManager();

    // View control
    void resetView();
    void setViewTransform(const QMatrix4x4& transform);
    QMatrix4x4 getViewTransform() const;

    // Animation control
    void animateToView(const QMatrix4x4& targetTransform, float duration = 0.5f);

protected:
    void resizeEvent(QResizeEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void mouseReleaseEvent(QMouseEvent* event) override;
    void wheelEvent(QWheelEvent* event) override;
    void keyPressEvent(QKeyEvent* event) override;
    void keyReleaseEvent(QKeyEvent* event) override;

private slots:
    void onFrameRendered();
    void onViewChanged(const QMatrix4x4& transform);
    void onSelectionChanged(const std::vector<int>& indices);
    void onHoverChanged(int index);

private:
    Renderer* m_renderer;
    InteractionManager* m_interactionManager;
    AnimationManager m_animationManager;
    std::shared_ptr<SceneNode> m_rootNode;
    
    // Animation timer
    QTimer* m_animationTimer;
    std::chrono::high_resolution_clock::time_point m_lastUpdateTime;
    
    void updateAnimations();
};

#endif // MODERN_CHART_WIDGET_H

