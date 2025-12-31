#include "modern_chart_widget.h"
#include <QResizeEvent>
#include <QTimer>
#include <QVector3D>
#include <chrono>

ModernChartWidget::ModernChartWidget(QWidget* parent)
    : QWidget(parent)
    , m_renderer(nullptr)
    , m_interactionManager(nullptr)
{
    setMinimumSize(400, 300);
    
    // Create layout
    QVBoxLayout* layout = new QVBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);
    
    // Create renderer
    m_renderer = new Renderer(this);
    layout->addWidget(m_renderer);
    
    // Create interaction manager
    m_interactionManager = new InteractionManager(this);
    m_interactionManager->setRenderer(m_renderer);
    
    // Connect signals
    connect(m_renderer, &Renderer::frameRendered, this, &ModernChartWidget::onFrameRendered);
    connect(m_interactionManager, &InteractionManager::viewChanged, this, &ModernChartWidget::onViewChanged);
    connect(m_interactionManager, &InteractionManager::selectionChanged, this, &ModernChartWidget::onSelectionChanged);
    connect(m_interactionManager, &InteractionManager::hoverChanged, this, &ModernChartWidget::onHoverChanged);
    
    // Setup animation timer
    m_animationTimer = new QTimer(this);
    connect(m_animationTimer, &QTimer::timeout, this, &ModernChartWidget::updateAnimations);
    m_animationTimer->start(16); // ~60 FPS
    
    m_lastUpdateTime = std::chrono::high_resolution_clock::now();
    
    // Enable mouse tracking for hover
    setMouseTracking(true);
    setFocusPolicy(Qt::StrongFocus);
}

ModernChartWidget::~ModernChartWidget() {
    if (m_animationTimer) {
        m_animationTimer->stop();
    }
}

void ModernChartWidget::setRootNode(std::shared_ptr<SceneNode> root) {
    m_rootNode = root;
    if (m_renderer) {
        m_renderer->setRootNode(root);
    }
    if (m_interactionManager) {
        m_interactionManager->setSceneRoot(root);
    }
}

void ModernChartWidget::resetView() {
    if (m_interactionManager) {
        m_interactionManager->resetView();
    }
}

void ModernChartWidget::setViewTransform(const QMatrix4x4& transform) {
    if (m_interactionManager) {
        m_interactionManager->setViewTransform(transform);
    }
}

QMatrix4x4 ModernChartWidget::getViewTransform() const {
    if (m_interactionManager) {
        return m_interactionManager->getViewTransform();
    }
    return QMatrix4x4();
}

void ModernChartWidget::animateToView(const QMatrix4x4& targetTransform, float duration) {
    if (!m_interactionManager) return;
    
    QMatrix4x4 currentTransform = m_interactionManager->getViewTransform();
    
    // Animate each component of the transform
    // For simplicity, animate translation and scale
    QVector3D currentTranslation = currentTransform.column(3).toVector3D();
    QVector3D targetTranslation = targetTransform.column(3).toVector3D();
    
    // Get scale from transform
    float currentScale = currentTransform(0, 0);
    float targetScale = targetTransform(0, 0);
    
    // Animate translation X
    m_animationManager.addAnimation<float>(
        currentTranslation.x(), targetTranslation.x(), duration,
        [this](float x) {
            if (m_interactionManager) {
                QMatrix4x4 transform = m_interactionManager->getViewTransform();
                transform(0, 3) = x;
                m_interactionManager->setViewTransform(transform);
            }
        }
    );
    
    // Animate translation Y
    m_animationManager.addAnimation<float>(
        currentTranslation.y(), targetTranslation.y(), duration,
        [this](float y) {
            if (m_interactionManager) {
                QMatrix4x4 transform = m_interactionManager->getViewTransform();
                transform(1, 3) = y;
                m_interactionManager->setViewTransform(transform);
            }
        }
    );
    
    // Animate scale
    m_animationManager.addAnimation<float>(
        currentScale, targetScale, duration,
        [this](float scale) {
            if (m_interactionManager) {
                QMatrix4x4 transform = m_interactionManager->getViewTransform();
                transform(0, 0) = scale;
                transform(1, 1) = scale;
                m_interactionManager->setViewTransform(transform);
            }
        }
    );
}

void ModernChartWidget::resizeEvent(QResizeEvent* event) {
    QWidget::resizeEvent(event);
    if (m_interactionManager && m_renderer) {
        m_interactionManager->setViewport(QRectF(0, 0, width(), height()));
    }
}

void ModernChartWidget::mousePressEvent(QMouseEvent* event) {
    if (m_interactionManager && m_interactionManager->handleMousePress(event)) {
        return;
    }
    QWidget::mousePressEvent(event);
}

void ModernChartWidget::mouseMoveEvent(QMouseEvent* event) {
    if (m_interactionManager && m_interactionManager->handleMouseMove(event)) {
        return;
    }
    QWidget::mouseMoveEvent(event);
}

void ModernChartWidget::mouseReleaseEvent(QMouseEvent* event) {
    if (m_interactionManager && m_interactionManager->handleMouseRelease(event)) {
        return;
    }
    QWidget::mouseReleaseEvent(event);
}

void ModernChartWidget::wheelEvent(QWheelEvent* event) {
    if (m_interactionManager && m_interactionManager->handleWheel(event)) {
        return;
    }
    QWidget::wheelEvent(event);
}

void ModernChartWidget::keyPressEvent(QKeyEvent* event) {
    if (m_interactionManager && m_interactionManager->handleKeyPress(event)) {
        return;
    }
    QWidget::keyPressEvent(event);
}

void ModernChartWidget::keyReleaseEvent(QKeyEvent* event) {
    if (m_interactionManager && m_interactionManager->handleKeyRelease(event)) {
        return;
    }
    QWidget::keyReleaseEvent(event);
}

void ModernChartWidget::onFrameRendered() {
    // Can be used for frame counting, performance monitoring, etc.
}

void ModernChartWidget::onViewChanged(const QMatrix4x4& transform) {
    // Emit signal if needed for Python callbacks
}

void ModernChartWidget::onSelectionChanged(const std::vector<int>& indices) {
    // Emit signal if needed for Python callbacks
}

void ModernChartWidget::onHoverChanged(int index) {
    // Emit signal if needed for Python callbacks
}

void ModernChartWidget::updateAnimations() {
    auto currentTime = std::chrono::high_resolution_clock::now();
    auto deltaTime = std::chrono::duration<float>(currentTime - m_lastUpdateTime).count();
    m_lastUpdateTime = currentTime;
    
    if (deltaTime > 0 && m_animationManager.hasActiveAnimations()) {
        m_animationManager.update(deltaTime);
        if (m_renderer) {
            m_renderer->update();
        }
    }
}

Renderer* ModernChartWidget::getRenderer() {
    return m_renderer;
}

InteractionManager* ModernChartWidget::getInteractionManager() {
    return m_interactionManager;
}

AnimationManager* ModernChartWidget::getAnimationManager() {
    return &m_animationManager;
}

