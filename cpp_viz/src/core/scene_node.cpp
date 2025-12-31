#include "scene_node.h"
#include "renderer.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

SceneNode::SceneNode(const std::string& name)
    : m_name(name)
    , m_visible(true)
    , m_opacity(1.0f)
    , m_dirty(true)
    , m_layer(0)
    , m_worldTransformDirty(true)
    , m_boundsDirty(true)
{
    m_localTransform.setToIdentity();
    m_cachedWorldTransform.setToIdentity();
}

SceneNode::~SceneNode() {
    // Remove from parent
    removeFromParent();
    // Clear children (they will remove themselves)
    m_children.clear();
}

void SceneNode::addChild(std::shared_ptr<SceneNode> child) {
    if (!child) return;
    
    // Remove from old parent
    child->removeFromParent();
    
    // Add to this node
    m_children.push_back(child);
    child->m_parent = shared_from_this();
    child->markDirty();
    markDirty();
}

void SceneNode::removeChild(std::shared_ptr<SceneNode> child) {
    auto it = std::find(m_children.begin(), m_children.end(), child);
    if (it != m_children.end()) {
        (*it)->m_parent.reset();
        m_children.erase(it);
        markDirty();
    }
}

void SceneNode::removeFromParent() {
    auto parent = m_parent.lock();
    if (parent) {
        parent->removeChild(shared_from_this());
    }
}

void SceneNode::setPosition(float x, float y, float z) {
    m_localTransform(0, 3) = x;
    m_localTransform(1, 3) = y;
    m_localTransform(2, 3) = z;
    markDirty();
}

void SceneNode::setRotation(float angle) {
    // 2D rotation around Z-axis
    float c = std::cos(angle);
    float s = std::sin(angle);
    
    m_localTransform(0, 0) = c;
    m_localTransform(0, 1) = -s;
    m_localTransform(1, 0) = s;
    m_localTransform(1, 1) = c;
    
    markDirty();
}

void SceneNode::setScale(float sx, float sy) {
    m_localTransform(0, 0) = sx;
    m_localTransform(1, 1) = sy;
    markDirty();
}

void SceneNode::setTransform(const QMatrix4x4& transform) {
    m_localTransform = transform;
    markDirty();
}

QMatrix4x4 SceneNode::getLocalTransform() const {
    return m_localTransform;
}

QMatrix4x4 SceneNode::getWorldTransform() const {
    if (m_worldTransformDirty) {
        updateWorldTransform();
    }
    return m_cachedWorldTransform;
}

void SceneNode::updateWorldTransform() const {
    auto parent = m_parent.lock();
    if (parent) {
        m_cachedWorldTransform = parent->getWorldTransform() * m_localTransform;
    } else {
        m_cachedWorldTransform = m_localTransform;
    }
    m_worldTransformDirty = false;
}

void SceneNode::setVisible(bool visible) {
    if (m_visible != visible) {
        m_visible = visible;
        markDirty();
    }
}

void SceneNode::setOpacity(float opacity) {
    m_opacity = std::max(0.0f, std::min(1.0f, opacity));
    markDirty();
}

QRectF SceneNode::getWorldBounds() const {
    if (m_boundsDirty) {
        updateWorldBounds();
    }
    return m_cachedWorldBounds;
}

void SceneNode::updateWorldBounds() const {
    QRectF localBounds = getLocalBounds();
    
    if (localBounds.isEmpty()) {
        m_cachedWorldBounds = QRectF();
        m_boundsDirty = false;
        return;
    }
    
    // Transform bounding box corners
    QMatrix4x4 worldTransform = getWorldTransform();
    
    QPointF corners[4] = {
        QPointF(localBounds.left(), localBounds.top()),
        QPointF(localBounds.right(), localBounds.top()),
        QPointF(localBounds.right(), localBounds.bottom()),
        QPointF(localBounds.left(), localBounds.bottom())
    };
    
    float minX = std::numeric_limits<float>::max();
    float maxX = std::numeric_limits<float>::lowest();
    float minY = std::numeric_limits<float>::max();
    float maxY = std::numeric_limits<float>::lowest();
    
    for (int i = 0; i < 4; ++i) {
        QVector4D corner(corners[i].x(), corners[i].y(), 0.0f, 1.0f);
        QVector4D transformed = worldTransform * corner;
        
        minX = std::min(minX, transformed.x());
        maxX = std::max(maxX, transformed.x());
        minY = std::min(minY, transformed.y());
        maxY = std::max(maxY, transformed.y());
    }
    
    m_cachedWorldBounds = QRectF(minX, minY, maxX - minX, maxY - minY);
    m_boundsDirty = false;
}

bool SceneNode::containsPoint(const QPointF& worldPoint) const {
    QRectF bounds = getWorldBounds();
    return bounds.contains(worldPoint);
}

void SceneNode::render(Renderer* renderer, const QMatrix4x4& parentTransform) {
    if (!m_visible || m_opacity <= 0.0f) {
        return;
    }
    
    QMatrix4x4 worldTransform = parentTransform * m_localTransform;
    
    // Render this node
    renderImpl(renderer, worldTransform);
    
    // Render children (sorted by layer)
    std::vector<std::shared_ptr<SceneNode>> sortedChildren = m_children;
    std::sort(sortedChildren.begin(), sortedChildren.end(),
              [](const std::shared_ptr<SceneNode>& a, const std::shared_ptr<SceneNode>& b) {
                  return a->getLayer() < b->getLayer();
              });
    
    for (auto& child : sortedChildren) {
        child->render(renderer, worldTransform);
    }
}

void SceneNode::update(float deltaTime) {
    if (!m_visible) {
        return;
    }
    
    updateImpl(deltaTime);
    
    // Update children
    for (auto& child : m_children) {
        child->update(deltaTime);
    }
}

void SceneNode::markDirty() {
    m_dirty = true;
    m_worldTransformDirty = true;
    m_boundsDirty = true;
    
    // Propagate to children
    for (auto& child : m_children) {
        child->markDirty();
    }
}

void SceneNode::clearDirty() {
    m_dirty = false;
}

void SceneNode::invalidateBounds() {
    m_boundsDirty = true;
    markDirty();
}

