#ifndef SCENE_NODE_H
#define SCENE_NODE_H

#include <QMatrix4x4>
#include <QVector4D>
#include <QRectF>
#include <QColor>
#include <QPointF>
#include <memory>
#include <vector>
#include <string>
#include <limits>

// Forward declarations
class Renderer;
class InteractionManager;

/**
 * Base class for all nodes in the scene graph.
 * Implements hierarchical transformations and visibility management.
 */
class SceneNode : public std::enable_shared_from_this<SceneNode> {
public:
    SceneNode(const std::string& name = "");
    virtual ~SceneNode();

    // Hierarchy
    void addChild(std::shared_ptr<SceneNode> child);
    void removeChild(std::shared_ptr<SceneNode> child);
    void removeFromParent();
    std::shared_ptr<SceneNode> getParent() const { return m_parent.lock(); }
    const std::vector<std::shared_ptr<SceneNode>>& getChildren() const { return m_children; }

    // Transform
    void setPosition(float x, float y, float z = 0.0f);
    void setRotation(float angle); // 2D rotation around Z-axis
    void setScale(float sx, float sy);
    void setTransform(const QMatrix4x4& transform);
    QMatrix4x4 getLocalTransform() const;
    QMatrix4x4 getWorldTransform() const;

    // Visibility
    void setVisible(bool visible);
    bool isVisible() const { return m_visible; }
    void setOpacity(float opacity); // 0.0 to 1.0
    float getOpacity() const { return m_opacity; }

    // Bounding box
    virtual QRectF getLocalBounds() const = 0;
    QRectF getWorldBounds() const;
    bool containsPoint(const QPointF& worldPoint) const;

    // Rendering
    virtual void render(Renderer* renderer, const QMatrix4x4& parentTransform);
    virtual void update(float deltaTime); // For animations

    // Dirty flag management
    void markDirty();
    bool isDirty() const { return m_dirty; }
    void clearDirty();

    // Name and identification
    std::string getName() const { return m_name; }
    void setName(const std::string& name) { m_name = name; }

    // Layer (for rendering order)
    void setLayer(int layer) { m_layer = layer; }
    int getLayer() const { return m_layer; }

protected:
    // Override in derived classes for custom rendering
    virtual void renderImpl(Renderer* renderer, const QMatrix4x4& worldTransform) = 0;
    virtual void updateImpl(float deltaTime) {} // Override for custom update logic

    // Helper for derived classes
    void invalidateBounds();

private:
    std::string m_name;
    std::weak_ptr<SceneNode> m_parent;
    std::vector<std::shared_ptr<SceneNode>> m_children;

    // Transform
    QMatrix4x4 m_localTransform;
    mutable QMatrix4x4 m_cachedWorldTransform;
    mutable bool m_worldTransformDirty;

    // Visibility
    bool m_visible;
    float m_opacity;

    // Bounding box
    mutable QRectF m_cachedWorldBounds;
    mutable bool m_boundsDirty;

    // State
    bool m_dirty;
    int m_layer; // Rendering layer (lower = rendered first)

    void updateWorldTransform() const;
    void updateWorldBounds() const;
};

#endif // SCENE_NODE_H

