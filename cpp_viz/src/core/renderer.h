#ifndef RENDERER_H
#define RENDERER_H

#include <QOpenGLWidget>
#include <QOpenGLFunctions>
#include <QOpenGLShaderProgram>
#include <QOpenGLBuffer>
#include <QOpenGLVertexArrayObject>
#include <QOpenGLFramebufferObject>
#include <QMatrix4x4>
#include <QColor>
#include <QPointF>
#include <QRectF>
#include <memory>
#include <vector>
#include <string>
#include <map>
#include <chrono>

class SceneNode;

/**
 * GPU-accelerated renderer using OpenGL.
 * Handles all rendering operations including batching, shaders, and post-processing.
 */
class Renderer : public QOpenGLWidget, protected QOpenGLFunctions {
    Q_OBJECT

public:
    explicit Renderer(QWidget* parent = nullptr);
    ~Renderer();

    // Initialization
    void initializeGL() override;
    void resizeGL(int w, int h) override;
    void paintGL() override;

    // Scene rendering
    void setRootNode(std::shared_ptr<SceneNode> root);
    void render();

    // Viewport and camera
    void setViewport(int x, int y, int width, int height);
    void setProjectionMatrix(const QMatrix4x4& projection);
    void setViewMatrix(const QMatrix4x4& view);
    QMatrix4x4 getProjectionMatrix() const { return m_projectionMatrix; }
    QMatrix4x4 getViewMatrix() const { return m_viewMatrix; }

    // Rendering state
    void setClearColor(const QColor& color);
    void enableDepthTest(bool enable);
    void enableBlending(bool enable);
    void setBlendMode(int srcFactor, int dstFactor);

    // Shader management
    bool loadShader(const std::string& name, const std::string& vertexSource, const std::string& fragmentSource);
    void useShader(const std::string& name);
    QOpenGLShaderProgram* getCurrentShader() { return m_currentShader; }

    // Primitive rendering (for immediate mode or custom rendering)
    void drawLine(const QPointF& start, const QPointF& end, const QColor& color, float width = 1.0f);
    void drawRect(const QRectF& rect, const QColor& fillColor, const QColor& borderColor = QColor(), float borderWidth = 0.0f);
    void drawCircle(const QPointF& center, float radius, const QColor& fillColor, const QColor& borderColor = QColor(), float borderWidth = 0.0f);
    void drawPolyline(const std::vector<QPointF>& points, const QColor& color, float width = 1.0f);
    void drawPoints(const std::vector<QPointF>& points, const QColor& color, float size = 1.0f);

    // Text rendering (using Qt's text rendering for now, can be upgraded to GPU text later)
    void drawText(const QPointF& position, const std::string& text, const QColor& color, int fontSize = 12);

    // Anti-aliasing
    void setMSAAEnabled(bool enabled);
    bool isMSAAEnabled() const { return m_msaaEnabled; }

    // Performance
    int getFrameCount() const { return m_frameCount; }
    float getAverageFPS() const;
    void resetStats();

signals:
    void frameRendered();

private:
    // OpenGL state
    QOpenGLContext* m_context;
    std::shared_ptr<SceneNode> m_rootNode;
    
    // Matrices
    QMatrix4x4 m_projectionMatrix;
    QMatrix4x4 m_viewMatrix;
    
    // Shaders
    std::map<std::string, std::unique_ptr<QOpenGLShaderProgram>> m_shaders;
    QOpenGLShaderProgram* m_currentShader;
    
    // Default shaders
    void createDefaultShaders();
    
    // Rendering state
    QColor m_clearColor;
    bool m_depthTestEnabled;
    bool m_blendingEnabled;
    int m_blendSrcFactor;
    int m_blendDstFactor;
    
    // Anti-aliasing
    bool m_msaaEnabled;
    QOpenGLFramebufferObject* m_msaaFramebuffer;
    
    // Performance tracking
    int m_frameCount;
    std::chrono::high_resolution_clock::time_point m_lastFrameTime;
    std::vector<float> m_frameTimes; // For FPS calculation
    
    // Helper methods
    void setupGLState();
    void restoreGLState();
    QOpenGLShaderProgram* getDefaultShader();
};

#endif // RENDERER_H

