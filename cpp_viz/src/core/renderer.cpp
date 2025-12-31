#include "renderer.h"
#include "scene_node.h"
#include <QOpenGLContext>
#include <QPainter>
#include <QFont>
#include <QFontMetrics>
#include <algorithm>
#include <cmath>
#include <limits>

// Default vertex shader for 2D rendering
static const char* DEFAULT_VERTEX_SHADER = R"(
#version 330 core
layout(location = 0) in vec2 position;
layout(location = 1) in vec4 color;

uniform mat4 projection;
uniform mat4 view;
uniform mat4 model;

out vec4 fragColor;

void main() {
    gl_Position = projection * view * model * vec4(position, 0.0, 1.0);
    fragColor = color;
}
)";

// Default fragment shader with anti-aliasing
static const char* DEFAULT_FRAGMENT_SHADER = R"(
#version 330 core
in vec4 fragColor;
out vec4 FragColor;

void main() {
    FragColor = fragColor;
}
)";

Renderer::Renderer(QWidget* parent)
    : QOpenGLWidget(parent)
    , m_context(nullptr)
    , m_currentShader(nullptr)
    , m_clearColor(QColor(30, 30, 30))
    , m_depthTestEnabled(false)
    , m_blendingEnabled(true)
    , m_blendSrcFactor(GL_SRC_ALPHA)
    , m_blendDstFactor(GL_ONE_MINUS_SRC_ALPHA)
    , m_msaaEnabled(false)
    , m_msaaFramebuffer(nullptr)
    , m_frameCount(0)
{
    setUpdateBehavior(QOpenGLWidget::PartialUpdate);
}

Renderer::~Renderer() {
    QOpenGLContext* context = QOpenGLContext::currentContext();
    bool hasValidContext = (context != nullptr && context->isValid());
    
    if (hasValidContext) {
        makeCurrent();
    }
    
    m_shaders.clear();
    if (m_msaaFramebuffer) {
        delete m_msaaFramebuffer;
        m_msaaFramebuffer = nullptr;
    }
    
    if (hasValidContext) {
        doneCurrent();
    }
}

void Renderer::initializeGL() {
    initializeOpenGLFunctions();
    m_context = QOpenGLContext::currentContext();
    
    // Setup OpenGL state
    setupGLState();
    
    // Create default shaders
    createDefaultShaders();
    
    // Initialize timing
    m_lastFrameTime = std::chrono::high_resolution_clock::now();
    m_frameTimes.reserve(60); // Store last 60 frames
}

void Renderer::resizeGL(int w, int h) {
    glViewport(0, 0, w, h);
    
    // Update projection matrix (orthographic for 2D)
    m_projectionMatrix.setToIdentity();
    m_projectionMatrix.ortho(0, w, h, 0, -1, 1);
    
    // Setup MSAA framebuffer if enabled
    if (m_msaaEnabled) {
        if (m_msaaFramebuffer) {
            delete m_msaaFramebuffer;
        }
        QOpenGLFramebufferObjectFormat format;
        format.setSamples(4);
        format.setInternalTextureFormat(GL_RGBA8);
        m_msaaFramebuffer = new QOpenGLFramebufferObject(w, h, format);
    }
}

void Renderer::paintGL() {
    // Update frame timing
    auto currentTime = std::chrono::high_resolution_clock::now();
    auto deltaTime = std::chrono::duration<float>(currentTime - m_lastFrameTime).count();
    m_lastFrameTime = currentTime;
    
    if (deltaTime > 0) {
        m_frameTimes.push_back(1.0f / deltaTime);
        if (m_frameTimes.size() > 60) {
            m_frameTimes.erase(m_frameTimes.begin());
        }
    }
    
    m_frameCount++;
    
    // Clear
    glClearColor(m_clearColor.redF(), m_clearColor.greenF(), m_clearColor.blueF(), m_clearColor.alphaF());
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    
    // Setup state
    setupGLState();
    
    // Bind MSAA framebuffer if enabled
    if (m_msaaEnabled && m_msaaFramebuffer) {
        m_msaaFramebuffer->bind();
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    }
    
    // Render scene
    if (m_rootNode) {
        QMatrix4x4 identity;
        m_rootNode->render(this, identity);
    }
    
    // Resolve MSAA if enabled
    if (m_msaaEnabled && m_msaaFramebuffer) {
        m_msaaFramebuffer->release();
        QOpenGLFramebufferObject::blitFramebuffer(
            nullptr, m_msaaFramebuffer,
            GL_COLOR_BUFFER_BIT
        );
    }
    
    emit frameRendered();
}

void Renderer::setRootNode(std::shared_ptr<SceneNode> root) {
    m_rootNode = root;
    update();
}

void Renderer::render() {
    update(); // Trigger repaint
}

void Renderer::setViewport(int x, int y, int width, int height) {
    glViewport(x, y, width, height);
}

void Renderer::setProjectionMatrix(const QMatrix4x4& projection) {
    m_projectionMatrix = projection;
}

void Renderer::setViewMatrix(const QMatrix4x4& view) {
    m_viewMatrix = view;
}

void Renderer::setClearColor(const QColor& color) {
    m_clearColor = color;
}

void Renderer::enableDepthTest(bool enable) {
    m_depthTestEnabled = enable;
}

void Renderer::enableBlending(bool enable) {
    m_blendingEnabled = enable;
}

void Renderer::setBlendMode(int srcFactor, int dstFactor) {
    m_blendSrcFactor = srcFactor;
    m_blendDstFactor = dstFactor;
}

bool Renderer::loadShader(const std::string& name, const std::string& vertexSource, const std::string& fragmentSource) {
    auto shader = std::make_unique<QOpenGLShaderProgram>();
    
    if (!shader->addShaderFromSourceCode(QOpenGLShader::Vertex, vertexSource.c_str())) {
        qWarning() << "Failed to compile vertex shader:" << shader->log();
        return false;
    }
    
    if (!shader->addShaderFromSourceCode(QOpenGLShader::Fragment, fragmentSource.c_str())) {
        qWarning() << "Failed to compile fragment shader:" << shader->log();
        return false;
    }
    
    if (!shader->link()) {
        qWarning() << "Failed to link shader:" << shader->log();
        return false;
    }
    
    m_shaders[name] = std::move(shader);
    return true;
}

void Renderer::useShader(const std::string& name) {
    auto it = m_shaders.find(name);
    if (it != m_shaders.end()) {
        m_currentShader = it->second.get();
        m_currentShader->bind();
        
        // Set common uniforms
        m_currentShader->setUniformValue("projection", m_projectionMatrix);
        m_currentShader->setUniformValue("view", m_viewMatrix);
    } else {
        m_currentShader = getDefaultShader();
        if (m_currentShader) {
            m_currentShader->bind();
        }
    }
}

void Renderer::drawLine(const QPointF& start, const QPointF& end, const QColor& color, float width) {
    QOpenGLShaderProgram* shader = getDefaultShader();
    if (!shader) return;
    
    shader->bind();
    shader->setUniformValue("projection", m_projectionMatrix);
    shader->setUniformValue("view", m_viewMatrix);
    shader->setUniformValue("model", QMatrix4x4());
    
    // Use QPainter for now (can be optimized with VBO later)
    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing);
    QPen pen(color);
    pen.setWidthF(width);
    painter.setPen(pen);
    painter.drawLine(start, end);
}

void Renderer::drawRect(const QRectF& rect, const QColor& fillColor, const QColor& borderColor, float borderWidth) {
    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing);
    
    if (fillColor.alpha() > 0) {
        painter.fillRect(rect, fillColor);
    }
    
    if (borderWidth > 0 && borderColor.alpha() > 0) {
        QPen pen(borderColor);
        pen.setWidthF(borderWidth);
        painter.setPen(pen);
        painter.setBrush(Qt::NoBrush);
        painter.drawRect(rect);
    }
}

void Renderer::drawCircle(const QPointF& center, float radius, const QColor& fillColor, const QColor& borderColor, float borderWidth) {
    // Validate inputs to prevent NaN warnings
    if (!std::isfinite(center.x()) || !std::isfinite(center.y()) || 
        !std::isfinite(radius) || radius <= 0.0f || radius > 10000.0f) {
        return; // Skip invalid circle
    }
    
    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing);
    
    QRectF rect(center.x() - radius, center.y() - radius, radius * 2, radius * 2);
    
    // Validate rect dimensions
    if (!std::isfinite(rect.x()) || !std::isfinite(rect.y()) || 
        !std::isfinite(rect.width()) || !std::isfinite(rect.height()) ||
        rect.width() <= 0 || rect.height() <= 0) {
        return;
    }
    
    if (fillColor.alpha() > 0) {
        painter.setBrush(fillColor);
        painter.setPen(Qt::NoPen);
        painter.drawEllipse(rect);
    }
    
    if (borderWidth > 0 && borderColor.alpha() > 0) {
        QPen pen(borderColor);
        pen.setWidthF(borderWidth);
        painter.setPen(pen);
        painter.setBrush(Qt::NoBrush);
        painter.drawEllipse(rect);
    }
}

void Renderer::drawPolyline(const std::vector<QPointF>& points, const QColor& color, float width) {
    if (points.size() < 2) return;
    
    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing);
    QPen pen(color);
    pen.setWidthF(width);
    painter.setPen(pen);
    
    QPolygonF polygon;
    for (const auto& point : points) {
        polygon << point;
    }
    painter.drawPolyline(polygon);
}

void Renderer::drawPoints(const std::vector<QPointF>& points, const QColor& color, float size) {
    // Validate size
    if (!std::isfinite(size) || size <= 0.0f || size > 1000.0f) {
        return;
    }
    
    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing);
    painter.setPen(Qt::NoPen);
    painter.setBrush(color);
    
    float halfSize = size / 2.0f;
    
    for (const auto& point : points) {
        // Validate point coordinates
        if (!std::isfinite(point.x()) || !std::isfinite(point.y())) {
            continue; // Skip invalid points
        }
        
        // Validate size
        if (!std::isfinite(halfSize) || halfSize <= 0.0f) {
            continue;
        }
        
        painter.drawEllipse(point, halfSize, halfSize);
    }
}

void Renderer::drawText(const QPointF& position, const std::string& text, const QColor& color, int fontSize) {
    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing);
    painter.setRenderHint(QPainter::TextAntialiasing);
    
    QFont font;
    font.setPointSize(fontSize);
    painter.setFont(font);
    painter.setPen(color);
    
    painter.drawText(position, QString::fromStdString(text));
}

void Renderer::setMSAAEnabled(bool enabled) {
    if (m_msaaEnabled != enabled) {
        m_msaaEnabled = enabled;
        if (isValid()) {
            makeCurrent();
            if (m_msaaEnabled) {
                QOpenGLFramebufferObjectFormat format;
                format.setSamples(4);
                format.setInternalTextureFormat(GL_RGBA8);
                if (m_msaaFramebuffer) {
                    delete m_msaaFramebuffer;
                }
                m_msaaFramebuffer = new QOpenGLFramebufferObject(width(), height(), format);
            } else {
                if (m_msaaFramebuffer) {
                    delete m_msaaFramebuffer;
                    m_msaaFramebuffer = nullptr;
                }
            }
            doneCurrent();
        }
    }
}

float Renderer::getAverageFPS() const {
    if (m_frameTimes.empty()) return 0.0f;
    
    float sum = 0.0f;
    for (float fps : m_frameTimes) {
        sum += fps;
    }
    return sum / m_frameTimes.size();
}

void Renderer::resetStats() {
    m_frameCount = 0;
    m_frameTimes.clear();
}

void Renderer::setupGLState() {
    if (m_depthTestEnabled) {
        glEnable(GL_DEPTH_TEST);
    } else {
        glDisable(GL_DEPTH_TEST);
    }
    
    if (m_blendingEnabled) {
        glEnable(GL_BLEND);
        glBlendFunc(m_blendSrcFactor, m_blendDstFactor);
    } else {
        glDisable(GL_BLEND);
    }
    
    glEnable(GL_MULTISAMPLE); // Enable MSAA if available
}

void Renderer::restoreGLState() {
    // Restore default state if needed
}

void Renderer::createDefaultShaders() {
    loadShader("default", DEFAULT_VERTEX_SHADER, DEFAULT_FRAGMENT_SHADER);
    useShader("default");
}

QOpenGLShaderProgram* Renderer::getDefaultShader() {
    auto it = m_shaders.find("default");
    if (it != m_shaders.end()) {
        return it->second.get();
    }
    return nullptr;
}

