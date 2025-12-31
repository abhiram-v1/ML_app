#include "modern_chart_node.h"
#include <algorithm>
#include <cmath>
#include <limits>

ModernChartNode::ModernChartNode(const std::string& name)
    : SceneNode(name)
    , m_backgroundColor(QColor(30, 30, 30))
    , m_plotAreaColor(QColor(40, 40, 40))
    , m_marginLeft(60)
    , m_marginTop(40)
    , m_marginRight(20)
    , m_marginBottom(60)
{
}

ModernChartNode::~ModernChartNode() {
}

void ModernChartNode::setTitle(const std::string& title) {
    m_title = title;
    markDirty();
}

void ModernChartNode::setBackgroundColor(const QColor& color) {
    m_backgroundColor = color;
    markDirty();
}

void ModernChartNode::setPlotAreaColor(const QColor& color) {
    m_plotAreaColor = color;
    markDirty();
}

void ModernChartNode::setMargins(float left, float top, float right, float bottom) {
    m_marginLeft = left;
    m_marginTop = top;
    m_marginRight = right;
    m_marginBottom = bottom;
    markDirty();
}

QRectF ModernChartNode::getLocalBounds() const {
    // Default bounds - should be overridden by derived classes
    return QRectF(0, 0, 800, 600);
}

QRectF ModernChartNode::getPlotArea() const {
    QRectF bounds = getLocalBounds();
    return calculatePlotArea(bounds);
}

QRectF ModernChartNode::calculatePlotArea(const QRectF& chartBounds) const {
    return QRectF(
        chartBounds.left() + m_marginLeft,
        chartBounds.top() + m_marginTop,
        chartBounds.width() - m_marginLeft - m_marginRight,
        chartBounds.height() - m_marginTop - m_marginBottom
    );
}

void ModernChartNode::renderImpl(Renderer* renderer, const QMatrix4x4& worldTransform) {
    if (!renderer) return;
    
    QRectF bounds = getLocalBounds();
    
    // Transform bounds to world space
    QPointF corners[4] = {
        QPointF(bounds.left(), bounds.top()),
        QPointF(bounds.right(), bounds.top()),
        QPointF(bounds.right(), bounds.bottom()),
        QPointF(bounds.left(), bounds.bottom())
    };
    
    QRectF worldBounds;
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
    
    worldBounds = QRectF(minX, minY, maxX - minX, maxY - minY);
    
    // Render background
    renderBackground(renderer, worldBounds);
    
    // Render title
    if (!m_title.empty()) {
        renderTitle(renderer, worldBounds);
    }
}

void ModernChartNode::renderBackground(Renderer* renderer, const QRectF& bounds) {
    renderer->drawRect(bounds, m_backgroundColor);
}

void ModernChartNode::renderTitle(Renderer* renderer, const QRectF& bounds) {
    QPointF titlePos(bounds.center().x(), bounds.top() + 20);
    renderer->drawText(titlePos, m_title, QColor(255, 255, 255), 16);
}

// AxisNode implementation
AxisNode::AxisNode(Orientation orientation, const std::string& label)
    : SceneNode("Axis")
    , m_orientation(orientation)
    , m_label(label)
    , m_min(0.0)
    , m_max(100.0)
    , m_tickCount(10)
    , m_gridVisible(true)
    , m_gridColor(QColor(100, 100, 100))
{
}

void AxisNode::setRange(double min, double max) {
    m_min = min;
    m_max = max;
    markDirty();
}

void AxisNode::setLabel(const std::string& label) {
    m_label = label;
    markDirty();
}

void AxisNode::setTickCount(int count) {
    m_tickCount = std::max(2, count);
    markDirty();
}

void AxisNode::setGridVisible(bool visible) {
    m_gridVisible = visible;
    markDirty();
}

void AxisNode::setGridColor(const QColor& color) {
    m_gridColor = color;
    markDirty();
}

QRectF AxisNode::getLocalBounds() const {
    if (m_orientation == Orientation::Horizontal) {
        return QRectF(0, 0, 800, 40);
    } else {
        return QRectF(0, 0, 40, 600);
    }
}

void AxisNode::renderImpl(Renderer* renderer, const QMatrix4x4& worldTransform) {
    if (!renderer) return;
    
    QRectF bounds = getLocalBounds();
    
    // Render axis line
    renderAxisLine(renderer, bounds);
    
    // Render ticks
    renderTicks(renderer, bounds);
    
    // Render grid if enabled
    if (m_gridVisible) {
        renderGrid(renderer, bounds);
    }
    
    // Render label
    if (!m_label.empty()) {
        renderLabel(renderer, bounds);
    }
}

void AxisNode::renderAxisLine(Renderer* renderer, const QRectF& bounds) {
    QPointF start, end;
    if (m_orientation == Orientation::Horizontal) {
        start = QPointF(bounds.left(), bounds.bottom());
        end = QPointF(bounds.right(), bounds.bottom());
    } else {
        start = QPointF(bounds.right(), bounds.top());
        end = QPointF(bounds.right(), bounds.bottom());
    }
    renderer->drawLine(start, end, QColor(200, 200, 200), 2.0f);
}

void AxisNode::renderTicks(Renderer* renderer, const QRectF& bounds) {
    double range = m_max - m_min;
    if (range <= 0) return;
    
    for (int i = 0; i <= m_tickCount; ++i) {
        double value = m_min + (range * i / m_tickCount);
        float position;
        
        if (m_orientation == Orientation::Horizontal) {
            position = bounds.left() + (bounds.width() * i / m_tickCount);
            QPointF tickStart(position, bounds.bottom());
            QPointF tickEnd(position, bounds.bottom() - 10);
            renderer->drawLine(tickStart, tickEnd, QColor(200, 200, 200), 1.0f);
        } else {
            position = bounds.bottom() - (bounds.height() * i / m_tickCount);
            QPointF tickStart(bounds.right(), position);
            QPointF tickEnd(bounds.right() - 10, position);
            renderer->drawLine(tickStart, tickEnd, QColor(200, 200, 200), 1.0f);
        }
    }
}

void AxisNode::renderGrid(Renderer* renderer, const QRectF& bounds) {
    double range = m_max - m_min;
    if (range <= 0) return;
    
    for (int i = 0; i <= m_tickCount; ++i) {
        float position;
        QPointF start, end;
        
        if (m_orientation == Orientation::Horizontal) {
            position = bounds.left() + (bounds.width() * i / m_tickCount);
            start = QPointF(position, bounds.top());
            end = QPointF(position, bounds.bottom());
        } else {
            position = bounds.bottom() - (bounds.height() * i / m_tickCount);
            start = QPointF(bounds.left(), position);
            end = QPointF(bounds.right(), position);
        }
        renderer->drawLine(start, end, m_gridColor, 1.0f);
    }
}

void AxisNode::renderLabel(Renderer* renderer, const QRectF& bounds) {
    QPointF labelPos;
    if (m_orientation == Orientation::Horizontal) {
        labelPos = QPointF(bounds.center().x(), bounds.bottom() + 20);
    } else {
        labelPos = QPointF(bounds.left() - 30, bounds.center().y());
    }
    renderer->drawText(labelPos, m_label, QColor(200, 200, 200), 12);
}

// ModernScatterChartNode implementation
ModernScatterChartNode::ModernScatterChartNode()
    : ModernChartNode("ScatterChart")
    , m_pointSize(8.0f)
    , m_defaultPointColor(QColor(78, 201, 176))
{
    m_dataBounds = QRectF();
}

void ModernScatterChartNode::setData(const std::vector<double>& x, const std::vector<double>& y) {
    m_xData = x;
    m_yData = y;
    calculateBounds();
    markDirty();
}

void ModernScatterChartNode::setColors(const std::vector<QColor>& colors) {
    m_pointColors = colors;
    markDirty();
}

void ModernScatterChartNode::setPointSize(float size) {
    m_pointSize = size;
    markDirty();
}

void ModernScatterChartNode::setPointColor(const QColor& color) {
    m_defaultPointColor = color;
    markDirty();
}

QRectF ModernScatterChartNode::getLocalBounds() const {
    return QRectF(0, 0, 800, 600);
}

void ModernScatterChartNode::calculateBounds() {
    if (m_xData.empty() || m_yData.empty()) {
        m_dataBounds = QRectF();
        return;
    }
    
    // Filter out NaN and Inf values
    std::vector<double> validX, validY;
    for (size_t i = 0; i < m_xData.size() && i < m_yData.size(); ++i) {
        if (std::isfinite(m_xData[i]) && std::isfinite(m_yData[i])) {
            validX.push_back(m_xData[i]);
            validY.push_back(m_yData[i]);
        }
    }
    
    if (validX.empty() || validY.empty()) {
        m_dataBounds = QRectF();
        return;
    }
    
    double minX = *std::min_element(validX.begin(), validX.end());
    double maxX = *std::max_element(validX.begin(), validX.end());
    double minY = *std::min_element(validY.begin(), validY.end());
    double maxY = *std::max_element(validY.begin(), validY.end());
    
    // Check for valid ranges
    if (!std::isfinite(minX) || !std::isfinite(maxX) || !std::isfinite(minY) || !std::isfinite(maxY)) {
        m_dataBounds = QRectF();
        return;
    }
    
    // Add padding
    double xRange = maxX - minX;
    double yRange = maxY - minY;
    
    // Handle zero or very small ranges
    if (xRange <= 0) {
        xRange = 1.0;
        minX = maxX - 0.5;
        maxX = maxX + 0.5;
    }
    if (yRange <= 0) {
        yRange = 1.0;
        minY = maxY - 0.5;
        maxY = maxY + 0.5;
    }
    
    double xPadding = xRange * 0.1;
    double yPadding = yRange * 0.1;
    
    m_dataBounds = QRectF(
        minX - xPadding,
        minY - yPadding,
        (maxX - minX) + 2 * xPadding,
        (maxY - minY) + 2 * yPadding
    );
}

void ModernScatterChartNode::renderImpl(Renderer* renderer, const QMatrix4x4& worldTransform) {
    if (!renderer) return;
    
    // Render base chart (background, title)
    ModernChartNode::renderImpl(renderer, worldTransform);
    
    if (m_xData.empty() || m_yData.empty()) return;
    
    QRectF plotArea = getPlotArea();
    QRectF dataBounds = m_dataBounds;
    
    if (dataBounds.isEmpty()) return;
    
    // Transform data points to screen coordinates
    std::vector<QPointF> screenPoints;
    screenPoints.reserve(m_xData.size());
    
    for (size_t i = 0; i < m_xData.size() && i < m_yData.size(); ++i) {
        // Skip NaN and Inf values
        if (!std::isfinite(m_xData[i]) || !std::isfinite(m_yData[i])) {
            continue;
        }
        
        // Map from data space to plot area
        double xRatio = (m_xData[i] - dataBounds.left()) / dataBounds.width();
        double yRatio = 1.0 - (m_yData[i] - dataBounds.top()) / dataBounds.height(); // Flip Y
        
        // Validate ratios
        if (!std::isfinite(xRatio) || !std::isfinite(yRatio)) {
            continue;
        }
        
        float screenX = plotArea.left() + xRatio * plotArea.width();
        float screenY = plotArea.top() + yRatio * plotArea.height();
        
        // Validate screen coordinates
        if (!std::isfinite(screenX) || !std::isfinite(screenY)) {
            continue;
        }
        
        screenPoints.push_back(QPointF(screenX, screenY));
    }
    
    // Render points
    for (size_t i = 0; i < screenPoints.size(); ++i) {
        QColor color = m_defaultPointColor;
        if (i < m_pointColors.size()) {
            color = m_pointColors[i];
        }
        
        // Transform to world space
        QVector4D screenVec(screenPoints[i].x(), screenPoints[i].y(), 0.0f, 1.0f);
        QVector4D worldVec = worldTransform * screenVec;
        QPointF worldPoint(worldVec.x(), worldVec.y());
        
        renderer->drawCircle(worldPoint, m_pointSize / 2.0f, color);
    }
}

