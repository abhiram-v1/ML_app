#ifndef MODERN_CHART_NODE_H
#define MODERN_CHART_NODE_H

#include "../core/scene_node.h"
#include "../core/renderer.h"
#include <QColor>
#include <QFont>
#include <vector>
#include <string>
#include <map>

/**
 * Base class for all modern chart nodes using the new GPU renderer.
 */
class ModernChartNode : public SceneNode {
public:
    ModernChartNode(const std::string& name = "Chart");
    virtual ~ModernChartNode();

    // Chart properties
    void setTitle(const std::string& title);
    std::string getTitle() const { return m_title; }
    
    void setBackgroundColor(const QColor& color);
    QColor getBackgroundColor() const { return m_backgroundColor; }
    
    void setPlotAreaColor(const QColor& color);
    QColor getPlotAreaColor() const { return m_plotAreaColor; }

    // Layout
    void setMargins(float left, float top, float right, float bottom);
    QRectF getPlotArea() const;

    // Bounding box
    QRectF getLocalBounds() const override;

protected:
    void renderImpl(Renderer* renderer, const QMatrix4x4& worldTransform) override;

    // Helper methods for derived classes
    QRectF calculatePlotArea(const QRectF& chartBounds) const;
    void renderBackground(Renderer* renderer, const QRectF& bounds);
    void renderTitle(Renderer* renderer, const QRectF& bounds);

private:
    std::string m_title;
    QColor m_backgroundColor;
    QColor m_plotAreaColor;
    float m_marginLeft;
    float m_marginTop;
    float m_marginRight;
    float m_marginBottom;
};

/**
 * Axis node for chart axes.
 */
class AxisNode : public SceneNode {
public:
    enum class Orientation {
        Horizontal,
        Vertical
    };

    AxisNode(Orientation orientation, const std::string& label = "");
    
    void setRange(double min, double max);
    void setLabel(const std::string& label);
    void setTickCount(int count);
    void setGridVisible(bool visible);
    void setGridColor(const QColor& color);
    
    QRectF getLocalBounds() const override;

protected:
    void renderImpl(Renderer* renderer, const QMatrix4x4& worldTransform) override;

private:
    Orientation m_orientation;
    std::string m_label;
    double m_min;
    double m_max;
    int m_tickCount;
    bool m_gridVisible;
    QColor m_gridColor;
    
    void renderAxisLine(Renderer* renderer, const QRectF& bounds);
    void renderTicks(Renderer* renderer, const QRectF& bounds);
    void renderGrid(Renderer* renderer, const QRectF& bounds);
    void renderLabel(Renderer* renderer, const QRectF& bounds);
};

/**
 * Scatter chart node using modern renderer.
 */
class ModernScatterChartNode : public ModernChartNode {
public:
    ModernScatterChartNode();
    
    void setData(const std::vector<double>& x, const std::vector<double>& y);
    void setColors(const std::vector<QColor>& colors);
    void setPointSize(float size);
    void setPointColor(const QColor& color);
    
    QRectF getLocalBounds() const override;

protected:
    void renderImpl(Renderer* renderer, const QMatrix4x4& worldTransform) override;

private:
    std::vector<double> m_xData;
    std::vector<double> m_yData;
    std::vector<QColor> m_pointColors;
    float m_pointSize;
    QColor m_defaultPointColor;
    
    void calculateBounds();
    QRectF m_dataBounds;
};

#endif // MODERN_CHART_NODE_H

