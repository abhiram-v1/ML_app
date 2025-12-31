#include "scatter_chart.h"
#include "chart_properties.h"
#include "interactive_chart_view.h"
#include <QWidget>
#include <QVBoxLayout>
#include <QLabel>
#include <QBrush>
#include <QColor>
#include <QPainter>
#include <QString>
#include <QPen>
#include <QFont>
#include <Qt>
#include <QtCharts>
#include <algorithm>
#include <cmath>
#include <limits>
#include <iostream>

QWidget* createScatterChart(
    const std::vector<double>& x,
    const std::vector<double>& y,
    const std::vector<double>& z,
    const std::vector<double>& colors,
    bool is3D,
    const std::string& title,
    const std::map<std::string, std::string>& properties) {
    
    if (x.size() != y.size() || x.empty()) {
        return nullptr;
    }
    
    using namespace ChartProperties;
    
    // Parse properties
    std::string chartTitle = getProperty(properties, "title", title);
    int titleFontSize = parseInt(getProperty(properties, "title_font_size", "16"));
    
    // Axis titles
    std::string xLabel = getProperty(properties, "x_axis_title", "");
    if (xLabel.empty()) xLabel = getProperty(properties, "x_label", "");
    if (xLabel.empty()) xLabel = "X";
    
    std::string yLabel = getProperty(properties, "y_axis_title", "");
    if (yLabel.empty()) yLabel = getProperty(properties, "y_label", "");
    if (yLabel.empty()) yLabel = "Y";
    
    // Grid properties
    std::string showGridStr = getProperty(properties, "show_grid", "");
    bool showGrid;
    if (!showGridStr.empty()) {
        showGrid = parseBool(showGridStr, true);
    } else {
        showGrid = parseBool(getProperty(properties, "grid_visible", "true"), true);
    }
    
    std::string gridStyle = getProperty(properties, "grid_style", "Solid");
    bool showMajorGrid = parseBool(getProperty(properties, "show_major_grid", "true"));
    bool showMinorGrid = parseBool(getProperty(properties, "show_minor_grid", "false"));
    QColor gridColor = parseColor(getProperty(properties, "grid_color", "#3e3e42"));
    
    // Colors
    QColor bgColor = parseColor(getProperty(properties, "background_color", "#1e1e1e"));
    QColor plotColor = parseColor(getProperty(properties, "plot_color", "#4ec9b0"));
    QColor pointColor = parseColor(getProperty(properties, "point_color", plotColor.name().toStdString()));
    if (getProperty(properties, "point_color", "") == "" && getProperty(properties, "plot_color", "") != "") {
        pointColor = plotColor;
    }
    
    int pointSize = parseInt(getProperty(properties, "point_size", "8"));
    double pointAlpha = parseDouble(getProperty(properties, "point_alpha", "1.0"));
    std::string xScale = getProperty(properties, "x_scale", "linear");
    std::string yScale = getProperty(properties, "y_scale", "linear");
    
    // Legacy properties
    bool invertX = parseBool(getProperty(properties, "invert_x", "false"));
    bool invertY = parseBool(getProperty(properties, "invert_y", "false"));
    bool swapAxes = parseBool(getProperty(properties, "swap_axes", "false"));
    
    // Legend
    std::string showLegendStr = getProperty(properties, "show_legend", "");
    bool showLegend;
    if (!showLegendStr.empty()) {
        showLegend = parseBool(showLegendStr, true);
    } else {
        showLegend = parseBool(getProperty(properties, "legend_visible", "true"), true);
    }
    
    std::string legendPosition = getProperty(properties, "legend_position", "Right");
    int legendFontSize = parseInt(getProperty(properties, "legend_font_size", "12"));
    
    // Prepare data
    std::vector<double> xData = x;
    std::vector<double> yData = y;
    
    if (swapAxes) {
        std::swap(xData, yData);
        std::swap(xLabel, yLabel);
    }
    
    if (invertX) {
        if (!xData.empty()) {
            double minX = *std::min_element(xData.begin(), xData.end());
            double maxX = *std::max_element(xData.begin(), xData.end());
            for (auto& val : xData) {
                val = maxX + minX - val;
            }
        }
    }
    
    if (invertY) {
        if (!yData.empty()) {
            double minY = *std::min_element(yData.begin(), yData.end());
            double maxY = *std::max_element(yData.begin(), yData.end());
            for (auto& val : yData) {
                val = maxY + minY - val;
            }
        }
    }
    
    // Create widget and layout
    auto* widget = new QWidget();
    auto* layout = new QVBoxLayout(widget);
    layout->setContentsMargins(0, 0, 0, 0);
    
    // Title
    if (!chartTitle.empty()) {
        auto* titleLabel = new QLabel(QString::fromStdString(chartTitle));
        QString titleStyle = QString("font-size: %1px; font-weight: bold; padding: 5px; color: white;").arg(titleFontSize);
        titleLabel->setStyleSheet(titleStyle);
        layout->addWidget(titleLabel);
    }
    
    // Create chart
    auto* chart = new QChart();
    chart->setTitle(QString::fromStdString(chartTitle));
    chart->setBackgroundBrush(QBrush(bgColor));
    chart->setTitleBrush(QBrush(QColor(255, 255, 255)));
    
    // Legend configuration
    chart->legend()->setVisible(showLegend);
    if (showLegend) {
        QFont legendFont = chart->legend()->font();
        legendFont.setPointSize(legendFontSize);
        chart->legend()->setFont(legendFont);
        
        if (legendPosition == "Top") {
            chart->legend()->setAlignment(Qt::AlignTop);
        } else if (legendPosition == "Bottom") {
            chart->legend()->setAlignment(Qt::AlignBottom);
        } else if (legendPosition == "Left") {
            chart->legend()->setAlignment(Qt::AlignLeft);
        } else if (legendPosition == "Right") {
            chart->legend()->setAlignment(Qt::AlignRight);
        }
    }
    
    // Create scatter series
    auto* series = new QScatterSeries();
    series->setName("Data Points");
    series->setMarkerSize(static_cast<qreal>(pointSize));
    
    // Apply point color with alpha
    QColor finalPointColor = pointColor;
    finalPointColor.setAlphaF(pointAlpha);
    series->setColor(finalPointColor);
    series->setBorderColor(finalPointColor);
    
    // Add points to series
    bool useColors = !colors.empty() && colors.size() == x.size();
    double minColor = useColors ? *std::min_element(colors.begin(), colors.end()) : 0.0;
    double maxColor = useColors ? *std::max_element(colors.begin(), colors.end()) : 1.0;
    double colorRange = maxColor - minColor;
    
    for (size_t i = 0; i < xData.size(); ++i) {
        // Skip NaN and Inf values
        if (!std::isfinite(xData[i]) || !std::isfinite(yData[i])) {
            continue;
        }
        
        if (useColors && colorRange > 0) {
            // Map color value to hue (0-360)
            double normalized = (colors[i] - minColor) / colorRange;
            int hue = static_cast<int>(normalized * 270); // 0 (blue) to 270 (red)
            QColor pointColor = QColor::fromHsv(hue, 255, 255);
            pointColor.setAlphaF(pointAlpha);
            series->setColor(pointColor);
        }
        series->append(xData[i], yData[i]);
    }
    
    // Add series to chart FIRST (allows Qt to auto-calculate ranges)
    chart->addSeries(series);
    
    // Create axes AFTER series is added (Qt will auto-calculate ranges)
    QAbstractAxis* axisX = nullptr;
    QAbstractAxis* axisY = nullptr;
    
    if (xScale == "log") {
        auto* logAxisX = new QLogValueAxis();
        logAxisX->setBase(10.0);
        axisX = logAxisX;
    } else {
        axisX = new QValueAxis();
    }
    
    if (yScale == "log") {
        auto* logAxisY = new QLogValueAxis();
        logAxisY->setBase(10.0);
        axisY = logAxisY;
    } else {
        axisY = new QValueAxis();
    }
    
    // Configure X axis
    axisX->setTitleText(QString::fromStdString(xLabel));
    axisX->setTitleBrush(QBrush(QColor(200, 200, 200)));
    axisX->setLabelsBrush(QBrush(QColor(200, 200, 200)));
    axisX->setGridLineColor(gridColor);
    axisX->setTitleVisible(!xLabel.empty());
    axisX->setLabelsVisible(true);
    
    // Grid visibility for X axis
    if (showGrid && showMajorGrid) {
        axisX->setGridLineVisible(true);
        QPen gridPen = axisX->gridLinePen();
        if (gridStyle == "Dashed") {
            gridPen.setStyle(Qt::DashLine);
        } else if (gridStyle == "Dotted") {
            gridPen.setStyle(Qt::DotLine);
        } else {
            gridPen.setStyle(Qt::SolidLine);
        }
        gridPen.setColor(gridColor);
        axisX->setGridLinePen(gridPen);
    } else {
        axisX->setGridLineVisible(false);
    }
    
    if (showMinorGrid && showGrid) {
        if (QValueAxis* valueAxis = qobject_cast<QValueAxis*>(axisX)) {
            valueAxis->setMinorTickCount(4);
            valueAxis->setMinorGridLineVisible(true);
            QPen minorPen = valueAxis->minorGridLinePen();
            minorPen.setStyle(Qt::DotLine);
            minorPen.setColor(gridColor);
            valueAxis->setMinorGridLinePen(minorPen);
        }
    }
    
    // Configure Y axis
    axisY->setTitleText(QString::fromStdString(yLabel));
    axisY->setTitleBrush(QBrush(QColor(200, 200, 200)));
    axisY->setLabelsBrush(QBrush(QColor(200, 200, 200)));
    axisY->setGridLineColor(gridColor);
    axisY->setTitleVisible(!yLabel.empty());
    axisY->setLabelsVisible(true);
    
    // Grid visibility for Y axis
    if (showGrid && showMajorGrid) {
        axisY->setGridLineVisible(true);
        QPen gridPen = axisY->gridLinePen();
        if (gridStyle == "Dashed") {
            gridPen.setStyle(Qt::DashLine);
        } else if (gridStyle == "Dotted") {
            gridPen.setStyle(Qt::DotLine);
        } else {
            gridPen.setStyle(Qt::SolidLine);
        }
        gridPen.setColor(gridColor);
        axisY->setGridLinePen(gridPen);
    } else {
        axisY->setGridLineVisible(false);
    }
    
    if (showMinorGrid && showGrid) {
        if (QValueAxis* valueAxis = qobject_cast<QValueAxis*>(axisY)) {
            valueAxis->setMinorTickCount(4);
            valueAxis->setMinorGridLineVisible(true);
            QPen minorPen = valueAxis->minorGridLinePen();
            minorPen.setStyle(Qt::DotLine);
            minorPen.setColor(gridColor);
            valueAxis->setMinorGridLinePen(minorPen);
        }
    }
    
    // Add axes to chart
    chart->addAxis(axisX, Qt::AlignBottom);
    chart->addAxis(axisY, Qt::AlignLeft);
    
    // Attach series to axes
    series->attachAxis(axisX);
    series->attachAxis(axisY);
    
    // Set chart background
    chart->setBackgroundBrush(QBrush(bgColor));
    QColor plotBg = bgColor;
    plotBg = plotBg.lighter(120);
    chart->setPlotAreaBackgroundBrush(QBrush(plotBg));
    chart->setPlotAreaBackgroundVisible(true);
    
    // Create chart view (use InteractiveChartView for zoom/pan)
    auto* chartView = new InteractiveChartView(chart);
    chartView->setRenderHint(QPainter::Antialiasing);
    chartView->setBackgroundBrush(QBrush(bgColor));
    
    layout->addWidget(chartView);
    widget->setMinimumSize(600, 400);
    
    return widget;
}
