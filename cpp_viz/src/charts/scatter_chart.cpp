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
    
    // Debug: Print received properties
    #ifdef _DEBUG
    qDebug() << "[ScatterChart] Received" << properties.size() << "properties";
    for (const auto& pair : properties) {
        qDebug() << "  " << QString::fromStdString(pair.first) << "=" << QString::fromStdString(pair.second);
    }
    #endif
    
    // Parse properties - support both Python property names and legacy names
    std::string chartTitle = getProperty(properties, "title", title);
    
    // Axis titles - support both x_axis_title (Python) and x_label (legacy)
    std::string xLabel = getProperty(properties, "x_axis_title", "");
    if (xLabel.empty()) xLabel = getProperty(properties, "x_label", "");
    if (xLabel.empty()) xLabel = "X";
    
    std::string yLabel = getProperty(properties, "y_axis_title", "");
    if (yLabel.empty()) yLabel = getProperty(properties, "y_label", "");
    if (yLabel.empty()) yLabel = "Y";
    
    // Title font size
    int titleFontSize = parseInt(getProperty(properties, "title_font_size", "16"));
    
    // Grid properties - support both show_grid (Python) and grid_visible (legacy)
    std::string showGridStr = getProperty(properties, "show_grid", "");
    bool showGrid;
    if (!showGridStr.empty()) {
        showGrid = parseBool(showGridStr, true);
    } else {
        showGrid = parseBool(getProperty(properties, "grid_visible", "true"), true);
    }
    
    std::string gridStyle = getProperty(properties, "grid_style", "Solid");
    std::string showMajorGridStr = getProperty(properties, "show_major_grid", "");
    bool showMajorGrid;
    if (!showMajorGridStr.empty()) {
        showMajorGrid = parseBool(showMajorGridStr, true);
    } else {
        showMajorGrid = true; // Default to true
    }
    
    std::string showMinorGridStr = getProperty(properties, "show_minor_grid", "");
    bool showMinorGrid;
    if (!showMinorGridStr.empty()) {
        showMinorGrid = parseBool(showMinorGridStr, false);
    } else {
        showMinorGrid = false; // Default to false
    }
    
    QColor gridColor = parseColor(getProperty(properties, "grid_color", "#3e3e42"));
    
    // Reference line
    bool showReferenceLine = parseBool(getProperty(properties, "show_reference_line", "false"));
    double referenceValue = parseDouble(getProperty(properties, "reference_value", "0.0"));
    
    // Colors
    QColor bgColor = parseColor(getProperty(properties, "background_color", "#1e1e1e"));
    QColor plotColor = parseColor(getProperty(properties, "plot_color", "#4ec9b0"));
    std::string colorScheme = getProperty(properties, "color_scheme", "Default");
    
    // Legend - support both show_legend (Python) and legend_visible (legacy)
    std::string showLegendStr = getProperty(properties, "show_legend", "");
    bool showLegend;
    if (!showLegendStr.empty()) {
        showLegend = parseBool(showLegendStr, true);
    } else {
        showLegend = parseBool(getProperty(properties, "legend_visible", "true"), true);
    }
    
    std::string legendPosition = getProperty(properties, "legend_position", "Right");
    int legendFontSize = parseInt(getProperty(properties, "legend_font_size", "12"));
    
    // Debug: Print parsed values (always print for debugging)
    std::cout << "[ScatterChart] Parsed properties:" << std::endl;
    std::cout << "  showGrid=" << (showGrid ? "true" : "false") << std::endl;
    std::cout << "  showMajorGrid=" << (showMajorGrid ? "true" : "false") << std::endl;
    std::cout << "  showMinorGrid=" << (showMinorGrid ? "true" : "false") << std::endl;
    std::cout << "  gridColor=" << gridColor.name().toStdString() << std::endl;
    std::cout << "  gridStyle=" << gridStyle << std::endl;
    std::cout << "  showLegend=" << (showLegend ? "true" : "false") << std::endl;
    std::cout << "  legendPosition=" << legendPosition << std::endl;
    std::cout << "  legendFontSize=" << legendFontSize << std::endl;
    std::cout << "  titleFontSize=" << titleFontSize << std::endl;
    std::cout << "  xLabel=" << xLabel << std::endl;
    std::cout << "  yLabel=" << yLabel << std::endl;
    
    // Annotations
    bool showAnnotations = parseBool(getProperty(properties, "show_annotations", "false"));
    
    // Legacy properties (for backward compatibility)
    bool invertX = parseBool(getProperty(properties, "invert_x", "false"));
    bool invertY = parseBool(getProperty(properties, "invert_y", "false"));
    bool swapAxes = parseBool(getProperty(properties, "swap_axes", "false"));
    QColor pointColor = parseColor(getProperty(properties, "point_color", plotColor.name().toStdString()));
    int pointSize = parseInt(getProperty(properties, "point_size", "8"));
    double pointAlpha = parseDouble(getProperty(properties, "point_alpha", "1.0"));
    QColor lineColor = parseColor(getProperty(properties, "line_color", plotColor.name().toStdString()));
    int lineWidth = parseInt(getProperty(properties, "line_width", "1"));
    std::string xScale = getProperty(properties, "x_scale", "linear");
    std::string yScale = getProperty(properties, "y_scale", "linear");
    
    // Use plot_color if point_color/line_color not specified
    if (getProperty(properties, "point_color", "") == "" && getProperty(properties, "plot_color", "") != "") {
        pointColor = plotColor;
    }
    if (getProperty(properties, "line_color", "") == "" && getProperty(properties, "plot_color", "") != "") {
        lineColor = plotColor;
    }
    
    // Prepare data (handle axis swapping and inversion)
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
    
    // For now, implement 2D scatter plot (3D requires QtDataVisualization module)
    auto* widget = new QWidget();
    auto* layout = new QVBoxLayout(widget);
    layout->setContentsMargins(0, 0, 0, 0);
    
    // Title with custom font size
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
        
        // Set legend position
        if (legendPosition == "Top") {
            chart->legend()->setAlignment(Qt::AlignTop);
        } else if (legendPosition == "Bottom") {
            chart->legend()->setAlignment(Qt::AlignBottom);
        } else if (legendPosition == "Left") {
            chart->legend()->setAlignment(Qt::AlignLeft);
        } else if (legendPosition == "Right") {
            chart->legend()->setAlignment(Qt::AlignRight);
        } else if (legendPosition == "Top Left") {
            chart->legend()->setAlignment(Qt::AlignTop | Qt::AlignLeft);
        } else if (legendPosition == "Top Right") {
            chart->legend()->setAlignment(Qt::AlignTop | Qt::AlignRight);
        } else if (legendPosition == "Bottom Left") {
            chart->legend()->setAlignment(Qt::AlignBottom | Qt::AlignLeft);
        } else if (legendPosition == "Bottom Right") {
            chart->legend()->setAlignment(Qt::AlignBottom | Qt::AlignRight);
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
    
    // Add points
    bool useColors = !colors.empty() && colors.size() == x.size();
    double minColor = useColors ? *std::min_element(colors.begin(), colors.end()) : 0.0;
    double maxColor = useColors ? *std::max_element(colors.begin(), colors.end()) : 1.0;
    double colorRange = maxColor - minColor;
    
    for (size_t i = 0; i < xData.size(); ++i) {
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
    
    chart->addSeries(series);
    
    // Create axes
    QAbstractAxis* axisX = nullptr;
    QAbstractAxis* axisY = nullptr;
    
    if (xScale == "log") {
        axisX = new QLogValueAxis();
    } else {
        axisX = new QValueAxis();
    }
    
    if (yScale == "log") {
        axisY = new QLogValueAxis();
    } else {
        axisY = new QValueAxis();
    }
    
    // Configure X axis
    axisX->setTitleText(QString::fromStdString(xLabel));
    axisX->setTitleBrush(QBrush(QColor(200, 200, 200)));
    axisX->setLabelsBrush(QBrush(QColor(200, 200, 200)));
    axisX->setGridLineColor(gridColor);
    
    // Grid visibility - if showGrid is true, show grid based on major/minor settings
    if (showGrid) {
        // Show major grid if showMajorGrid is true
        axisX->setGridLineVisible(showMajorGrid);
        if (showMajorGrid) {
            // Set grid line style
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
        }
        
        // Minor grid
        if (showMinorGrid) {
            // Enable minor ticks and minor grid lines
            if (QValueAxis* valueAxis = qobject_cast<QValueAxis*>(axisX)) {
                valueAxis->setMinorTickCount(4);
                valueAxis->setMinorGridLineVisible(true);
                
                // Set minor grid style (lighter/thinner than major)
                QPen minorPen = valueAxis->minorGridLinePen();
                minorPen.setStyle(Qt::DotLine);
                minorPen.setColor(gridColor);
                // Make it slightly transparent or lighter if possible, but for now just use gridColor
                valueAxis->setMinorGridLinePen(minorPen);
            }
        } else {
            if (QValueAxis* valueAxis = qobject_cast<QValueAxis*>(axisX)) {
                valueAxis->setMinorGridLineVisible(false);
            }
        }
    } else {
        // showGrid is false - hide grid completely
        axisX->setGridLineVisible(false);
        if (QValueAxis* valueAxis = qobject_cast<QValueAxis*>(axisX)) {
            valueAxis->setMinorGridLineVisible(false);
        }
    }
    
    // Ensure title is visible
    axisX->setTitleVisible(!xLabel.empty());
    
    chart->addAxis(axisX, Qt::AlignBottom);
    series->attachAxis(axisX);
    
    // Configure Y axis
    axisY->setTitleText(QString::fromStdString(yLabel));
    axisY->setTitleBrush(QBrush(QColor(200, 200, 200)));
    axisY->setLabelsBrush(QBrush(QColor(200, 200, 200)));
    axisY->setGridLineColor(gridColor);
    
    // Grid visibility for Y axis - if showGrid is true, show grid based on major/minor settings
    if (showGrid) {
        // Show major grid if showMajorGrid is true
        axisY->setGridLineVisible(showMajorGrid);
        if (showMajorGrid) {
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
        }
        
        // Minor grid
        if (showMinorGrid) {
            if (QValueAxis* valueAxis = qobject_cast<QValueAxis*>(axisY)) {
                valueAxis->setMinorTickCount(4);
                valueAxis->setMinorGridLineVisible(true);
                
                // Set minor grid style
                QPen minorPen = valueAxis->minorGridLinePen();
                minorPen.setStyle(Qt::DotLine);
                minorPen.setColor(gridColor);
                valueAxis->setMinorGridLinePen(minorPen);
            }
        } else {
            if (QValueAxis* valueAxis = qobject_cast<QValueAxis*>(axisY)) {
                valueAxis->setMinorGridLineVisible(false);
            }
        }
    } else {
        // showGrid is false - hide grid completely
        axisY->setGridLineVisible(false);
        if (QValueAxis* valueAxis = qobject_cast<QValueAxis*>(axisY)) {
            valueAxis->setMinorGridLineVisible(false);
        }
    }
    
    // Ensure title is visible
    axisY->setTitleVisible(!yLabel.empty());
    
    chart->addAxis(axisY, Qt::AlignLeft);
    series->attachAxis(axisY);
    
    // Add reference line if requested
    if (showReferenceLine) {
        auto* refSeries = new QLineSeries();
        refSeries->setName("Reference Line");
        refSeries->setPen(QPen(QColor(255, 100, 100), 2, Qt::DashLine));
        
        // Determine axis range to draw reference line
        double minX = *std::min_element(xData.begin(), xData.end());
        double maxX = *std::max_element(xData.begin(), xData.end());
        double minY = *std::min_element(yData.begin(), yData.end());
        double maxY = *std::max_element(yData.begin(), yData.end());
        
        // Draw horizontal reference line
        refSeries->append(minX, referenceValue);
        refSeries->append(maxX, referenceValue);
        
        chart->addSeries(refSeries);
        refSeries->attachAxis(axisX);
        refSeries->attachAxis(axisY);
    }
    
    // Set chart background
    chart->setBackgroundBrush(QBrush(bgColor));
    QColor plotBg = bgColor;
    plotBg = plotBg.lighter(120);
    chart->setPlotAreaBackgroundBrush(QBrush(plotBg));
    chart->setPlotAreaBackgroundVisible(true);
    
    // Create chart view
    auto* chartView = new InteractiveChartView(chart);
    chartView->setRenderHint(QPainter::Antialiasing);
    chartView->setBackgroundBrush(QBrush(bgColor));
    
    layout->addWidget(chartView);
    
    widget->setMinimumSize(600, 400);
    
    return widget;
}
