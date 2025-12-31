#include "roc_curve_chart.h"
#include "chart_properties.h"
#include <QWidget>
#include <QVBoxLayout>
#include <QLabel>
#include <QPen>
#include <QBrush>
#include <QColor>
#include <QPainter>
#include <QString>
#include <QFont>
#include <Qt>
#include <QtCharts>
#include <algorithm>
#include <cmath>
#include <limits>
#include <iostream>

QWidget* createROCCurveChart(
    const std::vector<double>& fpr,
    const std::vector<double>& tpr,
    double auc,
    const std::string& title,
    const std::map<std::string, std::string>& properties) {
    
    if (fpr.size() != tpr.size() || fpr.empty()) {
        return nullptr;
    }
    
    using namespace ChartProperties;
    
    // Debug: Verify properties map is not empty
    if (properties.empty()) {
        // Properties map is empty - this is a problem!
        // But we'll continue with defaults
    }
    
    // Parse properties - support both Python property names and legacy names
    std::string chartTitle = getProperty(properties, "title", title);
    int titleFontSize = parseInt(getProperty(properties, "title_font_size", "16"));
    
    // Axis titles
    std::string xLabel = getProperty(properties, "x_axis_title", "");
    if (xLabel.empty()) xLabel = getProperty(properties, "x_label", "False Positive Rate");
    
    std::string yLabel = getProperty(properties, "y_axis_title", "");
    if (yLabel.empty()) yLabel = getProperty(properties, "y_label", "True Positive Rate");
    
    // Grid properties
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
    
    // Colors
    QColor bgColor = parseColor(getProperty(properties, "background_color", "#1e1e1e"));
    QColor plotColor = parseColor(getProperty(properties, "plot_color", "#4ec9b0"));
    QColor lineColor = parseColor(getProperty(properties, "line_color", plotColor.name().toStdString()));
    if (getProperty(properties, "line_color", "") == "" && getProperty(properties, "plot_color", "") != "") {
        lineColor = plotColor;
    }
    int lineWidth = parseInt(getProperty(properties, "line_width", "2"));
    QColor diagonalLineColor = parseColor(getProperty(properties, "diagonal_line_color", "#666666"));
    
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
    
    // Debug: Print parsed values (always print for debugging)
    std::cout << "[ROCCurveChart] Parsed properties:" << std::endl;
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
    std::cout << "  bgColor=" << bgColor.name().toStdString() << std::endl;
    std::cout << "  plotColor=" << plotColor.name().toStdString() << std::endl;
    std::cout << "  lineColor=" << lineColor.name().toStdString() << std::endl;
    std::cout.flush(); // Ensure output is flushed
    
    auto* widget = new QWidget();
    auto* layout = new QVBoxLayout(widget);
    layout->setContentsMargins(0, 0, 0, 0);
    
    // Title with AUC
    QString titleText = QString::fromStdString(chartTitle);
    if (auc >= 0) {
        titleText += QString(" (AUC = %1)").arg(auc, 0, 'f', 3);
    }
    auto* titleLabel = new QLabel(titleText);
    QString titleStyle = QString("font-size: %1px; font-weight: bold; padding: 5px; color: white;").arg(titleFontSize);
    titleLabel->setStyleSheet(titleStyle);
    layout->addWidget(titleLabel);
    
    // Create chart
    auto* chart = new QChart();
    chart->setTitle(titleText);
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
    
    // ROC curve series
    auto* rocSeries = new QLineSeries();
    rocSeries->setName("ROC Curve");
    rocSeries->setPen(QPen(lineColor, lineWidth));
    
    for (size_t i = 0; i < fpr.size(); ++i) {
        // Skip NaN and Inf values to prevent Qt Charts warnings
        if (std::isfinite(fpr[i]) && std::isfinite(tpr[i])) {
            rocSeries->append(fpr[i], tpr[i]);
        }
    }
    
    chart->addSeries(rocSeries);
    
    // Diagonal reference line (random classifier)
    auto* diagonalSeries = new QLineSeries();
    diagonalSeries->setName("Random (AUC = 0.5)");
    diagonalSeries->setPen(QPen(diagonalLineColor, 1, Qt::DashLine));
    diagonalSeries->append(0, 0);
    diagonalSeries->append(1, 1);
    chart->addSeries(diagonalSeries);
    
    // Create axes
    auto* axisX = new QValueAxis();
    axisX->setTitleText(QString::fromStdString(xLabel));
    axisX->setRange(0, 1);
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
            axisX->setMinorTickCount(4);
        }
    } else {
        // showGrid is false - hide grid completely
        axisX->setGridLineVisible(false);
    }
    
    chart->addAxis(axisX, Qt::AlignBottom);
    rocSeries->attachAxis(axisX);
    diagonalSeries->attachAxis(axisX);
    
    auto* axisY = new QValueAxis();
    axisY->setTitleText(QString::fromStdString(yLabel));
    axisY->setRange(0, 1);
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
            axisY->setMinorTickCount(4);
        }
    } else {
        // showGrid is false - hide grid completely
        axisY->setGridLineVisible(false);
    }
    
    chart->addAxis(axisY, Qt::AlignLeft);
    rocSeries->attachAxis(axisY);
    diagonalSeries->attachAxis(axisY);
    
    // Set chart background
    chart->setBackgroundBrush(QBrush(bgColor));
    QColor plotBg = bgColor;
    plotBg = plotBg.lighter(120);
    chart->setPlotAreaBackgroundBrush(QBrush(plotBg));
    chart->setPlotAreaBackgroundVisible(true);
    
    // Create chart view
    auto* chartView = new QChartView(chart);
    chartView->setRenderHint(QPainter::Antialiasing);
    chartView->setBackgroundBrush(QBrush(bgColor));
    
    layout->addWidget(chartView);
    widget->setMinimumSize(600, 400);
    
    return widget;
}
