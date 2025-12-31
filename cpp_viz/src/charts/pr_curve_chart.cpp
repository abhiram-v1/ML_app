#include "pr_curve_chart.h"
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

QWidget* createPRCurveChart(
    const std::vector<double>& precision,
    const std::vector<double>& recall,
    double ap,
    const std::string& title,
    const std::map<std::string, std::string>& properties) {
    
    if (precision.size() != recall.size() || precision.empty()) {
        return nullptr;
    }
    
    using namespace ChartProperties;
    
    // Parse properties - support both Python property names and legacy names
    std::string chartTitle = getProperty(properties, "title", title);
    int titleFontSize = parseInt(getProperty(properties, "title_font_size", "16"));
    
    // Axis titles
    std::string xLabel = getProperty(properties, "x_axis_title", "");
    if (xLabel.empty()) xLabel = getProperty(properties, "x_label", "Recall");
    
    std::string yLabel = getProperty(properties, "y_axis_title", "");
    if (yLabel.empty()) yLabel = getProperty(properties, "y_label", "Precision");
    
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
    QColor lineColor = parseColor(getProperty(properties, "line_color", plotColor.name().toStdString()));
    if (getProperty(properties, "line_color", "") == "" && getProperty(properties, "plot_color", "") != "") {
        lineColor = plotColor;
    }
    int lineWidth = parseInt(getProperty(properties, "line_width", "2"));
    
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
    
    auto* widget = new QWidget();
    auto* layout = new QVBoxLayout(widget);
    layout->setContentsMargins(0, 0, 0, 0);
    
    // Title with AP
    QString titleText = QString::fromStdString(chartTitle);
    if (ap >= 0) {
        titleText += QString(" (AP = %1)").arg(ap, 0, 'f', 3);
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
    
    // PR curve series
    auto* prSeries = new QLineSeries();
    prSeries->setName("Precision-Recall Curve");
    prSeries->setPen(QPen(lineColor, lineWidth));
    
    for (size_t i = 0; i < precision.size(); ++i) {
        // Skip NaN and Inf values to prevent Qt Charts warnings
        if (std::isfinite(recall[i]) && std::isfinite(precision[i])) {
            prSeries->append(recall[i], precision[i]);
        }
    }
    
    chart->addSeries(prSeries);
    
    // Create axes
    auto* axisX = new QValueAxis();
    axisX->setTitleText(QString::fromStdString(xLabel));
    axisX->setRange(0, 1);
    axisX->setTitleBrush(QBrush(QColor(200, 200, 200)));
    axisX->setLabelsBrush(QBrush(QColor(200, 200, 200)));
    axisX->setGridLineColor(gridColor);
    
    // Grid visibility with style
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
        axisX->setMinorTickCount(4);
    }
    
    chart->addAxis(axisX, Qt::AlignBottom);
    prSeries->attachAxis(axisX);
    
    auto* axisY = new QValueAxis();
    axisY->setTitleText(QString::fromStdString(yLabel));
    axisY->setRange(0, 1);
    axisY->setTitleBrush(QBrush(QColor(200, 200, 200)));
    axisY->setLabelsBrush(QBrush(QColor(200, 200, 200)));
    axisY->setGridLineColor(gridColor);
    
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
        axisY->setMinorTickCount(4);
    }
    
    chart->addAxis(axisY, Qt::AlignLeft);
    prSeries->attachAxis(axisY);
    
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
