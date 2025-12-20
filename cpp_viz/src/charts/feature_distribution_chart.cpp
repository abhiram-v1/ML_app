#include "feature_distribution_chart.h"
#include "chart_properties.h"
#include <QWidget>
#include <QVBoxLayout>
#include <QLabel>
#include <QBrush>
#include <QColor>
#include <QPainter>
#include <QString>
#include <QStringList>
#include <QFont>
#include <QPen>
#include <Qt>
#include <QtCharts>
#include <algorithm>
#include <cmath>

QWidget* createFeatureDistributionChart(
    const std::vector<double>& data,
    int bins,
    const std::string& title,
    const std::map<std::string, std::string>& properties) {
    
    if (data.empty()) {
        return nullptr;
    }
    
    using namespace ChartProperties;
    
    // Parse properties - support both Python property names and legacy names
    std::string chartTitle = getProperty(properties, "title", title);
    int titleFontSize = parseInt(getProperty(properties, "title_font_size", "16"));
    
    // Axis titles
    std::string xLabel = getProperty(properties, "x_axis_title", "");
    if (xLabel.empty()) xLabel = getProperty(properties, "x_label", "Value Range");
    
    std::string yLabel = getProperty(properties, "y_axis_title", "");
    if (yLabel.empty()) yLabel = getProperty(properties, "y_label", "Frequency");
    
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
    QColor barColor = parseColor(getProperty(properties, "bar_color", plotColor.name().toStdString()));
    if (getProperty(properties, "bar_color", "") == "" && getProperty(properties, "plot_color", "") != "") {
        barColor = plotColor;
    }
    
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
    
    // Title with custom font size
    if (!chartTitle.empty()) {
        auto* titleLabel = new QLabel(QString::fromStdString(chartTitle));
        QString titleStyle = QString("font-size: %1px; font-weight: bold; padding: 5px; color: white;").arg(titleFontSize);
        titleLabel->setStyleSheet(titleStyle);
        layout->addWidget(titleLabel);
    }
    
    // Calculate min/max
    double minVal = *std::min_element(data.begin(), data.end());
    double maxVal = *std::max_element(data.begin(), data.end());
    double binWidth = (maxVal - minVal) / bins;
    
    // Create histogram bins
    std::vector<int> binCounts(bins, 0);
    for (double value : data) {
        int binIndex = static_cast<int>((value - minVal) / binWidth);
        if (binIndex >= bins) binIndex = bins - 1;
        if (binIndex < 0) binIndex = 0;
        binCounts[binIndex]++;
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
    
    // Create bar set
    auto* barSet = new QBarSet("Frequency");
    barSet->setColor(barColor);
    
    for (int count : binCounts) {
        *barSet << count;
    }
    
    auto* series = new QBarSeries();
    series->append(barSet);
    chart->addSeries(series);
    
    // Create category axis (bin labels)
    auto* axisX = new QBarCategoryAxis();
    QStringList categories;
    for (int i = 0; i < bins; ++i) {
        double binStart = minVal + i * binWidth;
        double binEnd = minVal + (i + 1) * binWidth;
        categories << QString("[%1-%2]").arg(binStart, 0, 'f', 2).arg(binEnd, 0, 'f', 2);
    }
    axisX->append(categories);
    axisX->setTitleText(QString::fromStdString(xLabel));
    axisX->setTitleBrush(QBrush(QColor(200, 200, 200)));
    axisX->setLabelsBrush(QBrush(QColor(200, 200, 200)));
    chart->addAxis(axisX, Qt::AlignBottom);
    series->attachAxis(axisX);
    
    // Create value axis
    auto* axisY = new QValueAxis();
    axisY->setTitleText(QString::fromStdString(yLabel));
    axisY->setTitleBrush(QBrush(QColor(200, 200, 200)));
    axisY->setLabelsBrush(QBrush(QColor(200, 200, 200)));
    axisY->setGridLineColor(gridColor);
    
    // Grid visibility with style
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
    series->attachAxis(axisY);
    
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
