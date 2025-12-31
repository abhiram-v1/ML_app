#include "loss_curve_chart.h"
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

QWidget* createLossCurveChart(
    const std::vector<double>& epochs,
    const std::vector<double>& train_loss,
    const std::vector<double>& val_loss,
    const std::string& title,
    const std::map<std::string, std::string>& properties) {
    
    if (epochs.size() != train_loss.size() || epochs.empty()) {
        return nullptr;
    }
    
    using namespace ChartProperties;
    
    // Parse properties - support both Python property names and legacy names
    std::string chartTitle = getProperty(properties, "title", title);
    int titleFontSize = parseInt(getProperty(properties, "title_font_size", "16"));
    
    // Axis titles
    std::string xLabel = getProperty(properties, "x_axis_title", "");
    if (xLabel.empty()) xLabel = getProperty(properties, "x_label", "Epoch");
    
    std::string yLabel = getProperty(properties, "y_axis_title", "");
    if (yLabel.empty()) yLabel = getProperty(properties, "y_label", "Loss");
    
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
    QColor trainLineColor = parseColor(getProperty(properties, "train_line_color", plotColor.name().toStdString()));
    QColor valLineColor = parseColor(getProperty(properties, "val_line_color", "#ff6347"));
    if (getProperty(properties, "train_line_color", "") == "" && getProperty(properties, "plot_color", "") != "") {
        trainLineColor = plotColor;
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
    
    // Training loss series
    auto* trainSeries = new QLineSeries();
    trainSeries->setName("Training Loss");
    trainSeries->setPen(QPen(trainLineColor, lineWidth));
    
    for (size_t i = 0; i < epochs.size(); ++i) {
        // Skip NaN and Inf values to prevent Qt Charts warnings
        if (std::isfinite(epochs[i]) && std::isfinite(train_loss[i])) {
            trainSeries->append(epochs[i], train_loss[i]);
        }
    }
    
    chart->addSeries(trainSeries);
    
    // Validation loss series (if provided)
    QLineSeries* valSeries = nullptr;
    if (!val_loss.empty() && val_loss.size() == epochs.size()) {
        valSeries = new QLineSeries();
        valSeries->setName("Validation Loss");
        valSeries->setPen(QPen(valLineColor, lineWidth));
        
        for (size_t i = 0; i < epochs.size(); ++i) {
            // Skip NaN and Inf values to prevent Qt Charts warnings
            if (std::isfinite(epochs[i]) && std::isfinite(val_loss[i])) {
                valSeries->append(epochs[i], val_loss[i]);
            }
        }
        
        chart->addSeries(valSeries);
    }
    
    // Create axes
    auto* axisX = new QValueAxis();
    axisX->setTitleText(QString::fromStdString(xLabel));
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
    trainSeries->attachAxis(axisX);
    
    auto* axisY = new QValueAxis();
    axisY->setTitleText(QString::fromStdString(yLabel));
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
    trainSeries->attachAxis(axisY);
    
    // Attach validation series to axes if it exists
    if (valSeries != nullptr) {
        valSeries->attachAxis(axisX);
        valSeries->attachAxis(axisY);
    }
    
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
