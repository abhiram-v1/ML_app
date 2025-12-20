#include "correlation_heatmap_chart.h"
#include "chart_properties.h"
#include <QTableWidget>
#include <QVBoxLayout>
#include <QLabel>
#include <QHeaderView>
#include <QColor>
#include <QAbstractItemView>
#include <QTableWidgetItem>
#include <QFont>
#include <QString>
#include <Qt>
#include <algorithm>
#include <cmath>

QWidget* createCorrelationHeatmapChart(
    const std::vector<std::vector<double>>& matrix,
    const std::vector<std::string>& labels,
    const std::string& title,
    const std::map<std::string, std::string>& properties) {
    
    if (matrix.empty() || matrix[0].empty()) {
        return nullptr;
    }
    
    using namespace ChartProperties;
    
    // Parse properties
    std::string chartTitle = getProperty(properties, "title", title);
    QColor bgColor = parseColor(getProperty(properties, "background_color", "#1e1e1e"));
    QColor positiveColor = parseColor(getProperty(properties, "positive_color", "#ff0000"));
    QColor negativeColor = parseColor(getProperty(properties, "negative_color", "#0000ff"));
    
    size_t dim = matrix.size();
    auto* widget = new QWidget();
    auto* layout = new QVBoxLayout(widget);
    layout->setContentsMargins(0, 0, 0, 0);
    
    // Title
    if (!chartTitle.empty()) {
        auto* titleLabel = new QLabel(QString::fromStdString(chartTitle));
        titleLabel->setStyleSheet("font-size: 14px; font-weight: bold; padding: 5px; color: white;");
        layout->addWidget(titleLabel);
    }
    
    // Create table
    auto* table = new QTableWidget(static_cast<int>(dim), static_cast<int>(dim));
    table->setEditTriggers(QAbstractItemView::NoEditTriggers);
    table->horizontalHeader()->setStretchLastSection(true);
    table->verticalHeader()->setStretchLastSection(true);
    
    // Set labels
    for (size_t i = 0; i < dim; ++i) {
        QString label = i < labels.size() ? QString::fromStdString(labels[i]) : QString("Feature %1").arg(i);
        table->setHorizontalHeaderItem(static_cast<int>(i), new QTableWidgetItem(label));
        table->setVerticalHeaderItem(static_cast<int>(i), new QTableWidgetItem(label));
    }
    
    // Populate table with color-coded correlation values
    for (size_t i = 0; i < dim; ++i) {
        for (size_t j = 0; j < dim; ++j) {
            double value = matrix[i][j];
            auto* item = new QTableWidgetItem(QString::number(value, 'f', 3));
            item->setTextAlignment(Qt::AlignCenter);
            item->setFont(QFont("Arial", 10));
            
            // Color coding: blue (negative) to white (zero) to red (positive)
            QColor color;
            if (value < 0) {
                // Blue for negative correlation
                int intensity = static_cast<int>(255 * std::abs(value));
                color = negativeColor;
                color.setAlpha(std::min(intensity, 255));
            } else {
                // Red for positive correlation
                int intensity = static_cast<int>(255 * value);
                color = positiveColor;
                color.setAlpha(std::min(intensity, 255));
            }
            
            item->setBackground(color);
            item->setForeground(QColor(255, 255, 255));
            
            table->setItem(static_cast<int>(i), static_cast<int>(j), item);
        }
    }
    
    // Style table
    QString bgColorStr = QString("rgb(%1, %2, %3)").arg(bgColor.red()).arg(bgColor.green()).arg(bgColor.blue());
    QString styleSheet = QString(R"(
        QTableWidget {
            border: 1px solid #3e3e42;
            background-color: %1;
            gridline-color: #3e3e42;
        }
    )").arg(bgColorStr);
    table->setStyleSheet(styleSheet + R"(
        QTableWidget::item {
            padding: 10px;
            color: #ffffff;
        }
        QHeaderView::section {
            background-color: #2d2d30;
            color: #ffffff;
            padding: 8px;
            border: none;
            font-weight: bold;
            font-size: 11px;
        }
    )");
    
    // Resize columns to fit content
    table->resizeColumnsToContents();
    table->resizeRowsToContents();
    
    // Ensure minimum cell size
    for (int i = 0; i < static_cast<int>(dim); ++i) {
        table->setRowHeight(i, std::max(40, table->rowHeight(i)));
        table->setColumnWidth(i, std::max(70, table->columnWidth(i)));
    }
    
    table->setMinimumSize(static_cast<int>(dim) * 80, static_cast<int>(dim) * 50);
    
    layout->addWidget(table);
    widget->setMinimumSize(400, 400);
    
    return widget;
}

