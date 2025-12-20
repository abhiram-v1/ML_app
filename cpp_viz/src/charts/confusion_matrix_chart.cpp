#include "confusion_matrix_chart.h"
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

QWidget* createConfusionMatrixChart(
    const std::vector<std::vector<int>>& matrix,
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
    QColor correctColor = parseColor(getProperty(properties, "correct_color", "#00c800"));
    QColor errorColor = parseColor(getProperty(properties, "error_color", "#c80000"));
    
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
        QString label = i < labels.size() ? QString::fromStdString(labels[i]) : QString("Class %1").arg(i);
        table->setHorizontalHeaderItem(static_cast<int>(i), new QTableWidgetItem(label));
        table->setVerticalHeaderItem(static_cast<int>(i), new QTableWidgetItem(label));
    }
    
    // Find max value for color scaling
    int maxVal = 0;
    for (const auto& row : matrix) {
        for (int val : row) {
            maxVal = std::max(maxVal, val);
        }
    }
    
    // Populate table
    for (size_t i = 0; i < dim; ++i) {
        for (size_t j = 0; j < dim; ++j) {
            int value = matrix[i][j];
            auto* item = new QTableWidgetItem(QString::number(value));
            item->setTextAlignment(Qt::AlignCenter);
            item->setFont(QFont("Arial", 12, QFont::Bold));
            
            // Color coding: green for diagonal (correct), red for off-diagonal (errors)
            if (i == j) {
                // Correct predictions - green gradient
                int intensity = maxVal > 0 ? (255 * value / maxVal) : 0;
                QColor cellColor = correctColor;
                cellColor.setAlpha(std::min(intensity, 255));
                item->setBackground(cellColor);
                item->setForeground(QColor(255, 255, 255));
            } else {
                // Incorrect predictions - red gradient
                int intensity = maxVal > 0 ? (255 * value / maxVal) : 0;
                QColor cellColor = errorColor;
                cellColor.setAlpha(std::min(intensity, 255));
                item->setBackground(cellColor);
                item->setForeground(QColor(255, 255, 255));
            }
            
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
            padding: 15px;
            color: #ffffff;
        }
        QHeaderView::section {
            background-color: #2d2d30;
            color: #ffffff;
            padding: 10px;
            border: none;
            font-weight: bold;
            font-size: 12px;
        }
    )");
    
    // Resize columns to fit content
    table->resizeColumnsToContents();
    table->resizeRowsToContents();
    
    // Ensure minimum cell size
    for (int i = 0; i < static_cast<int>(dim); ++i) {
        table->setRowHeight(i, std::max(50, table->rowHeight(i)));
        table->setColumnWidth(i, std::max(80, table->columnWidth(i)));
    }
    
    table->setMinimumSize(static_cast<int>(dim) * 100, static_cast<int>(dim) * 60);
    
    layout->addWidget(table);
    widget->setMinimumSize(400, 400);
    
    return widget;
}

