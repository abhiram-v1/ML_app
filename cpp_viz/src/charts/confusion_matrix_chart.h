#ifndef CONFUSION_MATRIX_CHART_H
#define CONFUSION_MATRIX_CHART_H

#include <QWidget>
#include <vector>
#include <string>
#include <map>

QWidget* createConfusionMatrixChart(
    const std::vector<std::vector<int>>& matrix,
    const std::vector<std::string>& labels,
    const std::string& title,
    const std::map<std::string, std::string>& properties = std::map<std::string, std::string>()
);

#endif // CONFUSION_MATRIX_CHART_H

