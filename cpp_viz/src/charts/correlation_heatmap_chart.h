#ifndef CORRELATION_HEATMAP_CHART_H
#define CORRELATION_HEATMAP_CHART_H

#include <QWidget>
#include <vector>
#include <string>
#include <map>

QWidget* createCorrelationHeatmapChart(
    const std::vector<std::vector<double>>& matrix,
    const std::vector<std::string>& labels,
    const std::string& title,
    const std::map<std::string, std::string>& properties = std::map<std::string, std::string>()
);

#endif // CORRELATION_HEATMAP_CHART_H

