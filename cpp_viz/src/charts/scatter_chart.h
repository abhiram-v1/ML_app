#ifndef SCATTER_CHART_H
#define SCATTER_CHART_H

#include <QWidget>
#include <vector>
#include <string>
#include <map>

QWidget* createScatterChart(
    const std::vector<double>& x,
    const std::vector<double>& y,
    const std::vector<double>& z,
    const std::vector<double>& colors,
    bool is3D,
    const std::string& title,
    const std::map<std::string, std::string>& properties = std::map<std::string, std::string>()
);

#endif // SCATTER_CHART_H

