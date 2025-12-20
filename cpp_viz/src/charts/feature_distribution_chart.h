#ifndef FEATURE_DISTRIBUTION_CHART_H
#define FEATURE_DISTRIBUTION_CHART_H

#include <QWidget>
#include <vector>
#include <string>
#include <map>

QWidget* createFeatureDistributionChart(
    const std::vector<double>& data,
    int bins,
    const std::string& title,
    const std::map<std::string, std::string>& properties = std::map<std::string, std::string>()
);

#endif // FEATURE_DISTRIBUTION_CHART_H

