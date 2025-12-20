#ifndef PR_CURVE_CHART_H
#define PR_CURVE_CHART_H

#include <QWidget>
#include <vector>
#include <string>
#include <map>

QWidget* createPRCurveChart(
    const std::vector<double>& precision,
    const std::vector<double>& recall,
    double ap,
    const std::string& title,
    const std::map<std::string, std::string>& properties = std::map<std::string, std::string>()
);

#endif // PR_CURVE_CHART_H

