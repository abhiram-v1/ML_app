#ifndef ROC_CURVE_CHART_H
#define ROC_CURVE_CHART_H

#include <QWidget>
#include <vector>
#include <string>
#include <map>

QWidget* createROCCurveChart(
    const std::vector<double>& fpr,
    const std::vector<double>& tpr,
    double auc,
    const std::string& title,
    const std::map<std::string, std::string>& properties = std::map<std::string, std::string>()
);

#endif // ROC_CURVE_CHART_H

