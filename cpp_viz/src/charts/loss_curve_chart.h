#ifndef LOSS_CURVE_CHART_H
#define LOSS_CURVE_CHART_H

#include <QWidget>
#include <vector>
#include <string>
#include <map>

QWidget* createLossCurveChart(
    const std::vector<double>& epochs,
    const std::vector<double>& train_loss,
    const std::vector<double>& val_loss,
    const std::string& title,
    const std::map<std::string, std::string>& properties = std::map<std::string, std::string>()
);

#endif // LOSS_CURVE_CHART_H

