#include "viz_engine.h"
#include "charts/scatter_chart.h"
#include "charts/roc_curve_chart.h"
#include "charts/pr_curve_chart.h"
#include "charts/confusion_matrix_chart.h"
#include "charts/feature_distribution_chart.h"
#include "charts/correlation_heatmap_chart.h"
#include "charts/loss_curve_chart.h"
#include "charts/modern_chart_widget.h"
#include "charts/modern_chart_node.h"
#include "charts/chart_properties.h"
#include <QCoreApplication>
#include <Qt>

#include <stdexcept>
#include <algorithm>
#include <cmath>

VizEngine::VizEngine() = default;
VizEngine::~VizEngine() = default;

std::vector<double> VizEngine::numpyToVector(const py::array_t<double>& arr) {
    auto buf = arr.request();
    double* ptr = static_cast<double*>(buf.ptr);
    return std::vector<double>(ptr, ptr + buf.size);
}

std::vector<int> VizEngine::numpyToVectorInt(const py::array_t<int>& arr) {
    auto buf = arr.request();
    int* ptr = static_cast<int*>(buf.ptr);
    return std::vector<int>(ptr, ptr + buf.size);
}

QWidget* VizEngine::createScatterPlot(
    const py::array_t<double>& x,
    const py::array_t<double>& y,
    const py::array_t<double>& z,
    const py::array_t<double>& colors,
    bool is3D,
    const std::string& title,
    const std::map<std::string, std::string>& properties) {
    
    // Check if modern renderer should be used
    bool useModern = shouldUseModernRenderer(properties);
    if (useModern) {
        return createModernScatterPlot(x, y, z, colors, is3D, title, properties);
    }
    
    // Use legacy Qt Charts renderer
    auto x_vec = numpyToVector(x);
    auto y_vec = numpyToVector(y);
    
    std::vector<double> z_vec;
    if (z.size() > 0) {
        z_vec = numpyToVector(z);
    }
    
    std::vector<double> color_vec;
    if (colors.size() > 0) {
        color_vec = numpyToVector(colors);
    }
    
    return createScatterChart(x_vec, y_vec, z_vec, color_vec, is3D, title, properties);
}

QWidget* VizEngine::createROCCurve(
    const py::array_t<double>& fpr,
    const py::array_t<double>& tpr,
    double auc,
    const std::string& title,
    const std::map<std::string, std::string>& properties) {
    
    auto fpr_vec = numpyToVector(fpr);
    auto tpr_vec = numpyToVector(tpr);
    
    return createROCCurveChart(fpr_vec, tpr_vec, auc, title, properties);
}

QWidget* VizEngine::createPRCurve(
    const py::array_t<double>& precision,
    const py::array_t<double>& recall,
    double ap,
    const std::string& title,
    const std::map<std::string, std::string>& properties) {
    
    auto precision_vec = numpyToVector(precision);
    auto recall_vec = numpyToVector(recall);
    
    return createPRCurveChart(precision_vec, recall_vec, ap, title, properties);
}

QWidget* VizEngine::createConfusionMatrix(
    const py::array_t<int>& matrix,
    const std::vector<std::string>& labels,
    const std::string& title,
    const std::map<std::string, std::string>& properties) {
    
    auto matrix_vec = numpyToVectorInt(matrix);
    
    // Determine matrix dimensions (assuming square matrix)
    size_t size = matrix_vec.size();
    size_t dim = static_cast<size_t>(std::sqrt(size));
    
    // Reshape to 2D
    std::vector<std::vector<int>> matrix_2d(dim, std::vector<int>(dim));
    for (size_t i = 0; i < dim; ++i) {
        for (size_t j = 0; j < dim; ++j) {
            matrix_2d[i][j] = matrix_vec[i * dim + j];
        }
    }
    
    return createConfusionMatrixChart(matrix_2d, labels, title, properties);
}

QWidget* VizEngine::createFeatureDistribution(
    const py::array_t<double>& data,
    int bins,
    const std::string& title,
    const std::map<std::string, std::string>& properties) {
    
    auto data_vec = numpyToVector(data);
    return createFeatureDistributionChart(data_vec, bins, title, properties);
}

QWidget* VizEngine::createCorrelationHeatmap(
    const py::array_t<double>& correlation_matrix,
    const std::vector<std::string>& labels,
    const std::string& title,
    const std::map<std::string, std::string>& properties) {
    
    auto matrix_vec = numpyToVector(correlation_matrix);
    
    // Determine matrix dimensions (assuming square matrix)
    size_t size = matrix_vec.size();
    size_t dim = static_cast<size_t>(std::sqrt(size));
    
    // Reshape to 2D
    std::vector<std::vector<double>> matrix_2d(dim, std::vector<double>(dim));
    for (size_t i = 0; i < dim; ++i) {
        for (size_t j = 0; j < dim; ++j) {
            matrix_2d[i][j] = matrix_vec[i * dim + j];
        }
    }
    
    return createCorrelationHeatmapChart(matrix_2d, labels, title, properties);
}

QWidget* VizEngine::createLossCurve(
    const py::array_t<double>& epochs,
    const py::array_t<double>& train_loss,
    const py::array_t<double>& val_loss,
    const std::string& title,
    const std::map<std::string, std::string>& properties) {
    
    auto epochs_vec = numpyToVector(epochs);
    auto train_loss_vec = numpyToVector(train_loss);
    
    std::vector<double> val_loss_vec;
    if (val_loss.size() > 0) {
        val_loss_vec = numpyToVector(val_loss);
    }
    
    return createLossCurveChart(epochs_vec, train_loss_vec, val_loss_vec, title, properties);
}

QWidget* VizEngine::createModernScatterPlot(
    const py::array_t<double>& x,
    const py::array_t<double>& y,
    const py::array_t<double>& z,
    const py::array_t<double>& colors,
    bool is3D,
    const std::string& title,
    const std::map<std::string, std::string>& properties) {
    
    using namespace ChartProperties;
    
    auto x_vec = numpyToVector(x);
    auto y_vec = numpyToVector(y);
    
    if (x_vec.size() != y_vec.size() || x_vec.empty()) {
        return nullptr;
    }
    
    // CRITICAL: Check if QApplication exists before creating Qt widgets
    // Qt requires QApplication to exist before creating any QWidget
    QCoreApplication* app = QCoreApplication::instance();
    bool hasQApp = (app != nullptr);
    
    if (!hasQApp) {
        // Fallback to legacy renderer if QApplication doesn't exist
        // This should never happen in normal Python usage, but handle gracefully
        return createScatterChart(x_vec, y_vec, std::vector<double>(), std::vector<double>(), is3D, title, properties);
    }
    
    // Try to create widget - catch any Qt initialization errors
    ModernChartWidget* widget = nullptr;
    try {
        widget = new ModernChartWidget();
    } catch (const std::exception& e) {
        // Fallback to legacy renderer on any error
        return createScatterChart(x_vec, y_vec, std::vector<double>(), std::vector<double>(), is3D, title, properties);
    } catch (...) {
        // Fallback to legacy renderer on any error
        return createScatterChart(x_vec, y_vec, std::vector<double>(), std::vector<double>(), is3D, title, properties);
    }
    
    if (!widget) {
        return createScatterChart(x_vec, y_vec, std::vector<double>(), std::vector<double>(), is3D, title, properties);
    }
    
    // Set Qt::WA_DeleteOnClose to ensure cleanup when widget is destroyed
    widget->setAttribute(Qt::WA_DeleteOnClose, false); // Let parent manage lifetime
    
    // Create scatter chart node
    auto chartNode = std::make_shared<ModernScatterChartNode>();
    chartNode->setTitle(title);
    
    // Parse properties
    QColor bgColor = parseColor(getProperty(properties, "background_color", "#1e1e1e"));
    QColor plotColor = parseColor(getProperty(properties, "plot_color", "#4ec9b0"));
    float pointSize = static_cast<float>(parseDouble(getProperty(properties, "point_size", "8")));
    
    chartNode->setBackgroundColor(bgColor);
    chartNode->setPointColor(plotColor);
    chartNode->setPointSize(pointSize);
    
    // Set data
    chartNode->setData(x_vec, y_vec);
    
    // Set colors if provided
    if (colors.size() > 0) {
        auto color_vec = numpyToVector(colors);
        std::vector<QColor> pointColors;
        pointColors.reserve(color_vec.size());
        
        double minColor = *std::min_element(color_vec.begin(), color_vec.end());
        double maxColor = *std::max_element(color_vec.begin(), color_vec.end());
        double colorRange = maxColor - minColor;
        
        for (double val : color_vec) {
            if (colorRange > 0) {
                double normalized = (val - minColor) / colorRange;
                int hue = static_cast<int>(normalized * 270); // 0 (blue) to 270 (red)
                pointColors.push_back(QColor::fromHsv(hue, 255, 255));
            } else {
                pointColors.push_back(plotColor);
            }
        }
        chartNode->setColors(pointColors);
    }
    
    // Set root node
    widget->setRootNode(chartNode);
    
    return widget;
}

bool VizEngine::shouldUseModernRenderer(const std::map<std::string, std::string>& properties) const {
    using namespace ChartProperties;
    
    std::string useModern = getProperty(properties, "use_modern_renderer", "");
    if (!useModern.empty()) {
        return parseBool(useModern, false);
    }
    
    // Default: use modern renderer if animation is enabled
    std::string animationEnabled = getProperty(properties, "animation_enabled", "");
    if (!animationEnabled.empty()) {
        return parseBool(animationEnabled, false);
    }
    
    return false; // Default to legacy renderer for backward compatibility
}

