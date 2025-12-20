#include "viz_engine.h"
#include "charts/scatter_chart.h"
#include "charts/roc_curve_chart.h"
#include "charts/pr_curve_chart.h"
#include "charts/confusion_matrix_chart.h"
#include "charts/feature_distribution_chart.h"
#include "charts/correlation_heatmap_chart.h"
#include "charts/loss_curve_chart.h"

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

