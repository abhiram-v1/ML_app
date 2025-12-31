#ifndef VIZ_ENGINE_H
#define VIZ_ENGINE_H

// Fix conflict between Python's "slots" member and Qt's "slots" keyword
#ifdef slots
#undef slots
#endif

#define PY_SSIZE_T_CLEAN
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

// Include Qt headers after Python/pybind11 to avoid conflicts
#include <QWidget>
#include <memory>
#include <string>
#include <vector>
#include <map>

namespace py = pybind11;

class VizEngine {
public:
    VizEngine();
    ~VizEngine();

    // Scatter plot (2D and 3D)
    QWidget* createScatterPlot(
        const py::array_t<double>& x,
        const py::array_t<double>& y,
        const py::array_t<double>& z = py::array_t<double>(),
        const py::array_t<double>& colors = py::array_t<double>(),
        bool is3D = false,
        const std::string& title = "Scatter Plot",
        const std::map<std::string, std::string>& properties = std::map<std::string, std::string>()
    );

    // ROC Curve
    QWidget* createROCCurve(
        const py::array_t<double>& fpr,
        const py::array_t<double>& tpr,
        double auc,
        const std::string& title = "ROC Curve",
        const std::map<std::string, std::string>& properties = std::map<std::string, std::string>()
    );

    // Precision-Recall Curve
    QWidget* createPRCurve(
        const py::array_t<double>& precision,
        const py::array_t<double>& recall,
        double ap,
        const std::string& title = "Precision-Recall Curve",
        const std::map<std::string, std::string>& properties = std::map<std::string, std::string>()
    );

    // Confusion Matrix
    QWidget* createConfusionMatrix(
        const py::array_t<int>& matrix,
        const std::vector<std::string>& labels = std::vector<std::string>(),
        const std::string& title = "Confusion Matrix",
        const std::map<std::string, std::string>& properties = std::map<std::string, std::string>()
    );

    // Feature Distribution (Histogram)
    QWidget* createFeatureDistribution(
        const py::array_t<double>& data,
        int bins = 30,
        const std::string& title = "Feature Distribution",
        const std::map<std::string, std::string>& properties = std::map<std::string, std::string>()
    );

    // Correlation Heatmap
    QWidget* createCorrelationHeatmap(
        const py::array_t<double>& correlation_matrix,
        const std::vector<std::string>& labels = std::vector<std::string>(),
        const std::string& title = "Correlation Heatmap",
        const std::map<std::string, std::string>& properties = std::map<std::string, std::string>()
    );

    // Loss Curve
    QWidget* createLossCurve(
        const py::array_t<double>& epochs,
        const py::array_t<double>& train_loss,
        const py::array_t<double>& val_loss = py::array_t<double>(),
        const std::string& title = "Loss Curve",
        const std::map<std::string, std::string>& properties = std::map<std::string, std::string>()
    );

    // Modern renderer methods (opt-in via properties)
    QWidget* createModernScatterPlot(
        const py::array_t<double>& x,
        const py::array_t<double>& y,
        const py::array_t<double>& z = py::array_t<double>(),
        const py::array_t<double>& colors = py::array_t<double>(),
        bool is3D = false,
        const std::string& title = "Scatter Plot",
        const std::map<std::string, std::string>& properties = std::map<std::string, std::string>()
    );

private:
    // Helper methods
    std::vector<double> numpyToVector(const py::array_t<double>& arr);
    std::vector<int> numpyToVectorInt(const py::array_t<int>& arr);
    
    // Check if modern renderer should be used
    bool shouldUseModernRenderer(const std::map<std::string, std::string>& properties) const;
};

#endif // VIZ_ENGINE_H

