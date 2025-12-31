#define PY_SSIZE_T_CLEAN
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <QWidget>
#include <iostream>
#include <map>
#include <string>
#include "../viz_engine.h"

namespace py = pybind11;

// Helper function to convert py::dict to std::map<std::string, std::string>
std::map<std::string, std::string> dict_to_map(const py::dict& props) {
        std::map<std::string, std::string> result;
        if (props.is_none() || props.empty()) {
            return result;
        }
        for (auto item : props) {
            std::string key = py::cast<std::string>(item.first);
            std::string value;
            
            // Handle different types explicitly to ensure correct string representation
            if (py::isinstance<py::bool_>(item.second)) {
                bool b = py::cast<bool>(item.second);
                value = b ? "true" : "false";
            } else if (py::isinstance<py::int_>(item.second)) {
                value = std::to_string(py::cast<int>(item.second));
            } else if (py::isinstance<py::float_>(item.second)) {
                value = std::to_string(py::cast<double>(item.second));
            } else if (py::isinstance<py::str>(item.second)) {
                value = py::cast<std::string>(item.second);
            } else {
                // Fallback for other types
                try {
                    value = py::cast<std::string>(item.second);
                } catch (...) {
                    value = py::str(item.second);
                }
            }
            
            result[key] = value;
        }
        return result;
    }

PYBIND11_MODULE(cpp_viz, m) {
    m.doc() = "C++ Visualization Engine for ML Node System";

    py::class_<VizEngine>(m, "VizEngine")
        .def(py::init<>())
        .def("create_scatter_plot", 
             [](VizEngine& self, const py::array_t<double>& x, const py::array_t<double>& y,
                const py::array_t<double>& z, const py::array_t<double>& colors,
                bool is3d, const std::string& title, const py::dict& properties) -> py::object {
                 std::map<std::string, std::string> props = dict_to_map(properties);
                 QWidget* widget = self.createScatterPlot(x, y, z, colors, is3d, title, props);
                 // Use PySide6's Shiboken to wrap the QWidget pointer
                 py::object shiboken = py::module_::import("shiboken6");
                 py::object wrapInstance = shiboken.attr("wrapInstance");
                 py::object qwidget_type = py::module_::import("PySide6.QtWidgets").attr("QWidget");
                 return wrapInstance(reinterpret_cast<size_t>(widget), qwidget_type);
             },
             py::arg("x"), py::arg("y"),
             py::arg("z") = py::array_t<double>(),
             py::arg("colors") = py::array_t<double>(),
             py::arg("is3d") = false,
             py::arg("title") = "Scatter Plot",
             py::arg("properties") = py::dict(),
             "Create a scatter plot widget")
        
        .def("create_roc_curve",
             [](VizEngine& self, const py::array_t<double>& fpr, const py::array_t<double>& tpr,
                double auc, const std::string& title, const py::dict& properties) -> py::object {
                 std::map<std::string, std::string> props = dict_to_map(properties);
                 QWidget* widget = self.createROCCurve(fpr, tpr, auc, title, props);
                 py::object shiboken = py::module_::import("shiboken6");
                 py::object wrapInstance = shiboken.attr("wrapInstance");
                 py::object qwidget_type = py::module_::import("PySide6.QtWidgets").attr("QWidget");
                 return wrapInstance(reinterpret_cast<size_t>(widget), qwidget_type);
             },
             py::arg("fpr"), py::arg("tpr"), py::arg("auc"),
             py::arg("title") = "ROC Curve",
             py::arg("properties") = py::dict(),
             "Create an ROC curve widget")
        
        .def("create_pr_curve",
             [](VizEngine& self, const py::array_t<double>& precision, const py::array_t<double>& recall,
                double ap, const std::string& title, const py::dict& properties) -> py::object {
                 std::map<std::string, std::string> props = dict_to_map(properties);
                 QWidget* widget = self.createPRCurve(precision, recall, ap, title, props);
                 py::object shiboken = py::module_::import("shiboken6");
                 py::object wrapInstance = shiboken.attr("wrapInstance");
                 py::object qwidget_type = py::module_::import("PySide6.QtWidgets").attr("QWidget");
                 return wrapInstance(reinterpret_cast<size_t>(widget), qwidget_type);
             },
             py::arg("precision"), py::arg("recall"), py::arg("ap"),
             py::arg("title") = "Precision-Recall Curve",
             py::arg("properties") = py::dict(),
             "Create a Precision-Recall curve widget")
        
        .def("create_confusion_matrix",
             [](VizEngine& self, const py::array_t<int>& matrix,
                const std::vector<std::string>& labels, const std::string& title, const py::dict& properties) -> py::object {
                 std::map<std::string, std::string> props = dict_to_map(properties);
                 QWidget* widget = self.createConfusionMatrix(matrix, labels, title, props);
                 py::object shiboken = py::module_::import("shiboken6");
                 py::object wrapInstance = shiboken.attr("wrapInstance");
                 py::object qwidget_type = py::module_::import("PySide6.QtWidgets").attr("QWidget");
                 return wrapInstance(reinterpret_cast<size_t>(widget), qwidget_type);
             },
             py::arg("matrix"),
             py::arg("labels") = std::vector<std::string>(),
             py::arg("title") = "Confusion Matrix",
             py::arg("properties") = py::dict(),
             "Create a confusion matrix widget")
        
        .def("create_feature_distribution",
             [](VizEngine& self, const py::array_t<double>& data,
                int bins, const std::string& title, const py::dict& properties) -> py::object {
                 std::map<std::string, std::string> props = dict_to_map(properties);
                 QWidget* widget = self.createFeatureDistribution(data, bins, title, props);
                 py::object shiboken = py::module_::import("shiboken6");
                 py::object wrapInstance = shiboken.attr("wrapInstance");
                 py::object qwidget_type = py::module_::import("PySide6.QtWidgets").attr("QWidget");
                 return wrapInstance(reinterpret_cast<size_t>(widget), qwidget_type);
             },
             py::arg("data"), py::arg("bins") = 30,
             py::arg("title") = "Feature Distribution",
             py::arg("properties") = py::dict(),
             "Create a feature distribution histogram widget")
        
        .def("create_correlation_heatmap",
             [](VizEngine& self, const py::array_t<double>& correlation_matrix,
                const std::vector<std::string>& labels, const std::string& title, const py::dict& properties) -> py::object {
                 std::map<std::string, std::string> props = dict_to_map(properties);
                 QWidget* widget = self.createCorrelationHeatmap(correlation_matrix, labels, title, props);
                 py::object shiboken = py::module_::import("shiboken6");
                 py::object wrapInstance = shiboken.attr("wrapInstance");
                 py::object qwidget_type = py::module_::import("PySide6.QtWidgets").attr("QWidget");
                 return wrapInstance(reinterpret_cast<size_t>(widget), qwidget_type);
             },
             py::arg("correlation_matrix"),
             py::arg("labels") = std::vector<std::string>(),
             py::arg("title") = "Correlation Heatmap",
             py::arg("properties") = py::dict(),
             "Create a correlation heatmap widget")
        
        .def("create_loss_curve",
             [](VizEngine& self, const py::array_t<double>& epochs, const py::array_t<double>& train_loss,
                const py::array_t<double>& val_loss, const std::string& title, const py::dict& properties) -> py::object {
                 std::map<std::string, std::string> props = dict_to_map(properties);
                 QWidget* widget = self.createLossCurve(epochs, train_loss, val_loss, title, props);
                 py::object shiboken = py::module_::import("shiboken6");
                 py::object wrapInstance = shiboken.attr("wrapInstance");
                 py::object qwidget_type = py::module_::import("PySide6.QtWidgets").attr("QWidget");
                 return wrapInstance(reinterpret_cast<size_t>(widget), qwidget_type);
             },
             py::arg("epochs"), py::arg("train_loss"),
             py::arg("val_loss") = py::array_t<double>(),
             py::arg("title") = "Loss Curve",
             py::arg("properties") = py::dict(),
             "Create a loss curve widget")
        
        .def("create_modern_scatter_plot",
             [](VizEngine& self, const py::array_t<double>& x, const py::array_t<double>& y,
                const py::array_t<double>& z, const py::array_t<double>& colors,
                bool is3d, const std::string& title, const py::dict& properties) -> py::object {
                 std::map<std::string, std::string> props = dict_to_map(properties);
                 QWidget* widget = self.createModernScatterPlot(x, y, z, colors, is3d, title, props);
                 py::object shiboken = py::module_::import("shiboken6");
                 py::object wrapInstance = shiboken.attr("wrapInstance");
                 py::object qwidget_type = py::module_::import("PySide6.QtWidgets").attr("QWidget");
                 return wrapInstance(reinterpret_cast<size_t>(widget), qwidget_type);
             },
             py::arg("x"), py::arg("y"),
             py::arg("z") = py::array_t<double>(),
             py::arg("colors") = py::array_t<double>(),
             py::arg("is3d") = false,
             py::arg("title") = "Scatter Plot",
             py::arg("properties") = py::dict(),
             "Create a modern GPU-accelerated scatter plot widget");
}

