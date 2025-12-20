#include "chart_properties.h"
#include <sstream>
#include <iostream>
#include <algorithm>
#include <cctype>

namespace ChartProperties {
    
    QColor parseColor(const std::string& colorStr, const QColor& defaultColor) {
        if (colorStr.empty()) {
            return defaultColor;
        }
        
        // Handle hex color (#RRGGBB or #AARRGGBB)
        if (colorStr[0] == '#') {
            QString qstr = QString::fromStdString(colorStr);
            QColor color(qstr);
            if (color.isValid()) {
                return color;
            }
        }
        
        // Try parsing as RGB values
        if (colorStr.find(',') != std::string::npos) {
            std::istringstream iss(colorStr);
            int r, g, b;
            char comma1, comma2;
            if (iss >> r >> comma1 >> g >> comma2 >> b && comma1 == ',' && comma2 == ',') {
                return QColor(r, g, b);
            }
        }
        
        return defaultColor;
    }
    
    bool parseBool(const std::string& boolStr, bool defaultValue) {
        if (boolStr.empty()) {
            return defaultValue;
        }
        std::string lower = boolStr;
        std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
        return (lower == "true" || lower == "1" || lower == "yes");
    }
    
    int parseInt(const std::string& intStr, int defaultValue) {
        if (intStr.empty()) {
            return defaultValue;
        }
        try {
            return std::stoi(intStr);
        } catch (...) {
            return defaultValue;
        }
    }
    
    double parseDouble(const std::string& doubleStr, double defaultValue) {
        if (doubleStr.empty()) {
            return defaultValue;
        }
        try {
            return std::stod(doubleStr);
        } catch (...) {
            return defaultValue;
        }
    }
    
    std::string getProperty(const std::map<std::string, std::string>& props, 
                           const std::string& key, 
                           const std::string& defaultValue) {
        auto it = props.find(key);
        if (it != props.end()) {
            return it->second;
        }
        return defaultValue;
    }
}

