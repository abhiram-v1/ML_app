#ifndef CHART_PROPERTIES_H
#define CHART_PROPERTIES_H

#include <QColor>
#include <QString>
#include <string>
#include <map>

// Helper functions to parse visualization properties
namespace ChartProperties {
    // Parse hex color string to QColor
    QColor parseColor(const std::string& colorStr, const QColor& defaultColor = QColor(0, 122, 204));
    
    // Parse boolean string ("true"/"false") to bool
    bool parseBool(const std::string& boolStr, bool defaultValue = false);
    
    // Parse integer from string
    int parseInt(const std::string& intStr, int defaultValue = 0);
    
    // Parse double from string
    double parseDouble(const std::string& doubleStr, double defaultValue = 0.0);
    
    // Get property from map with default
    std::string getProperty(const std::map<std::string, std::string>& props, 
                           const std::string& key, 
                           const std::string& defaultValue = "");
}

#endif // CHART_PROPERTIES_H

