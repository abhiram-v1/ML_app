#ifndef INTERACTIVE_CHART_VIEW_H
#define INTERACTIVE_CHART_VIEW_H

#include <QtCharts/QChartView>
#include <QtCharts/QChart>
#include <QMouseEvent>
#include <QWheelEvent>
#include <QPointF>
#include <QCursor>

class InteractiveChartView : public QChartView {
    Q_OBJECT

public:
    explicit InteractiveChartView(QChart *chart, QWidget *parent = nullptr);

protected:
    // Zoom with mouse wheel
    void wheelEvent(QWheelEvent *event) override;

    // Pan with middle mouse button
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;

private:
    bool m_isPanning;
    QPoint m_lastMousePos;
};

#endif // INTERACTIVE_CHART_VIEW_H
