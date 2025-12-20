#include "interactive_chart_view.h"

InteractiveChartView::InteractiveChartView(QChart *chart, QWidget *parent)
    : QChartView(chart, parent), m_isPanning(false) {
    setRenderHint(QPainter::Antialiasing);
    // Enable mouse tracking for hover effects if needed
    setMouseTracking(true);
}

void InteractiveChartView::wheelEvent(QWheelEvent *event) {
    if (event->angleDelta().y() > 0) {
        chart()->zoomIn();
    } else {
        chart()->zoomOut();
    }
    event->accept();
}

void InteractiveChartView::mousePressEvent(QMouseEvent *event) {
    if (event->button() == Qt::MiddleButton) {
        m_isPanning = true;
        m_lastMousePos = event->pos();
        setCursor(Qt::ClosedHandCursor);
        event->accept();
    } else {
        QChartView::mousePressEvent(event);
    }
}

void InteractiveChartView::mouseMoveEvent(QMouseEvent *event) {
    if (m_isPanning) {
        QPoint delta = event->pos() - m_lastMousePos;
        m_lastMousePos = event->pos();
        
        // Scroll the chart
        // Note: scroll parameters are dx, dy. 
        // Moving mouse right (positive delta.x) should move view left (negative scroll)
        chart()->scroll(-delta.x(), delta.y());
        event->accept();
    } else {
        QChartView::mouseMoveEvent(event);
    }
}

void InteractiveChartView::mouseReleaseEvent(QMouseEvent *event) {
    if (event->button() == Qt::MiddleButton) {
        m_isPanning = false;
        setCursor(Qt::ArrowCursor);
        event->accept();
    } else {
        QChartView::mouseReleaseEvent(event);
    }
}


