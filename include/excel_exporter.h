#ifndef EXCEL_EXPORTER_H
#define EXCEL_EXPORTER_H

#include <string>
#include <vector>

struct MetricRow {
    std::string imagePath;
    int width = 0;
    int height = 0;
    std::string kernelLabel;
    int runs = 0;
    std::string method;
    std::string schedule;
    int workers = 1;
    double meanMs = 0.0;
    double medianMs = 0.0;
    double speedupMean = 0.0;
    double speedupMedian = 0.0;
    double efficiencyPct = 0.0;
    bool match = false;
    bool hasReference = true;
};

/// Export benchmark metric rows to a real Excel (.xlsx) workbook with zero external dependencies.
bool exportMetricsToXlsx(const std::string& filePath,
                         const std::vector<MetricRow>& rows);

#endif  // EXCEL_EXPORTER_H
