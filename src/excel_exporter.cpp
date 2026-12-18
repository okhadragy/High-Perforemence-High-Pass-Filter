#include "excel_exporter.h"

#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace std;

namespace {

uint32_t crc32(const string& data) {
    uint32_t crc = 0xFFFFFFFFu;
    for (unsigned char byte : data) {
        crc ^= byte;
        for (int bit = 0; bit < 8; bit++) {
            uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

void writeU16(ostream& out, uint16_t val) {
    char buf[2] = {
        static_cast<char>(val & 0xFFu),
        static_cast<char>((val >> 8) & 0xFFu)
    };
    out.write(buf, 2);
}

void writeU32(ostream& out, uint32_t val) {
    char buf[4] = {
        static_cast<char>(val & 0xFFu),
        static_cast<char>((val >> 8) & 0xFFu),
        static_cast<char>((val >> 16) & 0xFFu),
        static_cast<char>((val >> 24) & 0xFFu)
    };
    out.write(buf, 4);
}

struct ZipEntry {
    string name;
    string content;
    uint32_t crc = 0;
    uint32_t offset = 0;
};

bool writeZipArchive(const string& filePath, vector<ZipEntry>& entries) {
    ofstream out(filePath, ios::binary);
    if (!out) {
        cerr << "Error: could not open " << filePath << " for writing\n";
        return false;
    }

    // Write local file headers + raw (STORE) content
    for (auto& e : entries) {
        e.crc = crc32(e.content);
        e.offset = static_cast<uint32_t>(out.tellp());
        uint32_t size = static_cast<uint32_t>(e.content.size());
        uint16_t nameLen = static_cast<uint16_t>(e.name.size());

        writeU32(out, 0x04034B50u);  // Local file header signature
        writeU16(out, 20);           // Version needed to extract (2.0)
        writeU16(out, 0);            // General purpose bit flag
        writeU16(out, 0);            // Compression method: 0 (STORE)
        writeU16(out, 0);            // Last mod file time
        writeU16(out, 0x0021);       // Last mod file date (1980-01-01)
        writeU32(out, e.crc);        // CRC-32
        writeU32(out, size);         // Compressed size
        writeU32(out, size);         // Uncompressed size
        writeU16(out, nameLen);      // File name length
        writeU16(out, 0);            // Extra field length
        out.write(e.name.data(), nameLen);
        out.write(e.content.data(), size);
    }

    uint32_t cdStart = static_cast<uint32_t>(out.tellp());

    // Write central directory headers
    for (const auto& e : entries) {
        uint32_t size = static_cast<uint32_t>(e.content.size());
        uint16_t nameLen = static_cast<uint16_t>(e.name.size());

        writeU32(out, 0x02014B50u);  // Central directory file header signature
        writeU16(out, 20);           // Version made by
        writeU16(out, 20);           // Version needed to extract
        writeU16(out, 0);            // General purpose bit flag
        writeU16(out, 0);            // Compression method: 0 (STORE)
        writeU16(out, 0);            // Last mod file time
        writeU16(out, 0x0021);       // Last mod file date (1980-01-01)
        writeU32(out, e.crc);        // CRC-32
        writeU32(out, size);         // Compressed size
        writeU32(out, size);         // Uncompressed size
        writeU16(out, nameLen);      // File name length
        writeU16(out, 0);            // Extra field length
        writeU16(out, 0);            // File comment length
        writeU16(out, 0);            // Disk number start
        writeU16(out, 0);            // Internal file attributes
        writeU32(out, 0);            // External file attributes
        writeU32(out, e.offset);     // Relative offset of local header
        out.write(e.name.data(), nameLen);
    }

    uint32_t cdEnd = static_cast<uint32_t>(out.tellp());
    uint32_t cdSize = cdEnd - cdStart;
    uint16_t count = static_cast<uint16_t>(entries.size());

    // End of central directory record
    writeU32(out, 0x06054B50u);  // EOCD signature
    writeU16(out, 0);            // Number of this disk
    writeU16(out, 0);            // Disk where central directory starts
    writeU16(out, count);        // Records on this disk
    writeU16(out, count);        // Total records
    writeU32(out, cdSize);       // Size of central directory
    writeU32(out, cdStart);      // Offset of central directory
    writeU16(out, 0);            // Comment length

    return out.good();
}

string xmlEscape(const string& input) {
    string escaped;
    escaped.reserve(input.size());
    for (char c : input) {
        switch (c) {
            case '&':  escaped += "&amp;";  break;
            case '<':  escaped += "&lt;";   break;
            case '>':  escaped += "&gt;";   break;
            case '"':  escaped += "&quot;"; break;
            case '\'': escaped += "&apos;"; break;
            default:   escaped += c;        break;
        }
    }
    return escaped;
}

string colLetter(int colIndex) {
    string col;
    int n = colIndex + 1;
    while (n > 0) {
        int rem = (n - 1) % 26;
        col = static_cast<char>('A' + rem) + col;
        n = (n - 1) / 26;
    }
    return col;
}

string textCell(int row, int col, const string& text, int style = 0) {
    ostringstream ss;
    ss << "<c r=\"" << colLetter(col) << row << "\" t=\"inlineStr\"";
    if (style > 0) ss << " s=\"" << style << "\"";
    ss << "><is><t>" << xmlEscape(text) << "</t></is></c>";
    return ss.str();
}

string intCell(int row, int col, int value) {
    ostringstream ss;
    ss << "<c r=\"" << colLetter(col) << row << "\"><v>" << value << "</v></c>";
    return ss.str();
}

string doubleCell(int row, int col, double value, int precision) {
    ostringstream ss;
    ss << "<c r=\"" << colLetter(col) << row << "\"><v>"
       << fixed << setprecision(precision) << value << "</v></c>";
    return ss.str();
}

string buildSheetXml(const vector<MetricRow>& rows) {
    ostringstream ss;
    ss << "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
       << "<worksheet xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\">\n"
       << "  <cols>\n"
       << "    <col min=\"1\" max=\"1\" width=\"24\" customWidth=\"1\"/>\n"
       << "    <col min=\"2\" max=\"5\" width=\"10\" customWidth=\"1\"/>\n"
       << "    <col min=\"6\" max=\"7\" width=\"14\" customWidth=\"1\"/>\n"
       << "    <col min=\"8\" max=\"8\" width=\"10\" customWidth=\"1\"/>\n"
       << "    <col min=\"9\" max=\"13\" width=\"16\" customWidth=\"1\"/>\n"
       << "    <col min=\"14\" max=\"14\" width=\"10\" customWidth=\"1\"/>\n"
       << "  </cols>\n"
       << "  <sheetData>\n";

    // Header row (Row 1, bold style s=1)
    const vector<string> headers = {
        "Image", "Width", "Height", "Kernel", "Runs",
        "Method", "Schedule", "Workers",
        "Mean (ms)", "Median (ms)", "Speedup (Mean)", "Speedup (Median)",
        "Efficiency (%)", "Match"
    };

    ss << "    <row r=\"1\">";
    for (int c = 0; c < static_cast<int>(headers.size()); c++) {
        ss << textCell(1, c, headers[c], 1);
    }
    ss << "</row>\n";

    // Data rows (Rows 2..N)
    for (size_t i = 0; i < rows.size(); i++) {
        const auto& r = rows[i];
        int excelRow = static_cast<int>(i) + 2;

        bool isSummaryRow = (r.width == 0 && r.height == 0);
        int textStyle = isSummaryRow ? 1 : 0;

        ss << "    <row r=\"" << excelRow << "\">";
        ss << textCell(excelRow, 0, r.imagePath, textStyle);
        if (isSummaryRow) {
            ss << textCell(excelRow, 1, "-");
            ss << textCell(excelRow, 2, "-");
        } else {
            ss << intCell(excelRow, 1, r.width);
            ss << intCell(excelRow, 2, r.height);
        }
        ss << textCell(excelRow, 3, r.kernelLabel);
        ss << intCell(excelRow, 4, r.runs);
        ss << textCell(excelRow, 5, r.method, textStyle);
        ss << textCell(excelRow, 6, r.schedule);
        ss << intCell(excelRow, 7, r.workers);
        ss << doubleCell(excelRow, 8, r.meanMs, 3);
        ss << doubleCell(excelRow, 9, r.medianMs, 3);

        if (r.hasReference) {
            ss << doubleCell(excelRow, 10, r.speedupMean, 2);
            ss << doubleCell(excelRow, 11, r.speedupMedian, 2);
            ss << doubleCell(excelRow, 12, r.efficiencyPct, 1);
            ss << textCell(excelRow, 13, r.match ? "yes" : "no");
        } else {
            ss << textCell(excelRow, 10, "-");
            ss << textCell(excelRow, 11, "-");
            ss << textCell(excelRow, 12, "-");
            ss << textCell(excelRow, 13, "-");
        }

        ss << "</row>\n";
    }

    ss << "  </sheetData>\n"
       << "</worksheet>\n";
    return ss.str();
}

}  // namespace

bool exportMetricsToXlsx(const string& filePath, const vector<MetricRow>& rows) {
    const string contentTypes =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
        "<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">\n"
        "  <Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>\n"
        "  <Default Extension=\"xml\" ContentType=\"application/xml\"/>\n"
        "  <Override PartName=\"/xl/workbook.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml\"/>\n"
        "  <Override PartName=\"/xl/worksheets/sheet1.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml\"/>\n"
        "  <Override PartName=\"/xl/styles.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml\"/>\n"
        "</Types>\n";

    const string rootRels =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
        "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\n"
        "  <Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument\" Target=\"xl/workbook.xml\"/>\n"
        "</Relationships>\n";

    const string workbook =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
        "<workbook xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\" "
        "xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\">\n"
        "  <sheets>\n"
        "    <sheet name=\"Metrics\" sheetId=\"1\" r:id=\"rId1\"/>\n"
        "  </sheets>\n"
        "</workbook>\n";

    const string workbookRels =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
        "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\n"
        "  <Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet\" Target=\"worksheets/sheet1.xml\"/>\n"
        "  <Relationship Id=\"rId2\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles\" Target=\"styles.xml\"/>\n"
        "</Relationships>\n";

    const string styles =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
        "<styleSheet xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\">\n"
        "  <fonts count=\"2\">\n"
        "    <font><sz val=\"11\"/><name val=\"Calibri\"/></font>\n"
        "    <font><b/><sz val=\"11\"/><name val=\"Calibri\"/></font>\n"
        "  </fonts>\n"
        "  <fills count=\"2\">\n"
        "    <fill><patternFill patternType=\"none\"/></fill>\n"
        "    <fill><patternFill patternType=\"gray125\"/></fill>\n"
        "  </fills>\n"
        "  <borders count=\"1\">\n"
        "    <border><left/><right/><top/><bottom/><diagonal/></border>\n"
        "  </borders>\n"
        "  <cellStyleXfs count=\"1\">\n"
        "    <xf numFmtId=\"0\" fontId=\"0\" fillId=\"0\" borderId=\"0\"/>\n"
        "  </cellStyleXfs>\n"
        "  <cellXfs count=\"2\">\n"
        "    <xf numFmtId=\"0\" fontId=\"0\" fillId=\"0\" borderId=\"0\" xfId=\"0\"/>\n"
        "    <xf numFmtId=\"0\" fontId=\"1\" fillId=\"0\" borderId=\"0\" xfId=\"0\" applyFont=\"1\"/>\n"
        "  </cellXfs>\n"
        "  <cellStyles count=\"1\">\n"
        "    <cellStyle name=\"Normal\" xfId=\"0\" builtinId=\"0\"/>\n"
        "  </cellStyles>\n"
        "</styleSheet>\n";

    vector<ZipEntry> entries = {
        {"[Content_Types].xml", contentTypes},
        {"_rels/.rels", rootRels},
        {"xl/workbook.xml", workbook},
        {"xl/_rels/workbook.xml.rels", workbookRels},
        {"xl/styles.xml", styles},
        {"xl/worksheets/sheet1.xml", buildSheetXml(rows)}
    };

    return writeZipArchive(filePath, entries);
}
