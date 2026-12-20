"""Report generators for PDF, Excel, LaTeX and self-contained HTML."""
from .excel import write_excel_report
from .html import write_html_report
from .latex import latex_escape, write_latex_report
from .pdf import write_pdf_report
from .tables import format_cell, nominal_summary

__all__ = [
    "format_cell",
    "latex_escape",
    "nominal_summary",
    "write_excel_report",
    "write_html_report",
    "write_latex_report",
    "write_pdf_report",
]
