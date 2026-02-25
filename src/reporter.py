from fpdf import FPDF
from datetime import datetime
from src.utils.logger import get_logger, handle_errors
import os

logger = get_logger("reporter")

class ReportGenerator:
    @handle_errors
    def generate_weekly_report(self, app_name: str, metrics: dict, topics: list, critical_issues: list, swot: str = None, roadmap: str = None, chart_path: str = None, output_path: str = "report.pdf"):
        """Generate a professional enterprise-grade PDF report."""
        logger.info(f"Generating PDF report for {app_name}...")
        pdf = FPDF()
        pdf.add_page()
        
        def sanitize_text(text):
            if not isinstance(text, str): text = str(text)
            return text.encode('ascii', 'ignore').decode('ascii')
        
        # --- HEADER ---
        pdf.set_fill_color(15, 23, 42)
        pdf.rect(0, 0, 210, 50, 'F')
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Helvetica", 'B', 26)
        pdf.set_y(15)
        pdf.cell(0, 15, txt="EXECUTIVE FEEDBACK INTELLIGENCE", ln=True, align='C')
        pdf.set_font("Helvetica", '', 12)
        pdf.cell(0, 10, txt=f"Enterprise Analysis: {app_name} | {datetime.now().strftime('%Y-%m-%d')}", ln=True, align='C')
        
        # --- HEALTH SNAPSHOT ---
        pdf.set_y(60)
        pdf.set_text_color(56, 189, 248)
        pdf.set_font("Helvetica", 'B', 16)
        pdf.cell(0, 10, txt="Performance Snapshot", ln=True)
        pdf.set_draw_color(56, 189, 248)
        pdf.line(10, pdf.get_y(), 60, pdf.get_y())
        pdf.ln(5)
        
        pdf.set_text_color(0, 0, 0)
        pdf.set_font("Helvetica", 'B', 10)
        col_w = 45
        for key in metrics.keys(): pdf.cell(col_w, 10, txt=sanitize_text(key), border=1, align='C')
        pdf.ln()
        pdf.set_font("Helvetica", '', 10)
        for val in metrics.values(): pdf.cell(col_w, 12, txt=sanitize_text(str(val)), border=1, align='C')
        pdf.ln(15)
        
        # --- VISUALIZATION ---
        if chart_path and os.path.exists(chart_path):
            pdf.image(chart_path, x=30, w=150)
            pdf.ln(10)
            
        # --- SWOT ANALYSIS ---
        if swot:
            pdf.add_page()
            pdf.set_font("Helvetica", 'B', 16)
            pdf.set_text_color(129, 140, 248)
            pdf.cell(0, 10, txt="Strategic SWOT Analysis", ln=True)
            pdf.set_text_color(0, 0, 0)
            pdf.set_font("Helvetica", '', 10)
            pdf.multi_cell(0, 6, txt=sanitize_text(swot))
            pdf.ln(10)
            
        # --- STRATEGIC ROADMAP ---
        if roadmap:
            pdf.add_page()
            pdf.set_font("Helvetica", 'B', 16)
            pdf.set_text_color(16, 185, 129)
            pdf.cell(0, 10, txt="Product Action Roadmap", ln=True)
            pdf.set_text_color(0, 0, 0)
            pdf.set_font("Helvetica", '', 9)
            pdf.multi_cell(0, 6, txt=sanitize_text(roadmap))
            
        # --- CRITICAL ISSUES ---
        pdf.add_page()
        pdf.set_font("Helvetica", 'B', 16)
        pdf.set_text_color(239, 85, 59)
        pdf.cell(0, 10, txt="Prioritized Action Items", ln=True)
        pdf.set_text_color(0, 0, 0)
        for _, issue in critical_issues.iterrows():
            pdf.set_fill_color(249, 250, 251)
            pdf.rect(10, pdf.get_y(), 190, 20, 'F')
            pdf.set_font("Helvetica", 'B', 9)
            pdf.cell(0, 6, txt=f"[{issue.get('cluster', 'General')}] Severity: {round(issue.get('sentiment_confidence', 0)*100, 1)}%", ln=True)
            pdf.set_font("Helvetica", '', 9)
            pdf.multi_cell(0, 5, txt=sanitize_text(issue['content'][:200]))
            pdf.ln(4)
            
        pdf.output(output_path)
        return output_path
