"""
Multilingual PDF report generator built strictly from saved database records.
Uses HTML-to-PDF via Chromium/Edge (HarfBuzz complex-script shaping with local
Noto Sans Tamil TTF fonts) for accurate Tamil conjunct/vowel rendering, with a
ReportLab fallback if no headless Chromium binary is available.
"""

import base64
from datetime import datetime
from html import escape
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from preprocessing.image_preprocessing import translate_quality_notes
from utils.i18n import (
    class_desc,
    class_label,
    format_date_localized,
    normalize_class_code,
    t,
)


def _find_chromium_binary() -> str | None:
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        shutil.which("msedge"),
        shutil.which("chrome"),
        shutil.which("google-chrome"),
        shutil.which("chromium"),
    ]
    for cand in candidates:
        if cand and Path(cand).exists():
            return str(cand)
    return None


def _img_to_data_uri(img_path: Path | None) -> str | None:
    if img_path is None or not img_path.exists():
        return None
    ext = img_path.suffix.lower().lstrip(".") or "png"
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else "image/png"
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _build_report_context(
    base_dir: Path,
    patient: dict[str, Any],
    mri: dict[str, Any],
    prediction: dict[str, Any] | None,
    segmentation: dict[str, Any] | None,
    disclaimer_text: str | None,
    lang: str,
) -> dict[str, Any]:
    disclaimer = disclaimer_text or t("app.disclaimer", lang=lang)
    now_str = format_date_localized(datetime.now(), lang=lang)

    gender_key = f"patients.gender_{(patient.get('gender') or 'other').lower()}"
    gender_disp = t(gender_key, lang=lang)
    quality_disp = f"{t('quality.status_' + mri['quality_status'], lang=lang)} — {translate_quality_notes(mri.get('quality_notes'), lang=lang)}"

    pred_summary: dict[str, Any] = {"has_prediction": bool(prediction)}
    if prediction:
        code = normalize_class_code(prediction["predicted_class"])
        probs = prediction.get("probabilities_json")
        if isinstance(probs, str):
            probs = json.loads(probs)
        prob_parts = []
        for k, v in (probs or {}).items():
            prob_parts.append(f"{class_label(k, lang=lang)}: {float(v) * 100:.2f}%")

        raw_xai = prediction.get("explainability_method") or "Grad-CAM"
        xai_disp = (
            t("xai.attention_rollout", lang=lang)
            if "attention" in raw_xai.lower()
            else t("xai.gradcam", lang=lang)
        )
        conf_pct = f"{float(prediction['confidence']) * 100:.2f}"
        pred_summary.update(
            {
                "class_code": code,
                "class_name": class_label(code, lang=lang),
                "class_desc": class_desc(code, lang=lang),
                "confidence_pct": conf_pct,
                "model_name": str(prediction["model_name"]).upper(),
                "probs_text": " | ".join(prob_parts) if prob_parts else t("common.na", lang=lang),
                "xai_method": xai_disp,
            }
        )

    seg_summary: dict[str, Any] = {"has_seg": bool(segmentation)}
    if segmentation:
        if segmentation.get("has_valid_mask"):
            seg_status = t(
                "seg.valid_msg",
                lang=lang,
                pixels=segmentation["tumor_area_pixels"],
                pct=f"{float(segmentation['tumor_area_percent']):.2f}",
            )
            seg_area = t(
                "seg.area_label",
                lang=lang,
                pixels=segmentation["tumor_area_pixels"],
                pct=f"{float(segmentation['tumor_area_percent']):.2f}",
            )
        else:
            seg_status = t("seg.no_valid_mask", lang=lang)
            seg_area = f"0 px ({t('common.na', lang=lang)})"
        seg_summary.update({"status": seg_status, "area": seg_area})

    raw_path = base_dir / mri["file_path"]
    prep_path = base_dir / mri["preprocessed_path"] if mri.get("preprocessed_path") else None
    grad_path = (
        base_dir / prediction["gradcam_path"]
        if prediction and prediction.get("gradcam_path")
        else None
    )
    seg_overlay_path = (
        base_dir / segmentation["overlay_path"]
        if segmentation and segmentation.get("overlay_path")
        else None
    )

    return {
        "lang": lang,
        "disclaimer": disclaimer,
        "now_str": now_str,
        "patient": patient,
        "gender_disp": gender_disp,
        "scan_date_disp": format_date_localized(mri.get("scan_date"), lang=lang),
        "quality_disp": quality_disp,
        "pred": pred_summary,
        "seg": seg_summary,
        "paths": {
            "raw": raw_path,
            "prep": prep_path,
            "gradcam": grad_path,
            "overlay": seg_overlay_path,
        },
    }


def _render_html_pdf_chromium(
    chromium_bin: str,
    output_pdf_path: Path,
    base_dir: Path,
    ctx: dict[str, Any],
) -> None:
    lang = ctx["lang"]
    font_reg = (base_dir / "static" / "fonts" / "NotoSansTamil-Regular.ttf").resolve().as_uri()
    font_bold = (base_dir / "static" / "fonts" / "NotoSansTamil-Bold.ttf").resolve().as_uri()

    p = ctx["patient"]
    pr = ctx["pred"]
    sg = ctx["seg"]

    def _img_cell(path_obj: Path | None, label: str) -> str:
        uri = _img_to_data_uri(path_obj)
        inner = (
            f'<img src="{uri}" alt="{escape(label)}"/>'
            if uri
            else f'<div class="na">{escape(t("pdf.img_unavailable", lang=lang))}</div>'
        )
        return f'<div class="img-card"><div class="img-cap">{escape(label)}</div>{inner}</div>'

    if pr["has_prediction"]:
        pred_rows_html = f"""
        <tr><th>{escape(t("pdf.lbl_model_used", lang=lang))}</th><td>{escape(pr["model_name"])}</td></tr>
        <tr><th>{escape(t("pdf.lbl_predicted_class", lang=lang))}</th><td><strong>{escape(pr["class_name"])}</strong></td></tr>
        <tr><th>{escape(t("pdf.lbl_confidence", lang=lang))}</th><td>{escape(pr["confidence_pct"])}%</td></tr>
        <tr><th>{escape(t("pdf.lbl_probs", lang=lang))}</th><td>{escape(pr["probs_text"])}</td></tr>
        <tr><th>{escape(t("pdf.lbl_xai", lang=lang))}</th><td>{escape(pr["xai_method"])}</td></tr>
        <tr><th>{escape(t("pdf.lbl_quality", lang=lang))}</th><td>{escape(ctx["quality_disp"])}</td></tr>
        """
        explain_html = f"""
        <h2>{escape(t("pdf.sec_explain", lang=lang))}</h2>
        <div class="explain-box">
          <p><strong>{escape(t("result.explain_what_means", lang=lang))}</strong> {escape(pr["class_desc"])}</p>
          <p>{escape(t("result.explain_confidence", lang=lang, conf=pr["confidence_pct"]))}</p>
          <p>{escape(t("result.explain_visuals", lang=lang, method=pr["xai_method"]))}</p>
          <p class="consult">{escape(t("result.explain_consult", lang=lang))}</p>
        </div>
        """
        xai_label = pr["xai_method"]
    else:
        pred_rows_html = f"""
        <tr><th>{escape(t("pdf.lbl_status", lang=lang))}</th><td>{escape(t("pdf.no_classification", lang=lang))}</td></tr>
        <tr><th>{escape(t("pdf.lbl_quality", lang=lang))}</th><td>{escape(ctx["quality_disp"])}</td></tr>
        """
        explain_html = ""
        xai_label = t("xai.gradcam", lang=lang)

    if sg["has_seg"]:
        seg_rows_html = f"""
        <tr><th>{escape(t("pdf.lbl_status", lang=lang))}</th><td>{escape(sg["status"])}</td></tr>
        <tr><th>{escape(t("pdf.lbl_area", lang=lang))}</th><td>{escape(sg["area"])}</td></tr>
        """
    else:
        seg_rows_html = f'<tr><th>{escape(t("pdf.lbl_status", lang=lang))}</th><td>{escape(t("pdf.no_segmentation", lang=lang))}</td></tr>'

    html_doc = f"""<!DOCTYPE html>
<html lang="{escape(lang)}">
<head>
<meta charset="utf-8">
<style>
@font-face {{
  font-family: 'Noto Sans Tamil';
  src: url('{font_reg}');
  font-weight: 400;
}}
@font-face {{
  font-family: 'Noto Sans Tamil';
  src: url('{font_bold}');
  font-weight: 700;
}}
@page {{
  size: A4;
  margin: 14mm 15mm;
}}
body {{
  font-family: 'Noto Sans Tamil', 'Segoe UI', Arial, sans-serif;
  color: #162436;
  font-size: 11px;
  line-height: 1.45;
  margin: 0;
}}
h1 {{
  color: #0b2545;
  font-size: 17px;
  margin: 0 0 4px 0;
}}
.meta {{
  color: #5d7087;
  font-size: 10px;
  margin-bottom: 10px;
}}
.disclaimer {{
  background: #eef5ff;
  border: 1px solid #b6d4fe;
  border-left: 4px solid #1a6dff;
  color: #084298;
  padding: 8px 10px;
  border-radius: 6px;
  font-size: 10px;
  margin: 8px 0 12px 0;
}}
h2 {{
  color: #134074;
  font-size: 13px;
  border-bottom: 1px solid #dce6f2;
  padding-bottom: 3px;
  margin: 12px 0 6px 0;
}}
table {{
  width: 100%;
  border-collapse: collapse;
  margin-bottom: 8px;
}}
th, td {{
  border: 1px solid #d5e1f0;
  padding: 5px 7px;
  text-align: left;
  vertical-align: top;
}}
th {{
  background: #f1f6fd;
  width: 26%;
  font-weight: 700;
  color: #0b2545;
}}
.img-grid {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 8px;
  margin-top: 6px;
}}
.img-card {{
  border: 1px solid #d5e1f0;
  border-radius: 6px;
  padding: 6px;
  text-align: center;
  background: #fafcff;
}}
.img-cap {{
  font-weight: 700;
  font-size: 10px;
  color: #134074;
  margin-bottom: 4px;
}}
.img-card img {{
  max-height: 145px;
  max-width: 100%;
  border-radius: 4px;
}}
.na {{
  color: #6c757d;
  font-style: italic;
  padding: 36px 0;
}}
.explain-box {{
  background: #f8fbff;
  border: 1px solid #d5e1f0;
  border-radius: 6px;
  padding: 8px 10px;
  break-inside: avoid;
}}
.explain-box p {{
  margin: 4px 0;
}}
.consult {{
  font-weight: 700;
  color: #0b2545;
}}
</style>
</head>
<body>
  <h1>{escape(t("pdf.title", lang=lang))}</h1>
  <div class="meta">{escape(t("pdf.generated", lang=lang))} {escape(ctx["now_str"])}</div>
  <div class="disclaimer">{escape(ctx["disclaimer"])}</div>

  <h2>{escape(t("pdf.sec_patient", lang=lang))}</h2>
  <table>
    <tr>
      <th>{escape(t("pdf.lbl_patient_id", lang=lang))}</th><td>{escape(str(p["patient_id"]))}</td>
      <th>{escape(t("pdf.lbl_full_name", lang=lang))}</th><td>{escape(str(p["full_name"]))}</td>
    </tr>
    <tr>
      <th>{escape(t("pdf.lbl_age_gender", lang=lang))}</th><td>{escape(str(p["age"]))} / {escape(ctx["gender_disp"])}</td>
      <th>{escape(t("pdf.lbl_contact", lang=lang))}</th><td>{escape(str(p.get("phone") or t("common.na", lang=lang)))}</td>
    </tr>
    <tr>
      <th>{escape(t("pdf.lbl_notes", lang=lang))}</th><td>{escape(str(p.get("clinical_notes") or t("common.none_recorded", lang=lang)))}</td>
      <th>{escape(t("pdf.lbl_scan_date", lang=lang))}</th><td>{escape(ctx["scan_date_disp"])}</td>
    </tr>
  </table>

  <h2>{escape(t("pdf.sec_classification", lang=lang))}</h2>
  <table>{pred_rows_html}</table>

  <h2>{escape(t("pdf.sec_segmentation", lang=lang))}</h2>
  <table>{seg_rows_html}</table>

  <h2>{escape(t("pdf.sec_visuals", lang=lang))}</h2>
  <div class="img-grid">
    {_img_cell(ctx["paths"]["raw"], t("pdf.img_orig", lang=lang))}
    {_img_cell(ctx["paths"]["prep"], t("pdf.img_prep", lang=lang))}
    {_img_cell(ctx["paths"]["gradcam"], xai_label)}
    {_img_cell(ctx["paths"]["overlay"], t("pdf.img_overlay", lang=lang))}
  </div>

  {explain_html}

  <div class="disclaimer">{escape(ctx["disclaimer"])}</div>
</body>
</html>"""

    with tempfile.TemporaryDirectory() as tmpdir:
        html_path = Path(tmpdir) / "report.html"
        html_path.write_text(html_doc, encoding="utf-8")
        cmd = [
            chromium_bin,
            "--headless",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={output_pdf_path}",
            html_path.as_uri(),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=45)


def _safe_rl_image(img_path: Path | None, max_w: float = 7.2 * cm, max_h: float = 5.4 * cm):
    if img_path is None or not img_path.exists():
        return Paragraph("<i>Image unavailable</i>", getSampleStyleSheet()["Normal"])
    return RLImage(str(img_path), width=max_w, height=max_h, kind="proportional")


def _render_reportlab_fallback(output_pdf_path: Path, ctx: dict[str, Any]) -> None:
    lang = ctx["lang"]
    p = ctx["patient"]
    pr = ctx["pred"]
    sg = ctx["seg"]

    doc = SimpleDocTemplate(
        str(output_pdf_path),
        pagesize=A4,
        rightMargin=1.8 * cm,
        leftMargin=1.8 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.6 * cm,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "MedTitle", parent=styles["Heading1"], fontSize=16, textColor=colors.HexColor("#0a3d91"), spaceAfter=6
    )
    section_style = ParagraphStyle(
        "MedSection", parent=styles["Heading2"], fontSize=12, textColor=colors.HexColor("#0b5ed7"), spaceBefore=10, spaceAfter=6
    )
    disclaimer_style = ParagraphStyle(
        "Disclaimer",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#084298"),
        backColor=colors.HexColor("#eef5ff"),
        borderColor=colors.HexColor("#b6d4fe"),
        borderWidth=1,
        borderPadding=8,
        leading=12,
    )

    elements: list[Any] = [
        Paragraph(t("pdf.title", lang=lang), title_style),
        Paragraph(f"{t('pdf.generated', lang=lang)} {ctx['now_str']}", styles["Normal"]),
        Spacer(1, 8),
        Paragraph(ctx["disclaimer"], disclaimer_style),
        Spacer(1, 10),
    ]

    elements.append(Paragraph(t("pdf.sec_patient", lang=lang), section_style))
    patient_table = Table(
        [
            [t("pdf.lbl_patient_id", lang=lang), str(p["patient_id"]), t("pdf.lbl_full_name", lang=lang), str(p["full_name"])],
            [t("pdf.lbl_age_gender", lang=lang), f"{p['age']} / {ctx['gender_disp']}", t("pdf.lbl_contact", lang=lang), str(p.get("phone") or t("common.na", lang=lang))],
            [t("pdf.lbl_notes", lang=lang), str(p.get("clinical_notes") or t("common.none_recorded", lang=lang)), t("pdf.lbl_scan_date", lang=lang), ctx["scan_date_disp"]],
        ],
        colWidths=[3.0 * cm, 5.5 * cm, 3.0 * cm, 5.5 * cm],
    )
    patient_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eef5ff")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#eef5ff")),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c5d6ec")),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    elements.append(patient_table)

    elements.append(Paragraph(t("pdf.sec_classification", lang=lang), section_style))
    if pr["has_prediction"]:
        pred_rows = [
            [t("pdf.lbl_model_used", lang=lang), pr["model_name"]],
            [t("pdf.lbl_predicted_class", lang=lang), pr["class_name"]],
            [t("pdf.lbl_confidence", lang=lang), f"{pr['confidence_pct']}%"],
            [t("pdf.lbl_probs", lang=lang), pr["probs_text"]],
            [t("pdf.lbl_xai", lang=lang), pr["xai_method"]],
            [t("pdf.lbl_quality", lang=lang), ctx["quality_disp"]],
        ]
    else:
        pred_rows = [
            [t("pdf.lbl_status", lang=lang), t("pdf.no_classification", lang=lang)],
            [t("pdf.lbl_quality", lang=lang), ctx["quality_disp"]],
        ]
    pred_table = Table(pred_rows, colWidths=[4.5 * cm, 12.5 * cm])
    pred_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eef5ff")),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c5d6ec")),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    elements.append(pred_table)

    elements.append(Paragraph(t("pdf.sec_segmentation", lang=lang), section_style))
    if sg["has_seg"]:
        seg_rows = [[t("pdf.lbl_status", lang=lang), sg["status"]], [t("pdf.lbl_area", lang=lang), sg["area"]]]
    else:
        seg_rows = [[t("pdf.lbl_status", lang=lang), t("pdf.no_segmentation", lang=lang)]]
    seg_table = Table(seg_rows, colWidths=[4.5 * cm, 12.5 * cm])
    seg_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eef5ff")),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c5d6ec")),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    elements.append(seg_table)

    elements.append(Paragraph(t("pdf.sec_visuals", lang=lang), section_style))
    img_grid = Table(
        [
            [t("pdf.img_orig", lang=lang), t("pdf.img_prep", lang=lang)],
            [_safe_rl_image(ctx["paths"]["raw"]), _safe_rl_image(ctx["paths"]["prep"])],
            [pr.get("xai_method", t("xai.gradcam", lang=lang)), t("pdf.img_overlay", lang=lang)],
            [_safe_rl_image(ctx["paths"]["gradcam"]), _safe_rl_image(ctx["paths"]["overlay"])],
        ],
        colWidths=[8.5 * cm, 8.5 * cm],
    )
    img_grid.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef5ff")),
                ("BACKGROUND", (0, 2), (-1, 2), colors.HexColor("#eef5ff")),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c5d6ec")),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(img_grid)
    elements.append(Spacer(1, 10))
    elements.append(Paragraph(ctx["disclaimer"], disclaimer_style))
    doc.build(elements)


def generate_patient_pdf_report(
    output_pdf_path: Path,
    base_dir: Path,
    patient: dict[str, Any],
    mri: dict[str, Any],
    prediction: dict[str, Any] | None,
    segmentation: dict[str, Any] | None,
    disclaimer_text: str | None = None,
    lang: str = "en",
) -> Path:
    """
    Create a structured multilingual research PDF report from persisted DB rows.
    Uses Chromium/Edge HTML-to-PDF (for full Tamil complex-script shaping with Noto Sans Tamil)
    when available, falling back to ReportLab otherwise.
    """
    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    ctx = _build_report_context(
        base_dir=base_dir,
        patient=patient,
        mri=mri,
        prediction=prediction,
        segmentation=segmentation,
        disclaimer_text=disclaimer_text,
        lang=lang,
    )

    chromium = _find_chromium_binary()
    if chromium:
        try:
            _render_html_pdf_chromium(chromium, output_pdf_path, base_dir, ctx)
            return output_pdf_path
        except Exception:
            if lang == "en":
                _render_reportlab_fallback(output_pdf_path, ctx)
                return output_pdf_path
            raise

    _render_reportlab_fallback(output_pdf_path, ctx)
    return output_pdf_path
