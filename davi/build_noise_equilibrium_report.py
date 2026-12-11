#!/usr/bin/env python3
"""Build the verified DOCX report for validate_noise_equilibrium.py."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


HERE = Path(__file__).resolve().parent
DATA = HERE / "noise_equilibrium_results"
ASSETS = DATA / "report_assets"
RESULTS = json.loads((DATA / "results.json").read_text())
PRED = json.loads((DATA / "predictions_before_heldout.json").read_text())
PREREG = json.loads((DATA / "preregistration.json").read_text())
OUT = DATA / "Noise_Equilibrium_Validation_Report.docx"

BLUE = "2E74B5"; DARK = "1F4D78"; INK = "20242A"; MUTED = "68717D"
LIGHT = "F2F4F7"; PALE_BLUE = "E8EEF5"; RED = "9B1C1C"; GREEN = "246B45"; GOLD = "7A5A00"


def font(size, bold=False):
    try:
        return ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", size=size)
    except OSError:
        return ImageFont.load_default()


def line_chart(path, title, panels):
    W, H = 1500, 720
    im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im)
    d.text((55, 28), title, fill="#20242A", font=font(30, True))
    colors = ["#2E74B5", "#D05A47", "#246B45", "#8A5AA5", "#C08A24"]
    for pi, panel in enumerate(panels):
        x0 = 70 + pi * 735; y0 = 115; pw = 650; ph = 500
        d.text((x0, 72), panel["title"], fill="#1F4D78", font=font(23, True))
        vals = [v for s in panel["series"] for v in s[1]] + ([panel["truth"]] if panel.get("truth") is not None else [])
        ymin = min(vals); ymax = max(vals)
        pad = max(0.02, (ymax-ymin)*0.12); ymin -= pad; ymax += pad
        d.line((x0, y0, x0, y0+ph), fill="#555", width=2); d.line((x0, y0+ph, x0+pw, y0+ph), fill="#555", width=2)
        for k in range(6):
            yy = y0 + ph - k*ph/5; val = ymin + k*(ymax-ymin)/5
            d.line((x0, yy, x0+pw, yy), fill="#E6E9ED", width=1)
            d.text((x0-62, yy-9), f"{val:.2f}", fill="#555", font=font(15))
        xs = panel["x"]
        for k, xv in enumerate(xs):
            xx = x0 + k*pw/(len(xs)-1)
            d.text((xx-12, y0+ph+13), str(xv), fill="#555", font=font(16))
        for si, (label, ys) in enumerate(panel["series"]):
            pts=[]
            for k,y in enumerate(ys):
                xx=x0+k*pw/(len(xs)-1); yy=y0+ph-(y-ymin)*ph/(ymax-ymin); pts.append((xx,yy))
            d.line(pts, fill=colors[si], width=4)
            for xx,yy in pts: d.ellipse((xx-5,yy-5,xx+5,yy+5), fill=colors[si])
            d.text((x0+12+si*120, y0+ph+60), label, fill=colors[si], font=font(16, True))
        if panel.get("truth") is not None:
            yy=y0+ph-(panel["truth"]-ymin)*ph/(ymax-ymin)
            d.line((x0,yy,x0+pw,yy), fill="#777", width=2)
            d.text((x0+pw-155,yy-23),"exact deep mean",fill="#666",font=font(14))
        d.text((x0+pw/2-20, y0+ph+92), "σ", fill="#333", font=font(18, True))
    im.save(path)


def make_charts():
    ASSETS.mkdir(exist_ok=True)
    sig = [0, .25, .5, 1, 2]
    primary=[]
    for dom,b in [("8-puzzle","4"),("2x2x2","9")]:
        obs=[RESULTS["heldout"][dom][b]["cells"][f"{s:g}|hard-min"]["observed_height"] for s in sig]
        pred=[RESULTS["heldout"][dom][b]["cells"][f"{s:g}|hard-min"]["predicted_height"] for s in sig]
        primary.append({"title":dom,"x":sig,"series":[("held-out",obs),("predicted",pred)],"truth":None})
    line_chart(ASSETS/"primary_zoom.png","Primary hard-min plateau: calibration prediction vs held-out",primary)
    branching=[]
    for dom in ["8-puzzle","2x2x2"]:
        series=[]
        for b in sorted(RESULTS["heldout"][dom], key=int):
            ys=[RESULTS["heldout"][dom][b]["cells"][f"{s:g}|hard-min"]["observed_height"] for s in sig]
            series.append((f"b={b}",ys))
        branching.append({"title":dom,"x":sig,"series":series,"truth":30.5 if dom=="8-puzzle" else 10.5})
    line_chart(ASSETS/"branching.png","Effective branching changes the equilibrium basin",branching)


def set_cell_shading(cell, fill):
    tcPr=cell._tc.get_or_add_tcPr(); shd=tcPr.find(qn("w:shd"))
    if shd is None: shd=OxmlElement("w:shd"); tcPr.append(shd)
    shd.set(qn("w:fill"),fill)


def set_cell_margins(cell, top=80, start=120, bottom=80, end=120):
    tc=cell._tc; tcPr=tc.get_or_add_tcPr(); mar=tcPr.first_child_found_in("w:tcMar")
    if mar is None: mar=OxmlElement("w:tcMar"); tcPr.append(mar)
    for k,v in [("top",top),("start",start),("bottom",bottom),("end",end)]:
        el=mar.find(qn(f"w:{k}"))
        if el is None: el=OxmlElement(f"w:{k}"); mar.append(el)
        el.set(qn("w:w"),str(v)); el.set(qn("w:type"),"dxa")


def set_table_geometry(table, widths):
    table.autofit=False; table.alignment=WD_TABLE_ALIGNMENT.LEFT
    tblPr=table._tbl.tblPr
    tblW=tblPr.find(qn("w:tblW")); tblW.set(qn("w:w"),str(sum(widths))); tblW.set(qn("w:type"),"dxa")
    ind=tblPr.find(qn("w:tblInd"))
    if ind is None: ind=OxmlElement("w:tblInd"); tblPr.append(ind)
    ind.set(qn("w:w"),"120"); ind.set(qn("w:type"),"dxa")
    grid=table._tbl.tblGrid
    for child in list(grid): grid.remove(child)
    for w in widths:
        gc=OxmlElement("w:gridCol"); gc.set(qn("w:w"),str(w)); grid.append(gc)
    for row in table.rows:
        for i,cell in enumerate(row.cells):
            tcW=cell._tc.get_or_add_tcPr().find(qn("w:tcW")); tcW.set(qn("w:w"),str(widths[i])); tcW.set(qn("w:type"),"dxa")
            set_cell_margins(cell); cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER


def style_table(table, header=True, font_size=8.5):
    for ri,row in enumerate(table.rows):
        if ri==0 and header:
            for c in row.cells: set_cell_shading(c,LIGHT)
        for c in row.cells:
            for p in c.paragraphs:
                p.paragraph_format.space_before=Pt(0); p.paragraph_format.space_after=Pt(0); p.paragraph_format.line_spacing=1.05
                for r in p.runs:
                    r.font.name="Calibri"; r.font.size=Pt(font_size); r.bold=(ri==0 and header); r.font.color.rgb=RGBColor.from_string(INK)


def add_table(doc, headers, rows, widths, font_size=8.5):
    t=doc.add_table(rows=1, cols=len(headers)); t.style="Table Grid"
    for i,h in enumerate(headers): t.rows[0].cells[i].text=str(h)
    for row in rows:
        cells=t.add_row().cells
        for i,v in enumerate(row): cells[i].text=str(v)
    set_table_geometry(t,widths); style_table(t,font_size=font_size)
    p=doc.add_paragraph(); p.paragraph_format.space_after=Pt(2)
    return t


def set_run(run, size=11, bold=False, color=INK, italic=False):
    run.font.name="Calibri"; run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"),"Calibri"); run._element.rPr.rFonts.set(qn("w:hAnsi"),"Calibri")
    run.font.size=Pt(size); run.bold=bold; run.italic=italic; run.font.color.rgb=RGBColor.from_string(color)


def add_para(doc, text="", bold_lead=None, italic=False, color=INK, after=6):
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.LEFT; p.paragraph_format.space_before=Pt(0); p.paragraph_format.space_after=Pt(after); p.paragraph_format.line_spacing=1.10
    if bold_lead and text.startswith(bold_lead):
        r=p.add_run(bold_lead); set_run(r,bold=True,color=color); r=p.add_run(text[len(bold_lead):]); set_run(r,color=color,italic=italic)
    else: r=p.add_run(text); set_run(r,color=color,italic=italic)
    return p


def add_heading(doc, text, level=1):
    return doc.add_heading(text, level=level)


def page_number(paragraph):
    paragraph.alignment=WD_ALIGN_PARAGRAPH.RIGHT
    run=paragraph.add_run("Page "); set_run(run,size=9,color=MUTED)
    fld=OxmlElement("w:fldSimple"); fld.set(qn("w:instr"),"PAGE"); paragraph._p.append(fld)


def configure(doc):
    sec=doc.sections[0]; sec.page_width=Inches(8.5); sec.page_height=Inches(11)
    sec.top_margin=sec.bottom_margin=sec.left_margin=sec.right_margin=Inches(1)
    sec.header_distance=sec.footer_distance=Inches(.492)
    styles=doc.styles
    normal=styles["Normal"]; normal.font.name="Calibri"; normal.font.size=Pt(11); normal.font.color.rgb=RGBColor.from_string(INK)
    normal.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.LEFT; normal.paragraph_format.space_before=Pt(0); normal.paragraph_format.space_after=Pt(6); normal.paragraph_format.line_spacing=1.10
    for nm,size,before,after,col in [("Heading 1",16,16,8,BLUE),("Heading 2",13,12,6,BLUE),("Heading 3",12,8,4,DARK)]:
        s=styles[nm]; s.font.name="Calibri"; s.font.size=Pt(size); s.font.bold=True; s.font.color.rgb=RGBColor.from_string(col)
        s.paragraph_format.space_before=Pt(before); s.paragraph_format.space_after=Pt(after); s.paragraph_format.keep_with_next=True
    header=sec.header.paragraphs[0]; header.text="NOISE EQUILIBRIUM VALIDATION  |  EXACT ENUMERABLE DOMAINS"; header.alignment=WD_ALIGN_PARAGRAPH.LEFT
    for r in header.runs: set_run(r,size=8.5,bold=True,color=MUTED)
    page_number(sec.footer.paragraphs[0])


def add_picture(doc, path, caption):
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next=True
    p.add_run().add_picture(str(path), width=Inches(6.10))
    cp=doc.add_paragraph(); cp.alignment=WD_ALIGN_PARAGRAPH.CENTER; cp.paragraph_format.space_before=Pt(2); cp.paragraph_format.space_after=Pt(8)
    r=cp.add_run(caption); set_run(r,size=9,italic=True,color=MUTED)


def primary_rows(dom,b):
    rows=[]
    for s in [0,.25,.5,1,2]:
        c=RESULTS["heldout"][dom][str(b)]["cells"][f"{s:g}|hard-min"]
        lo,hi=c["prediction_interval_95"]
        rows.append([f"{s:g}",f"{c['predicted_height']:.4f}",f"[{lo:.4f}, {hi:.4f}]",f"{c['observed_height']:.4f}","Yes" if c["covered"] else "No","5/5" if all(c["converged"]) else f"{sum(c['converged'])}/5"])
    return rows


def operator_rows(dom,b):
    truth=30.5 if dom=="8-puzzle" else 10.5; rows=[]
    for op in ["hard-min","cross-fitted","ensemble","bias-corrected","soft-min"]:
        for s in [0,2]:
            c=RESULTS["heldout"][dom][str(b)]["cells"][f"{s:g}|{op}"]
            rows.append([op,f"{s:g}",f"{c['observed_height']:.3f}",f"{abs(c['observed_height']-truth):.3f}",f"{sum(c['converged'])}/5"])
    return rows


def build():
    make_charts(); doc=Document(); configure(doc)
    p=doc.add_paragraph(); p.paragraph_format.space_before=Pt(14); p.paragraph_format.space_after=Pt(4)
    r=p.add_run("TECHNICAL FINDINGS"); set_run(r,size=10,bold=True,color=BLUE)
    p=doc.add_paragraph(); p.paragraph_format.space_after=Pt(4)
    r=p.add_run("Noise Equilibrium Under Exact Distances"); set_run(r,size=23,bold=True,color=INK)
    p=doc.add_paragraph(); p.paragraph_format.space_after=Pt(16)
    r=p.add_run("Preregistered 8-puzzle and 2×2×2 cube falsification study"); set_run(r,size=14,color=MUTED)
    for label,value in [("Date","August 9, 2026"),("Protocol","Version 1.4; five seeds per σ; held-out predictions sealed before evaluation"),("Status","Mixed result — 8-puzzle rejected; 2×2×2 not rejected")]:
        add_para(doc,f"{label}: {value}",bold_lead=f"{label}: ",after=2)

    add_heading(doc,"Executive finding",1)
    add_para(doc,"The preregistered theory did not survive both domains. The 8-puzzle failed the monotonicity criterion because its hard-min plateau increased from 1.0177 at σ=1 to 1.0205 at σ=2. The 2×2×2 fixed-corner quotient passed: plateau height decreased at every step from 1.0062 to 1.0014, and all five calibration-derived prediction intervals covered their held-out means.")
    add_para(doc,"The stronger finding is structural. In both domains, high effective branching drove hard-min toward the non-negativity floor near 1, not toward the true deep-shell distance (30.5 for 8-puzzle; 10.5 for 2×2×2). Thus the experiment supports an order-statistic effect of noise and branching, but not a generally accurate or universal plateau-height theory.")
    rows=[["8-puzzle","4","No","5/5","REJECTED"],["2×2×2","9","Yes","5/5","NOT REJECTED"]]
    add_table(doc,["Domain","Primary b","Monotonic","PI coverage","Verdict"],rows,[2100,1200,1500,1700,2860],9.5)

    add_heading(doc,"1. Preregistered design",1)
    add_para(doc,"The protocol was written to preregistration.json before the finalized calibration sweep. Predictions and 95% prediction intervals were then serialized to predictions_before_heldout.json and hash-checked before any held-out parent features were evaluated.")
    add_heading(doc,"Domains and exactness",2)
    rows=[
        ["8-puzzle","181,440","31","Full reverse BFS","0 Bellman violations"],
        ["2×2×2","3,674,160","11","Fixed-DBL U/R/F quotient BFS","0 Bellman violations"],
    ]
    add_table(doc,["Domain","States","Diameter","Enumeration","Exactness check"],rows,[1450,1300,1100,3100,2410],8.8)
    add_para(doc,"The cube quotient uses seven movable corners (7! permutations × 3⁶ orientations). All nine U/R/F quarter-, half-, and inverse-turn transition tables passed inverse identities. Every non-goal state in both complete tables had a child at d*−1.")
    add_heading(doc,"Training and measured child errors",2)
    add_para(doc,"Two independently initialized MLP regressors (input → 64 ReLU → 32 ReLU → scalar) were trained for 10 epochs on exact distances: 50,000 8-puzzle states and 70,000 cube states. Calibration and held-out parent sets were disjoint and distance-stratified.")
    erows=[]
    for dom,b in [("8-puzzle","4"),("2x2x2","9")]:
        e=RESULTS["heldout"][dom][b]["errors"]
        erows.append([dom.replace("2x2x2","2×2×2"),f"{e['n_parents']:,}",f"{e['true_child_variation_sd']:.3f}",f"{e['prediction_error_A_mean']:.3f}",f"{e['prediction_error_A_sd']:.3f}",f"{e['cross_model_error_correlation']:.3f}"])
    add_table(doc,["Domain","Parents","SD true Δd*","Mean e","SD e","Corr(eA,eB)"],erows,[1400,1300,1550,1250,1250,2610],8.8)
    add_para(doc,"True child-distance variation and model error were retained separately in every joint child vector. The two cube models were almost perfectly correlated (0.998), so cross-fitting did not create genuinely independent errors; this is an empirical limitation, not an assumption hidden by aggregation.")

    add_heading(doc,"Backup operators and matched compute",2)
    add_para(doc,"Every child was allocated two model predictions and two independent zero-mean Gaussian draws. Hard-min and normalized soft-min intentionally ignored the second allocation; cross-fitted selected with A and evaluated with B; ensemble minimized the A/B average; bias-corrected added a calibration-estimated depth correction. This matches forward-pass budget, though it does not make information use identical.")
    add_para(doc,"For each cell, a distance-shell projected Bellman iteration used 0.5 damping, a 10⁻⁴ tolerance, and a 1,000-iteration cap. Noisy child estimates were clamped at zero, matching the training pipeline. The plateau endpoint was the mean converged value of the two deepest parent shells.")

    add_heading(doc,"2. Primary held-out results",1)
    add_picture(doc,ASSETS/"primary_zoom.png","Figure 1. Calibration predictions were sealed before held-out evaluation. Axes are zoomed to expose the monotonicity reversal in the 8-puzzle.")
    add_heading(doc,"8-puzzle — primary branching b=4",2)
    add_table(doc,["σ","Predicted","95% PI","Held-out","Covered","Converged"],primary_rows("8-puzzle",4),[800,1450,2600,1400,1300,1810],8.2)
    add_para(doc,"Falsification result: REJECTED. Interval coverage was complete, but the σ=1→2 increase violated the preregistered monotonicity rule. The reversal is small (0.0028) yet no tolerance or post-hoc exemption was preregistered.")
    add_heading(doc,"2×2×2 — primary branching b=9",2)
    add_table(doc,["σ","Predicted","95% PI","Held-out","Covered","Converged"],primary_rows("2x2x2",9),[800,1450,2600,1400,1300,1810],8.2)
    add_para(doc,"Falsification result: NOT REJECTED. All adjacent steps were non-increasing, all five observed means were covered, and all 25 seed-level equilibria converged. This is evidence consistent with the theory in this quotient, not proof of universality.")

    add_heading(doc,"3. Branching-factor intervention",1)
    add_picture(doc,ASSETS/"branching.png","Figure 2. Held-out hard-min equilibria across a fixed parent distribution. Horizontal reference labels identify the exact top-two-shell mean; some low-branch cube cells exceed the plotted reference substantially.")
    rows=[]
    for dom in ["8-puzzle","2x2x2"]:
        for b in sorted(RESULTS["heldout"][dom],key=int):
            vals=[]
            for s in [0,1,2]: vals.append(RESULTS["heldout"][dom][b]["cells"][f"{s:g}|hard-min"]["observed_height"])
            rows.append([dom.replace("2x2x2","2×2×2"),b,*[f"{v:.3f}" for v in vals]])
    add_table(doc,["Domain","b","σ=0","σ=1","σ=2"],rows,[1900,900,1800,1800,2960],9)
    add_para(doc,"Branching is not a small correction. At σ=2, the cube moves from 36.958 at b=2 to 1.001 at b=9. On the 8-puzzle, b=2 rises with noise while b=4 initially falls. This reveals multiple projected-equilibrium basins; a single variance-only plateau law is insufficient without modeling branching and the support clamp.")
    add_para(doc,"For 8-puzzle states with fewer than four legal moves, higher b uses repeated legal child candidates with independent estimator noise. This is deliberate: it changes the number of order-statistic competitors while leaving the parent-state distribution fixed. Cube branching levels use distinct U/R/F actions.")

    add_heading(doc,"4. Operator comparison",1)
    add_para(doc,"The exact deep-shell references are 30.5 for 8-puzzle and 10.5 for the cube. Absolute error below is therefore accuracy relative to d*, not merely agreement with a noisy prediction.")
    add_heading(doc,"8-puzzle at b=4",2)
    add_table(doc,["Operator","σ","Plateau","|plateau−d*|","Converged"],operator_rows("8-puzzle",4),[2500,800,1600,2400,2060],9)
    add_heading(doc,"2×2×2 at b=9",2)
    add_table(doc,["Operator","σ","Plateau","|plateau−d*|","Converged"],operator_rows("2x2x2",9),[2500,800,1600,2400,2060],9)
    add_para(doc,"Hard-min and ensemble were the most numerically stable at maximum branching, but both collapsed near the floor. Cross-fitting became non-contractive as noise rose (0/5 cube seeds converged at σ=2). Bias correction often moved values much closer to d*, especially on the cube, but convergence was poor in several cube cells. Soft-min generally raised the plateau and was stable on the 8-puzzle; it did not reliably recover exact distance.")
    add_para(doc,"No operator dominates on all three desiderata—accuracy, stability, and monotonicity. The matched-compute comparison therefore argues against treating cross-fitting or ensembling as automatic cures for min-backup bias.")

    add_heading(doc,"5. Interpretation and limitations",1)
    add_heading(doc,"What is supported",2)
    add_para(doc,"Measured joint child errors predict held-out hard-min plateaus well: all 10 primary domain×σ intervals covered. Increasing the number of competing child estimates strongly amplifies the minimum’s order-statistic effect. The cube’s primary monotonic response is consistent with the proposed noise-equilibrium mechanism.")
    add_heading(doc,"What is falsified or unresolved",2)
    add_para(doc,"Strict monotonicity is not universal: the 8-puzzle fails it. Plateau height is also not determined by noise variance alone; branching, correlated model error, child-distance structure, non-negativity, and projected dynamics materially change the basin. The near-floor equilibria are numerically real under this pipeline but are not accurate heuristics.")
    add_para(doc,"The study uses a distance-shell projection rather than retraining a high-capacity network to equilibrium for every cell. That choice makes the joint error decomposition and sealed predictions tractable, but it can create shell-level cycles and phase transitions not identical to state-level neural training. The 2×2×2 result is for the standard fixed-corner quotient with U/R/F generators, not all 88 million fixed-frame positions.")
    add_para(doc,"The prediction intervals are empirical calibration-to-held-out intervals with five noise seeds. They test transport across disjoint state sets; they are not asymptotic guarantees. Finally, two independently initialized cube models still had 0.998 error correlation, limiting the intended independence of cross-fitting and ensembling.")

    add_heading(doc,"6. Conclusion",1)
    add_para(doc,"Overall verdict: the broad noise-equilibrium theory is not validated across both enumerable domains. The cube arm survives its preregistered falsification test, but the 8-puzzle arm rejects strict monotonicity. The strongest reproducible claim is narrower: measured joint errors plus branching predict hard-min order-statistic behavior, while plateau height and operator stability require an explicit dynamical model.")
    add_para(doc,"Recommended next test: repeat the sealed protocol with state-level fitted value iteration, decorrelated model folds trained on disjoint trajectories, and an operator-specific contraction diagnostic. Preserve the exact-distance tables and the same σ/seed ladder so deviations can be attributed to function approximation rather than domain sampling.")

    add_heading(doc,"Appendix A. Reproducibility record",1)
    rows=[
        ["Experiment script","validate_noise_equilibrium.py"],
        ["Final protocol","noise_equilibrium_results/preregistration.json (v1.4)"],
        ["Pre-held-out predictions","noise_equilibrium_results/predictions_before_heldout.json"],
        ["Held-out results","noise_equilibrium_results/results.json"],
        ["Prediction artifact SHA-256",RESULTS["prediction_artifact_sha256"]],
        ["Invalid pilot","pilot_invalid_unclamped/ retained; omitted max(h,0), drifted negative, and was declared invalid"],
    ]
    add_table(doc,["Item","Record"],rows,[2200,7160],8.2)
    add_para(doc,"Protocol evolution was limited to pre-seal implementation diagnostics: v1.0 exposed a missing child-depth array bound; v1.1 restored the pipeline’s non-negativity clamp after the unclamped pilot drifted negative; v1.2 adjusted numerical tolerance pre-seal; v1.3 extended the cap; v1.4 recorded non-convergence as an outcome. The final v1.4 predictions were sealed before held-out evaluation.",italic=True,color=MUTED)

    doc.core_properties.title="Noise Equilibrium Under Exact Distances"
    doc.core_properties.subject="Preregistered 8-puzzle and 2x2x2 validation study"
    doc.core_properties.author="Codex experimental analysis"
    doc.save(OUT)
    print(OUT)


if __name__ == "__main__": build()
