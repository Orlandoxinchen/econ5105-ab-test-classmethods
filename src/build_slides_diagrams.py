"""Academic-style deck without equations: slides/AB_Test_Presentation_Tables.pptx (tables, figures and schematic diagrams).
Times New Roman only (present in WPS, PowerPoint and Keynote), equations as LaTeX-rendered PNGs (slides/eq/),
plain booktabs-style tables, one navy accent. Run after the notebook and src/build_equations.py."""
import json, pathlib
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn
from lxml import etree

ROOT = pathlib.Path(__file__).resolve().parent.parent
N = json.loads((ROOT / "results" / "numbers.json").read_text())
FIG, EQ = ROOT / "figures", ROOT / "slides" / "eq"
def nb(k): return N[k].replace("$", "").replace("\\times10^{", "×10^").replace("}", "")

INK = RGBColor(0x11, 0x11, 0x11)
GREY = RGBColor(0x59, 0x59, 0x59)
NAVY = RGBColor(0x1F, 0x3A, 0x5F)
RULE = RGBColor(0xB0, 0xB0, 0xB0)
FONT = "Times New Roman"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
W, H = prs.slide_width, prs.slide_height
BLANK = prs.slide_layouts[6]
MX = Inches(0.75)
TOTAL = 14
SHORT = "Xinchen Leng · Does Advertising Raise Conversion?"

def tb(slide, x, y, w, h, paras, size=20, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=6):
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Emu(0)
    for i, p in enumerate(paras):
        text, o = (p, {}) if isinstance(p, str) else p
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = o.get("align", align); para.space_after = Pt(o.get("space", spacing))
        runs = text if isinstance(text, list) else [text]
        if o.get("bullet"):
            runs = ["•  "] + runs
        for r in runs:
            rt, ro = (r, {}) if isinstance(r, str) else r
            run = para.add_run(); run.text = rt
            f = run.font; f.name = FONT; f.size = Pt(ro.get("size", o.get("size", size)))
            f.bold = ro.get("bold", o.get("bold", bold)); f.italic = ro.get("italic", o.get("italic", False))
            f.color.rgb = ro.get("color", o.get("color", color))
            rPr = run._r.get_or_add_rPr()          # set East-Asian font too, so WPS does not substitute
            for tag in ("a:ea", "a:cs"):
                el = rPr.find(qn(tag))
                if el is None:
                    el = etree.SubElement(rPr, qn(tag))
                el.set("typeface", FONT)
    return box

def _nostyle(shape):
    st_ = shape._element.find(qn("p:style"))
    if st_ is not None:
        shape._element.remove(st_)

def rule(slide, y, x0=MX, x1=None, color=RULE, weight=0.75):
    x1 = x1 or (W - MX)
    r = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x0, y, x1 - x0, Pt(weight))
    r.fill.solid(); r.fill.fore_color.rgb = color; r.line.fill.background(); _nostyle(r)

def footer(s, number):
    rule(s, H - Inches(0.55), weight=0.5)
    tb(s, MX, H - Inches(0.45), Inches(6), Inches(0.3), [SHORT], size=12, color=GREY)
    tb(s, Inches(5.2), H - Inches(0.45), Inches(3), Inches(0.3), ["ECON 5105 · December 17, 2026"], size=12, color=GREY, align=PP_ALIGN.CENTER)
    tb(s, W - MX - Inches(1.2), H - Inches(0.45), Inches(1.2), Inches(0.3), [f"{number} / {TOTAL}"], size=12, color=GREY, align=PP_ALIGN.RIGHT)

def page(title, number, section="", notes=""):
    s = prs.slides.add_slide(BLANK)
    number = len(prs.slides)
    if section:
        tb(s, MX, Inches(0.32), Inches(8), Inches(0.3), [section], size=13, color=GREY)
    tb(s, MX, Inches(0.58), W - 2 * MX, Inches(0.7), [title], size=30, color=NAVY)
    rule(s, Inches(1.28), color=NAVY, weight=1.25)
    footer(s, number)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s

def pic(slide, name, x, y, w=None, h=None):
    return slide.shapes.add_picture(str(FIG / f"{name}.png"), x, y, width=w, height=h)

def eq(slide, name, x, y, scale=2.2, center_w=None):
    """Place an equation PNG so its glyphs are `scale` times 10pt (rendered at 600 dpi)."""
    wpx, hpx = Image.open(EQ / f"{name}.png").size
    w = Inches(wpx / 600 * scale); h = Inches(hpx / 600 * scale)
    if center_w is not None:
        x = x + (center_w - w) // 2
    slide.shapes.add_picture(str(EQ / f"{name}.png"), x, y, width=w, height=h)
    return h

def table(slide, x, y, colw, rows, size=18, rowh=Inches(0.44), bold_rows=(), left_cols=(0,)):
    nrow, ncol = len(rows), len(rows[0])
    shp = slide.shapes.add_table(nrow, ncol, x, y, sum(colw, Emu(0)), rowh * nrow)
    t = shp.table
    tblPr = shp._element.graphic.graphicData.tbl.tblPr
    tblPr.set("bandRow", "0"); tblPr.set("firstRow", "0")
    style = tblPr.find(qn("a:tableStyleId"))
    if style is not None:
        style.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"
    for j, cw in enumerate(colw):
        t.columns[j].width = cw
    for i, r in enumerate(rows):
        t.rows[i].height = rowh
        for j, val in enumerate(r):
            c = t.cell(i, j); c.fill.background()
            c.margin_left = c.margin_right = Inches(0.08); c.margin_top = c.margin_bottom = Inches(0.02)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = c.text_frame; tf.text = ""
            run = tf.paragraphs[0].add_run(); run.text = str(val)
            tf.paragraphs[0].alignment = PP_ALIGN.LEFT if j in left_cols else PP_ALIGN.RIGHT
            f = run.font; f.name = FONT; f.size = Pt(size); f.color.rgb = INK
            f.bold = (i == 0) or (i in bold_rows)
            rPr = run._r.get_or_add_rPr()
            for tag in ("a:ea", "a:cs"):
                el = etree.SubElement(rPr, qn(tag)); el.set("typeface", FONT)
            tcPr = c._tc.get_or_add_tcPr()
            for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
                ln = etree.SubElement(tcPr, qn(tag))
                show = (tag == "a:lnT" and i == 0) or (tag == "a:lnB" and i in (0, nrow - 1))
                width = 0.75 if (tag == "a:lnB" and i == 0) else 1.25   # booktabs: thick top/bottom, thin mid rule
                ln.set("w", str(Pt(width if show else 0)))
                if show:
                    sf = etree.SubElement(ln, qn("a:solidFill")); clr = etree.SubElement(sf, qn("a:srgbClr")); clr.set("val", "111111")
                else:
                    etree.SubElement(ln, qn("a:noFill"))
    return shp

def caption(slide, x, y, w, text):
    tb(slide, x, y, w, Inches(0.5), [text], size=14, color=GREY)

# ---------- 1. Title ----------
s = prs.slides.add_slide(BLANK)
LX, LW = MX, Inches(5.9)
rule(s, Inches(1.55), x0=LX, x1=LX + LW, color=NAVY, weight=1.25)
tb(s, LX, Inches(1.8), LW, Inches(1.4), ["Does Advertising Raise Conversion?"], size=38, color=NAVY)
tb(s, LX, Inches(3.2), LW, Inches(0.9), ["Evidence from a Randomized Ad-versus-PSA Experiment"], size=22, color=INK)
rule(s, Inches(4.2), x0=LX, x1=LX + LW, color=NAVY, weight=1.25)
tb(s, LX, Inches(4.55), LW, Inches(1.6), [
    ("Xinchen Leng", {"size": 22}),
    ("ECON 5105: Mathematics and Statistics for Economists", {"size": 17, "color": GREY}),
    ("Final Project, Option 1 · December 17, 2026", {"size": 17, "color": GREY}),
], spacing=4)
art = FIG / "title_art.png"
aw = Inches(6.2)
s.shapes.add_picture(str(art), W - MX - aw, Inches(1.25), width=aw)
tb(s, W - MX - aw, Inches(5.6), aw, Inches(0.4),
   ["Design: users randomly shown an ad or a PSA in the same slots"], size=13, color=GREY, align=PP_ALIGN.CENTER)
s.notes_slide.notes_text_frame.text = (
    "My project uses a randomized marketing experiment to ask whether showing an ad, rather than a public "
    "service announcement, makes people more likely to buy. Short answer: yes, by about three-quarters of a "
    "percentage point, a 43 percent relative lift, and the result holds up under every check I ran.")

# ---------- 2. Outline ----------
s = page("Outline", 2, notes="Six parts: the question, the data, the methods from class, the main result, robustness and power, and what a manager should take away.")
items = ["Research question and hypothesis", "Data and balance", "Methodology: tools from the course",
         "Main result: two-proportion z-test", "Power, robustness and subgroups", "Economic significance, limitations, conclusion"]
y = Inches(1.75)
for i, it in enumerate(items):
    tb(s, Inches(1.4), y, Inches(0.6), Inches(0.5), [f"{i+1}."], size=24, color=NAVY)
    tb(s, Inches(2.0), y, Inches(9.5), Inches(0.5), [it], size=24)
    y += Inches(0.78)

# ---------- 3. Question ----------
s = page("Research question and hypothesis", 3, "1  Question", notes=(
    "Observational ad studies are confounded by targeting: firms show ads to people who were already likely to buy. Here users were "
    "randomized, which cuts that link, so the difference in purchase rates is the causal effect of being assigned the ad. "
    "The null hypothesis is that the two conversion rates are equal; I test it two-sided at five percent."))
tb(s, MX, Inches(1.55), W - 2 * MX, Inches(0.9), [
    ("Did showing an advertisement, instead of a public service announcement (PSA), raise the probability that a user buys the product?", {"size": 21})])
pic(s, "diag_design", MX, Inches(2.55), w=Inches(6.0))
caption(s, MX, Inches(5.65), Inches(6.0), "Figure. Identification through random assignment.")
table(s, Inches(7.15), Inches(2.7), [Inches(1.85), Inches(3.6)], [
    ["Element", "This study"],
    ["Treatment", "Product advertisement"],
    ["Control", "PSA in the same ad slots"],
    ["Outcome", "Bought the product (yes / no)"],
    ["Estimand", "Ad − PSA conversion rate (pp)"],
    ["Null hypothesis", "Equal conversion rates"],
    ["Test", "Two-sided, 5% level"],
], size=16, rowh=Inches(0.45), left_cols=(0, 1))

# ---------- 4. Data ----------
s = page("Data", 4, "2  Data", notes=(
    f"Kaggle dataset by Favio Vázquez. {N['N']} users, no missing values, no duplicate IDs. The split is very unequal, 96 to 4, "
    "as the bar on the right shows, so the PSA arm has about 23 thousand users. The only covariates describe exposure during the campaign; "
    "they are not pre-treatment variables."))
table(s, MX, Inches(1.65), [Inches(3.4), Inches(1.75), Inches(1.75)], [
    ["", "Ad (treatment)", "PSA (control)"],
    ["Users", N["NAd"], N["NPsa"]],
    ["Share of sample (%)", N["ShareAd"], N["SharePsa"]],
    ["Conversions", N["XAd"], N["XPsa"]],
    ["Conversion rate (%)", N["PAd"], N["PPsa"]],
    ["Total ads seen: mean", N["AdsMeanAd"], N["AdsMeanPsa"]],
    ["Total ads seen: s.d.", N["AdsSdAd"], N["AdsSdPsa"]],
], size=17, rowh=Inches(0.48))
caption(s, MX, Inches(5.15), Inches(6.9), "Table. Descriptive statistics. Source: Vázquez (2021), Marketing A/B Testing, Kaggle.")
pic(s, "diag_split", Inches(7.95), Inches(1.55), w=Inches(4.4))
caption(s, Inches(7.95), Inches(4.65), Inches(4.65), "Figure. Allocation of users to the two arms.")
tb(s, Inches(7.95), Inches(5.1), Inches(4.65), Inches(1.6), [
    ("Covariates", {"bold": True}),
    ("Total ads, day and hour of peak exposure, all recorded during the campaign, not before it", {"size": 17}),
], size=19, spacing=3)

# ---------- 5. Methods ----------
s = page("Methodology: tools from the course", 5, "3  Methodology", notes=(
    "Every method here comes from the homework. The flow chart shows the order: the primary analysis is the two-proportion z-test from "
    "Homework 5 with a 95 percent interval; then a simulation check as in Homeworks 3 and 4, power, OLS with robust standard errors as in "
    "Homework 5, and Bonferroni-corrected subgroups."))
pic(s, "diag_pipeline", MX, Inches(1.45), w=W - 2 * MX)
table(s, MX, Inches(3.6), [Inches(2.2), Inches(5.9), Inches(3.7)], [
    ["Step", "Method", "Purpose"],
    ["Primary test", "Two-proportion z-test, pooled rate (same as chi-square)", "Is the difference in conversion real?"],
    ["Uncertainty", "95% confidence interval, unpooled standard error", "Plausible range for the lift"],
    ["Simulation", "10,000 experiments simulated under the null", "How extreme is the observed result?"],
    ["Power", "Sample-size formula, closed-form and simulated power", "Could the design detect a small lift?"],
    ["Robustness", "OLS with day / hour dummies, HC1 robust SEs; drop top 1%", "Does timing or heavy use drive it?"],
    ["Subgroups", "z-test by day and time block, Bonferroni", "Exploratory heterogeneity"],
], size=15, rowh=Inches(0.42), left_cols=(0, 1, 2))

# ---------- 7. Balance ----------
s = page("Balance between the two arms", 7, "2  Data", notes=(
    f"Mean exposure is almost identical; Welch's t-test gives t = {N['BalAdsT']}, p = {N['BalAdsP']}. Peak-exposure day differs: "
    f"{N['BalDayMaxGapDay']} is {N['ShareMaxDayAd']} percent of the ad arm versus {N['ShareMaxDayPsa']} percent of the PSA arm. "
    f"With this many users the chi-square test is highly significant, but the largest gap is only {N['BalDayMaxGap']} points. "
    "These variables are measured after assignment, and adjusting for them later changes nothing."))
pic(s, "fig3_balance_day", MX, Inches(1.55), h=Inches(4.3))
caption(s, MX, Inches(5.9), Inches(7.6), "Figure 1. Day of peak exposure, within-arm shares.")
tb(s, Inches(8.95), Inches(1.7), Inches(3.65), Inches(4.8), [
    ("Exposure intensity", {"bold": True}),
    (f"Mean total ads {N['AdsMeanAd']} vs. {N['AdsMeanPsa']}", {"size": 18}),
    (f"Welch t = {N['BalAdsT']}, p = {N['BalAdsP']}", {"size": 18}),
    ("", {"size": 6}),
    ("Exposure timing", {"bold": True}),
    (f"Day: χ²({N['BalDayDf']}) = {N['BalDayChi']}, p < 0.001", {"size": 18}),
    (f"Largest gap {N['BalDayMaxGap']} pp ({N['BalDayMaxGapDay']})", {"size": 18}),
    ("", {"size": 6}),
    ("Reading", {"bold": True}),
    ("Post-assignment variables; controlling for timing leaves the estimate unchanged (slide 10)", {"size": 18}),
], size=20, spacing=3)

# ---------- 8. Primary test, step by step ----------
s = page("Main result: the two-proportion z-test, step by step", 8, "4  Main result", notes=(
    f"Step by step, as in Homework 5. The pooled conversion rate is {N['PBarDec']}, the pooled standard error {N['SePoolDec']}, so z is "
    f"{N['Z']}, far above the critical value 1.96. The 95 percent interval for the lift is {N['CiLo']} to {N['CiHi']} percentage points."))
table(s, MX, Inches(1.6), [Inches(6.4), Inches(2.4), Inches(3.0)], [
    ["Step", "Ad", "PSA"],
    ["Users", N["NAd"], N["NPsa"]],
    ["Conversions", N["XAd"], N["XPsa"]],
    ["Conversion rate", N["PAdDec"], N["PPsaDec"]],
    ["Pooled conversion rate (both arms)", N["PBarDec"], ""],
    ["Difference in rates (ad − PSA)", N["DiffDec"], ""],
    ["Pooled standard error (for the test)", N["SePoolDec"], ""],
    ["z statistic  (critical value 1.96)", N["Z"], ""],
    ["Two-sided p-value", "< 0.0001", ""],
    ["Unpooled standard error (for the CI)", N["SeDiffDec"], ""],
    ["95% confidence interval for the difference", f"[{N['CiLoDec']}, {N['CiHiDec']}]", ""],
], size=17, rowh=Inches(0.42))
tb(s, MX, Inches(6.35), W - 2 * MX, Inches(0.5), [
    ([("Decision: ", {"bold": True}), f"z = {N['Z']} > 1.96, so the null of equal conversion is rejected at the 5% level. "
      f"Lift {N['Diff']} pp ({N['Lift']}% relative)."], {"size": 18})])

# ---------- 9. Main result figure + simulation ----------
s = page("Main result: magnitude and a simulation check", 9, "4  Main result", notes=(
    f"Left: conversion is {N['PPsa']} percent with the PSA and {N['PAd']} percent with the ad. Right: ten thousand experiments simulated "
    f"under the null. The test rejected {N['SimTypeOne']} of the time, close to five percent, and the largest simulated z was "
    f"{N['SimMaxZ']}, nowhere near the observed {N['Z']}."))
pic(s, "fig1_primary", MX, Inches(1.5), w=Inches(8.0))
caption(s, MX, Inches(5.1), Inches(8.0), "Figure 2. (a) Conversion by arm, 95% CI. (b) z in 10,000 experiments simulated under H₀; dotted lines ±1.96.")
table(s, Inches(9.1), Inches(1.65), [Inches(2.3), Inches(1.25)], [
    ["Quantity", "Value"],
    ["Ad (%)", N["PAd"]],
    ["PSA (%)", N["PPsa"]],
    ["Lift (pp)", N["Diff"]],
    ["Relative lift (%)", N["Lift"]],
    ["z", N["Z"]],
    ["Sim. rejection under H₀", N["SimTypeOne"]],
    ["Sim. max |z|", N["SimMaxZ"]],
], size=16, rowh=Inches(0.42))

# ---------- 10. Power ----------
s = page("Statistical power and the cost of a 96/4 split", 10, "5  Power and robustness", notes=(
    f"With this split, the minimum detectable effect at 80 percent power is about {N['MDE']} points; the observed lift is three times that. "
    f"A balanced design would have needed only about {N['NReqEq']} users per arm. A 50/50 split of the same users would cut the variance "
    f"by {N['VarRatio']} times. Simulated power is a bit below the closed form because the test uses the pooled standard error."))
pic(s, "fig5_power", MX, Inches(1.45), w=Inches(7.0))
caption(s, MX, Inches(5.5), Inches(7.0), "Figure 3. Closed-form power (curves) and simulated power (markers).")
table(s, Inches(8.1), Inches(1.6), [Inches(3.15), Inches(1.35)], [
    ["Quantity", "Value"],
    ["MDE, 96/4 split (pp)", N["MDE"]],
    ["MDE, 50/50 split (pp)", N["MDEEq"]],
    ["Observed lift (pp)", N["DiffShort"]],
    ["Power at observed lift", "> 0.999"],
    ["Power at MDE: simulated", N["SimPowC"]],
    ["Power at MDE: formula", N["ThPowC"]],
    ["Balanced n per arm needed", N["NReqEq"]],
    ["Variance gain from 50/50", N["VarRatio"] + "×"],
], size=16, rowh=Inches(0.44))
caption(s, Inches(8.1), Inches(5.65), Inches(4.5), "80% power, two-sided 5% test; MDE = minimum detectable effect.")

# ---------- 11. Robustness ----------
s = page("Robustness: OLS and an alternative sample", 11, "5  Power and robustness", notes=(
    "The coefficient plot puts every estimate side by side. OLS without controls reproduces the difference in proportions exactly. Adding day "
    "and hour dummies, or dropping the heaviest-exposed users, keeps the estimate between 0.76 and 0.79 points. Controlling for log total ads "
    "drops it to 0.64, but that is a bad control: impressions are determined during the campaign and track engagement."))
pic(s, "diag_estimates", MX, Inches(1.5), w=Inches(6.6))
caption(s, MX, Inches(5.8), Inches(6.6), "Figure 4. Estimated lift with 95% CIs across specifications.")
table(s, Inches(7.75), Inches(1.65), [Inches(2.95), Inches(0.95), Inches(0.95)], [
    ["Specification", "Lift", "SE"],
    ["(1) OLS, no controls", N["LpmA"], N["LpmASe"]],
    ["(2) + day dummies", N["LpmB"], N["LpmBSe"]],
    ["(3) + day, hour dummies", N["LpmC"], N["LpmCSe"]],
    ["(4) + log(total ads)*", N["LpmD"], N["LpmDSe"]],
    ["Drop top 1% exposure", N["TrimB"], "—"],
], size=16, rowh=Inches(0.46))
tb(s, Inches(7.75), Inches(4.65), Inches(4.85), Inches(1.6), [
    ("Lift in pp; HC1 robust SEs; OLS in statsmodels.", {"size": 15, "color": GREY}),
    ("* Post-treatment variable (bad control), shown only as a sensitivity check.", {"size": 15, "color": GREY}),
], spacing=4)

# ---------- 12. Heterogeneity ----------
s = page("Subgroups (exploratory)", 12, "5  Power and robustness", notes=(
    f"The lift is positive in all 11 subgroups. With 11 tests I use Bonferroni: {N['HetDaySigBonf']} of 7 days and all 4 time blocks remain "
    "significant. The intervals overlap heavily, peak day is set after assignment, and this was not the primary test, so I treat it as a "
    "hypothesis for a follow-up experiment. The night block has one PSA conversion, so I checked it by simulation as well."))
pic(s, "fig4_heterogeneity", MX, Inches(1.45), h=Inches(4.55))
caption(s, MX, Inches(6.05), Inches(7.2), "Figure 5. Thick: 95% CI; thin: Bonferroni-corrected CI.")
tb(s, Inches(8.4), Inches(1.7), Inches(4.2), Inches(4.8), [
    ("Lift is positive in all 11 subgroups", {"bold": True}),
    (f"Days: {N['HetDaySigBonf']} of 7 significant after Bonferroni (α/7)", {"size": 18}),
    (f"Time blocks: {N['HetBlkSigBonf']} of 4 after Bonferroni (α/4)", {"size": 18}),
    (f"Night block: z = {N['NightZ']}, simulated p = {N['NightSimP']}", {"size": 18}),
    ("", {"size": 6}),
    ("Why only exploratory", {"bold": True}),
    ("Peak day is set by ad delivery, after assignment", {"bullet": True, "size": 18}),
    ("Intervals overlap heavily", {"bullet": True, "size": 18}),
    ("Not the primary hypothesis", {"bullet": True, "size": 18}),
], size=20, spacing=3)

# ---------- 13. Economic significance ----------
s = page("Economic significance", 13, "6  Implications", notes=(
    f"Per hundred thousand users, about {N['IncrPerHundredK']} extra purchases. The dot chart shows the key point: of every 100 purchases in "
    f"the ad arm, only about {N['AttribShare']} were caused by the ad; the rest would have happened anyway, so naive attribution overstates the "
    f"value about threefold. Break-even: run the ad if profit per conversion is more than about {N['BreakEven']} times the incremental cost per user."))
pic(s, "diag_icons", MX, Inches(1.5), h=Inches(4.6))
table(s, Inches(5.0), Inches(1.65), [Inches(4.3), Inches(1.25), Inches(2.05)], [
    ["Quantity", "Estimate", "95% CI"],
    ["Extra purchases per 100,000 users", N["IncrPerHundredK"], f"{N['IncrPerHundredKLo']} – {N['IncrPerHundredKHi']}"],
    ["Extra purchases in the ad arm", N["IncrConv"], f"{N['IncrConvLo']} – {N['IncrConvHi']}"],
    ["Ad-arm purchases caused by ad (%)", N["AttribShare"], f"{N['AttribLo']} – {N['AttribHi']}"],
    ["Break-even ratio", N["BreakEven"], f"{N['BreakEvenCons']} (CI low)"],
], size=16, rowh=Inches(0.5))
tb(s, Inches(5.0), Inches(4.4), Inches(7.6), Inches(1.8), [
    ("Break-even: the campaign pays if the profit from one extra sale is more than about "
     f"{N['BreakEven']} times the extra cost of showing the ad instead of the PSA to one user.", {"size": 18}),
    ("No prices or costs are in the data, so profitability is stated as a condition a manager can check.", {"size": 16, "color": GREY}),
], spacing=8)

# ---------- 14. Limitations ----------
s = page("Limitations", 14, "6  Implications", notes=(
    "Five things this design cannot tell us. The biggest are that the documentation does not describe the randomization, "
    "and that we only see a purchase flag, not revenue or long-run behaviour."))
lims = [
    ("Design details unknown", "Split and randomization unit not documented; clustering would make SEs too small"),
    ("No pre-treatment covariates", "Balance can only be checked on exposure variables, which assignment may affect"),
    ("Ad vs. PSA, not ad vs. nothing", "The effect is relative to a PSA campaign of similar intensity"),
    ("One binary outcome", "No revenue, repeat purchases, or shifting of purchases over time"),
    ("External validity", "Product, platform and audience are not disclosed"),
]
y = Inches(1.65)
for k, v in lims:
    tb(s, MX, y, Inches(3.3), Inches(0.8), [(k, {"bold": True})], size=18)
    tb(s, Inches(4.15), y, Inches(4.35), Inches(0.8), [v], size=16)
    y += Inches(0.9); rule(s, y - Inches(0.15), x1=Inches(8.5))
pic(s, "diag_baseline", Inches(8.85), Inches(1.6), w=Inches(3.75))
caption(s, Inches(8.85), Inches(4.95), Inches(3.75), "Figure. The estimate compares ad with PSA; the no-ad baseline is not observed.")

# ---------- 15. Conclusion ----------
s = page("Conclusion", 15, "6  Implications", notes=(
    "To sum up: the ad works, the effect is precise and robust, about 30 percent of ad-viewer purchases are incremental, and it pays if the "
    "margin per sale exceeds roughly 130 times the cost per user. For next time: a larger holdout and a pre-registered timing test. Thank you."))
items = [
    f"The ad raised conversion from {N['PPsa']}% to {N['PAd']}%: a lift of {N['Diff']} pp (95% CI [{N['CiLo']}, {N['CiHi']}]), {N['Lift']}% in relative terms.",
    f"The two-proportion z-test rejects H₀ decisively (z = {N['Z']}); OLS with timing dummies and a trimmed sample give the same estimate.",
    f"About {N['IncrPerHundredK']} extra purchases per 100,000 users; roughly {N['AttribShare']}% of ad-arm purchases are incremental.",
    f"The campaign pays if profit per conversion exceeds about {N['BreakEven']} times the incremental cost per user.",
    "Next experiment: a larger holdout and a pre-registered, randomized test of ad timing.",
]
y = Inches(1.6)
for i, t in enumerate(items):
    tb(s, MX, y, Inches(0.5), Inches(0.6), [f"{i+1}."], size=18, color=NAVY)
    tb(s, Inches(1.25), y, Inches(7.1), Inches(0.85), [t], size=18)
    y += Inches(0.86)
pic(s, "diag_takeaway", Inches(9.0), Inches(1.5), h=Inches(4.35))
tb(s, MX, Inches(6.0), W - 2 * MX, Inches(0.8), [
    ("References: Kohavi, Tang and Xu (2020), Trustworthy Online Controlled Experiments; Angrist and Pischke (2009), "
     "Mostly Harmless Econometrics; Vázquez (2021), Marketing A/B Testing, Kaggle.", {"size": 14, "color": GREY})])

assert len(prs.slides) == TOTAL
out = ROOT / "slides" / "AB_Test_Presentation_Diagrams.pptx"
prs.save(out); print(out)
