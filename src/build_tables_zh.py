"""Chinese copies of the generated LaTeX tables: results/tables/*.tex -> results/tables_zh/*.tex.
Only labels are translated; every number is copied unchanged from the notebook output."""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC, DST = ROOT / "results" / "tables", ROOT / "results" / "tables_zh"
DST.mkdir(exist_ok=True)

MAP = [
    # tab1
    ("Ad (treatment)", "广告组（处理组）"), ("PSA (control)", "公益广告组（对照组）"),
    ("Share of sample (\\%)", "样本占比（\\%）"),
    ("Total ads seen: mean", "广告曝光次数：均值"), ("Total ads seen: s.d.", "广告曝光次数：标准差"),
    ("Total ads seen: median", "广告曝光次数：中位数"), ("Total ads seen: max", "广告曝光次数：最大值"),
    # tab2 (longer strings first)
    ("Conversion rate, ad (\\%)", "转化率，广告组（\\%）"), ("Conversion rate, PSA (\\%)", "转化率，公益广告组（\\%）"),
    ("Pooled conversion rate $\\hat p$ (\\%)", "合并转化率 $\\hat p$（\\%）"),
    ("Absolute lift $\\hat p_{ad}-\\hat p_{psa}$ (pp)", "绝对提升 $\\hat p_{ad}-\\hat p_{psa}$（百分点）"),
    ("Relative lift $\\hat\\Delta/\\hat p_{psa}$ (\\%)", "相对提升 $\\hat\\Delta/\\hat p_{psa}$（\\%）"),
    ("Pooled SE (test), pp", "合并标准误（检验用），百分点"), ("Unpooled SE (CI), pp", "非合并标准误（区间用），百分点"),
    ("$z$ statistic", "$z$ 统计量"), ("Two-sided $p$-value", "双侧 $p$ 值"),
    ("$\\chi^2(1)$ (no continuity correction)", "$\\chi^2(1)$（无连续性校正）"),
    ("Quantity", "指标"), ("Estimate", "估计值"), ("95\\% CI", "95\\% 置信区间"),
    ("Conversion rate (\\%)", "转化率（\\%）"), ("Conversions", "转化人数"),
    # tab3
    ("Ad (vs.\\ PSA)", "广告（相对公益广告）"), ("Day-of-week FE", "星期虚拟变量"),
    ("Hour-of-day FE", "小时虚拟变量"), ("log(total ads)", "log（广告曝光次数）"), ("Yes", "是"),
    # tab5
    ("Subgroup", "子组"), ("Ad (\\%)", "广告组（\\%）"), ("PSA (\\%)", "公益组（\\%）"), ("Lift (pp)", "提升（百分点）"),
    ("Monday", "周一"), ("Tuesday", "周二"), ("Wednesday", "周三"), ("Thursday", "周四"),
    ("Friday", "周五"), ("Saturday", "周六"), ("Sunday", "周日"),
    ("Night 0-5", "夜间 0--5 时"), ("Morning 6-11", "上午 6--11 时"), ("Afternoon 12-17", "下午 12--17 时"),
    ("Evening 18-23", "晚间 18--23 时"),
    ("Users", "用户数"),
]

for f in sorted(SRC.glob("*.tex")):
    t = f.read_text()
    for en, zh in MAP:
        t = t.replace(en, zh)
    (DST / f.name).write_text(t)
    print(f.name)
