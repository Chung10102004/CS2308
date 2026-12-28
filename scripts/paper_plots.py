"""Hình song ngữ của báo cáo → report/paper/figures/ (Việt) và report/paper/en/figures/ (Anh). Chỉ đọc results/. Chạy: python scripts/paper_plots.py"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import paper_core as C  # noqa: E402
from src.eval import paper as P  # noqa: E402

BLUE, ORANGE, AQUA, GRAY, INK, MUTE, GRID = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#b5b5b5", "axes.linewidth": .7, "xtick.color": MUTE, "ytick.color": INK, "axes.labelcolor": MUTE,
                     "text.color": INK, "pdf.fonttype": 42, "axes.axisbelow": True, "legend.frameon": False})
VI = True


def t(vi, en):
    return vi if VI else en


def num(x, nd=1, sign=False):
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return (s.replace(".", ",") if VI else s).replace("-", "−")


def save(fig, name):
    d = ROOT / "report/paper" / ("" if VI else "en") / "figures"
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / f"{name}.pdf", bbox_inches="tight", pad_inches=.03)
    fig.savefig(d / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=.03)
    plt.close(fig)


def axis_fmt(ax, which="x"):
    a = ax.xaxis if which == "x" else ax.yaxis
    a.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: num(v, 0 if abs(v - round(v)) < 1e-9 else 1)))


def fig_profile():
    """MedCPT-CE trừ hai mô hình tổng quát, chín bộ (điểm + KTC 95%); vạch ngăn y sinh / đối chứng."""
    V, dss = P.load("core")["versus"]["cells"], P.BIO + P.CTRL
    pos = [i + (.55 if d in P.CTRL else 0) for i, d in enumerate(dss)]
    fig, ax = plt.subplots(figsize=(3.4, 3.35))
    for o, (r, c, m) in zip((-.15, .15), (("bert", ORANGE, "s"), ("bge_m3", AQUA, "^"))):
        x = np.array([[V[r][d][k] for k in ("delta", "lo", "hi")] for d in dss])
        ax.errorbar(x[:, 0], np.array(pos) + o, xerr=[x[:, 0] - x[:, 1], x[:, 2] - x[:, 0]], fmt=m, ms=5.5, color=c, elinewidth=1.4, mec="white", mew=.7,
                    label=P.SYS[r][0].replace(" (nboost)", ""))
    ax.axvline(0, color=GRAY, lw=.9)
    ax.axhline(5.78, color="#b5b5b5", lw=.7, ls=(0, (4, 3)))
    ax.set_yticks(pos, [P.DS_NAME[d] for d in dss])
    ax.set_ylim(pos[-1] + .5, -.55)
    ax.text(1.0, pos[2] , t("Y sinh", "Biomedical"), transform=ax.get_yaxis_transform(), rotation=270, va="center", ha="left", fontsize=7.3, color=MUTE)
    ax.text(1.0, pos[7], t("Đối chứng", "Controls"), transform=ax.get_yaxis_transform(), rotation=270, va="center", ha="left", fontsize=7.3, color=MUTE)
    ax.grid(axis="x", color=GRID, lw=.6)
    ax.tick_params(length=0)
    axis_fmt(ax)
    ax.set_xlabel(t("nDCG@10 của MedCPT-CE trừ đối thủ (KTC 95%)", "nDCG@10 of MedCPT-CE minus rival (95% CI)"))
    ax.legend(loc="lower center", bbox_to_anchor=(.42, 1.0), ncol=2, fontsize=7.3, handletextpad=.2, columnspacing=.9)
    save(fig, "profile")


def fig_saturation():
    """Chín bộ: MedCPT-CE tách mười bài đầu kém thì thua bge-reranker-v2-m3."""
    X = P.load("core")
    S, V = X["saturation"]["ds"]["medcpt"], X["versus"]["cells"]["bge_m3"]
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    off = {"trec-covid": (5, 9), "nq": (7, -3), "fiqa": (7, -3), "trec-ct": (-6, 5), "bioasq": (6, -9), "ohsumed": (6, 4), "nfcorpus": (6, -9), "scifact": (-4, 9), "scidocs": (-7, 1)}
    for d in P.BIO + P.CTRL:
        x, r, bio = S[d]["drop10"], V[d], d in P.BIO
        ax.errorbar(x, r["delta"], yerr=[[r["delta"] - r["lo"]], [r["hi"] - r["delta"]]], fmt="o" if bio else "D", ms=6 if bio else 5.5, color=BLUE if bio else GRAY, elinewidth=1.1, mec="white", mew=.7)
        dx, dy = off[d]
        ax.annotate(P.DS_NAME[d], (x, r["delta"]), xytext=(dx, dy), textcoords="offset points", fontsize=7, ha="left" if dx > 0 else "right")
    ax.axhline(0, color=GRAY, lw=.9)
    ax.set_xlim(-4, 95)
    ax.set_xlabel(t("Khoảng cách điểm hạng 1–10 của MedCPT-CE (% dải điểm)", "MedCPT-CE score gap, rank 1–10 (% of range)"))
    ax.set_ylabel(t("MedCPT-CE trừ bge-v2-m3", "MedCPT-CE minus bge-v2-m3"))
    ax.legend(handles=[plt.Line2D([], [], color=c, marker=m, lw=0, ms=5.5, mec="white", label=n) for c, m, n in ((BLUE, "o", t("Y sinh", "Biomedical")), (GRAY, "D", t("Đối chứng", "Control")))], loc="lower right", fontsize=7.3, handletextpad=.1)
    ax.grid(color=GRID, lw=.6)
    ax.tick_params(length=0)
    axis_fmt(ax, "y")
    save(fig, "saturation")


def fig_overlap():
    """SciFact: nDCG@10 của ba mô hình theo năm mức trùng từ với bài đúng."""
    from paper_analysis import features
    from src.kaggle_tasks.common import Pack
    ds = "scifact"
    F = features(ds, Pack())
    qs = sorted(P.qrels(ds))
    ids = [q for q in qs if q in F]
    v = np.array([F[q]["overlap_pos"] for q in ids])
    edges = [0, .2, .4, .6, .8, 1.0001]
    fig, ax = plt.subplots(figsize=(3.4, 2.25))
    ends = []
    for j, (s, c, m) in enumerate((("medcpt", BLUE, "o"), ("bge_m3", AQUA, "^"), ("bert", ORANGE, "s"))):
        d = dict(zip(qs, 100 * C.mat(ds, s).mean(0)))
        y = np.array([d[q] for q in ids])
        b = [y[(v >= a) & (v < z)] for a, z in zip(edges, edges[1:])]
        mu, se = np.array([x.mean() for x in b]), np.array([x.std(ddof=1) / len(x) ** .5 for x in b])
        ax.errorbar(np.arange(5) + (j - 1) * .09, mu, yerr=1.96 * se, color=c, marker=m, ms=5.5, lw=1.8, elinewidth=1, mec="white", mew=.7, capsize=0)
        ends.append((mu[0], P.SYS[s][0].replace(" (nboost)", ""), c, m))
    cnt = [int(((v >= a) & (v < z)).sum()) for a, z in zip(edges, edges[1:])]
    ax.set_xticks(range(5), [f"{num(a)}–{num(min(z, 1))}\n(n={k})" for a, z, k in zip(edges, edges[1:], cnt)], fontsize=7)
    ax.set_xlabel(t("Tỷ lệ từ của mệnh đề có trong bài đúng", "Share of claim words found in the relevant abstract"))
    ax.set_ylabel("nDCG@10")
    ax.grid(axis="y", color=GRID, lw=.6)
    ax.tick_params(length=0)
    axis_fmt(ax, "y")
    h = [plt.Line2D([], [], color=c, marker=m, lw=1.8, ms=5.5, mec="white", label=n) for _, n, c, m in ends]
    ax.legend(handles=h, loc="lower right", fontsize=7.3)
    save(fig, "overlap")


def fig_pareto():
    K, key = P.load("cost"), {"medcpt": "medcpt_ce", "bge_base": "bge_base", "bge_large": "bge_large", "bge_m3": "bge_v2_m3", "mxbai": "mxbai_base", "q4b_old": "qwen3_4b_v2",
                              "monot5": "monot5_base", "lstm": "bilstm", "gpt": "gpt_small", "jev": "jev"}
    key = {s: k for s, k in key.items() if k in K and C.mat("trec-covid", s) is not None}
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    off = {"bge_base": (6, -9), "bge_large": (2, -11), "bge_m3": (6, 3), "monot5": (6, 1), "q4b_old": (-5, -11), "gpt": (-6, 7), "medcpt": (-6, 6)}
    for s, k in key.items():
        x, y = K[k]["p50"] / 1000, np.mean([100 * C.mat(d, s).mean() for d in P.OLD3])
        api, me = s in ("gpt", "jev"), s == "medcpt"
        ax.plot(x, y, "D" if api else "o", ms=8 if me else 6, color=BLUE if me else ORANGE if api else GRAY, mec="white", zorder=3)
        dx, dy = off.get(s, (6, 3))
        n = P.SYS[s][0] if s != "lstm" else t("BiLSTM-ESIM (gốc)", "BiLSTM-ESIM (original)")
        ax.annotate(n, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.8, ha="left" if dx > 0 else "right", fontweight="bold" if me else "normal")
    ax.set_xscale("log")
    ax.set_xticks([.1, 1, 10], [num(.1), "1", "10"])
    ax.set_xlim(.03, 150)
    ax.margins(y=.12)
    ax.set_xlabel(t("Độ trễ trung vị mỗi truy vấn (giây, thang log)", "Median latency per query (seconds, log scale)"))
    ax.set_ylabel(t("nDCG@10, trung bình 3 bộ", "nDCG@10, mean of 3 datasets"))
    ax.grid(color=GRID, lw=.6)
    ax.tick_params(length=0)
    axis_fmt(ax, "y")
    save(fig, "pareto")


if __name__ == "__main__":
    for VI in (True, False):
        for fn in (fig_profile, fig_overlap, fig_saturation, fig_pareto):
            try:
                fn()
            except Exception as e:                    # thiếu dữ liệu: báo, vẽ tiếp hình khác
                print("✗", "VI" if VI else "EN", fn.__name__, type(e).__name__, e)
    print("đã vẽ hình Việt + Anh")
