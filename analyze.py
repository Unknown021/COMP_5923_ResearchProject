"""Analysis of scored recall and judged persona results (paper section 3.8).

Recall (main condition; unresolved trials excluded)
  - accuracy per (quant, depth) and (quant, position band), Wilson 95% CIs
  - H1: each quant vs Q8_0, paired by item (depth x fact, accuracy over the 5 seeds),
        Wilcoxon signed-rank, Holm-corrected across the four comparisons
  - per-fact accuracy (which facts carry the misses)
  - H1/H3 model: conditional logistic regression stratified by fact (absorbs fact
        difficulty and position): correct ~ quant + depth, and a trend model
        correct ~ bits_removed * log2(depth)
  - control condition: accuracy (expected 0)
Persona (first judgments; repeats only for self-consistency)
  - mean per criterion per (quant, depth) and per character
  - H2: each quant vs Q8_0 at each depth, Mann-Whitney U on the trial mean score and on
        distinctness, Holm-corrected within each measure; plus pooled over depths
  - H3/trend: OLS score_mean ~ bits * log2(depth), SEs clustered by item (depth x character)
  - length bias: Spearman(response tokens, score) and the trend model with tokens added
Judges
  - persona judge self-consistency on repeats: exact, within-1, quadratic-weighted kappa
  - recall adjudicator vs human overrides, when overrides exist

Outputs: results/<run>_report.txt (everything printed), results/<run>_*.csv,
         results/figures/<run>_*.png
"""

import argparse
import io
import math
from contextlib import redirect_stdout

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.discrete.conditional_models import ConditionalLogit
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

from common import ROOT, load_config, read_jsonl

CRITERIA = ["knowledge", "speech", "traits", "hallucination", "distinctness"]
QUANT_ORDER = ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M"]
BITS = {"Q8_0": 8, "Q6_K": 6, "Q5_K_M": 5, "Q4_K_M": 4, "Q3_K_M": 3}
BASELINE = "Q8_0"

# Figures: one ordinal blue ramp, dark = most precise (validated with the dataviz
# validator, --ordinal, light surface), plus a distinct marker per level so identity
# never rests on lightness alone.
QUANT_COLOR = dict(zip(QUANT_ORDER, ["#104281", "#1c5cab", "#2a78d6", "#5598e7", "#86b6ef"]))
QUANT_MARKER = dict(zip(QUANT_ORDER, ["o", "s", "D", "^", "v"]))
DEPTH_COLOR = {8192: "#2a78d6", 16384: "#eb6834", 32768: "#1baf7a"}  # categorical slots 1-3
DEPTH_MARKER = {8192: "o", 16384: "s", 32768: "D"}
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"


def depth_label(d):
    return f"{d // 1024}K"


def wilson(k, n):
    lo, hi = proportion_confint(k, n, method="wilson")
    return lo, hi


# ---------------------------------------------------------------- recall

def recall_tables(main):
    g = main.groupby(["quant", "depth"])["correct"].agg(n="count", k="sum").reset_index()
    g["accuracy"] = g["k"] / g["n"]
    g["ci_low"], g["ci_high"] = wilson(g["k"], g["n"])
    b = main.groupby(["quant", "position_band"])["correct"].agg(n="count", k="sum").reset_index()
    b["accuracy"] = b["k"] / b["n"]
    b["ci_low"], b["ci_high"] = wilson(b["k"], b["n"])
    return g, b


def pivot_acc(table, col):
    p = table.assign(cell=table.apply(lambda r: f"{r['accuracy']:.2f} [{r['ci_low']:.2f}, {r['ci_high']:.2f}]", axis=1))
    p = p.pivot(index="quant", columns=col, values="cell").reindex(QUANT_ORDER)
    if col == "depth":
        p.columns = [depth_label(c) for c in p.columns]
    return p


def recall_paired_tests(main):
    """Each quant vs Q8_0, paired by item = (depth, fact); per-item accuracy over seeds."""
    item = main.groupby(["quant", "depth", "probe_id"])["correct"].mean().unstack("quant")
    rows = []
    for q in QUANT_ORDER[1:]:
        pair = item[[BASELINE, q]].dropna()
        diff = pair[q] - pair[BASELINE]
        nonzero = int((diff != 0).sum())
        p = stats.wilcoxon(pair[q], pair[BASELINE]).pvalue if nonzero else 1.0
        rows.append({"quant": q, "items": len(pair), "items_differing": nonzero,
                     "mean_diff_vs_Q8_0": diff.mean(), "items_worse": int((diff < 0).sum()),
                     "items_better": int((diff > 0).sum()), "p_wilcoxon": p})
    t = pd.DataFrame(rows)
    t["p_holm"] = multipletests(t["p_wilcoxon"], method="holm")[1]
    return t


def recall_models(main):
    """Conditional (fact-stratified) logistic regression.

    Stratifying by fact absorbs each fact's difficulty and its position, which is fixed per
    fact. Facts recalled in every trial carry no information about quant or depth and drop
    out automatically; a GEE/GLMM with position terms is not identifiable here because the
    early band is at 100% (complete separation).
    """
    d = main.copy()
    y = d["correct"].astype(int)
    X1 = pd.DataFrame({**{q: (d["quant"] == q).astype(int) for q in QUANT_ORDER[1:]},
                       "depth_16K": (d["depth"] == 16384).astype(int),
                       "depth_32K": (d["depth"] == 32768).astype(int)})
    bits_lost = 8 - d["quant"].map(BITS)                  # 0 (Q8_0) .. 5 (Q3_K_M)
    log2depth = np.log2(d["depth"] / 8192)                 # 0, 1, 2
    X2 = pd.DataFrame({"bits_removed": bits_lost, "log2depth": log2depth,
                       "bits_removed:log2depth": bits_lost * log2depth})
    m1 = ConditionalLogit(y, X1, groups=d["probe_id"]).fit(disp=0)
    m2 = ConditionalLogit(y, X2, groups=d["probe_id"]).fit(disp=0)
    informative = d.groupby("probe_id")["correct"].agg(lambda s: 0 < s.mean() < 1)
    return m1, m2, sorted(informative[informative].index)


def odds_table(model):
    ci = np.asarray(model.conf_int())
    return pd.DataFrame({"coef": model.params, "OR": np.exp(model.params), "OR_low": np.exp(ci[:, 0]),
                         "OR_high": np.exp(ci[:, 1]), "p": model.pvalues})


def per_fact_table(main):
    t = main.pivot_table(index="probe_id", columns="quant", values="correct", aggfunc="mean")[QUANT_ORDER]
    pos = main.groupby("probe_id")[["position_band", "target_position"]].first()
    t = pos.join(t)
    t["all"] = main.groupby("probe_id")["correct"].mean()
    return t


# ---------------------------------------------------------------- persona

def persona_summary(first, by):
    by = list(by)
    cols = [f"score_{c}" for c in CRITERIA] + ["score_mean", "response_tokens"]
    t = first.groupby(by)[cols].mean().round(2)
    t.insert(0, "n", first.groupby(by).size())
    t = t.reset_index()
    if "quant" in by:
        t["quant"] = pd.Categorical(t["quant"], QUANT_ORDER, ordered=True)
        t = t.sort_values(by).reset_index(drop=True)
    return t


def persona_distribution(first):
    """Counts of each score per criterion, share at the maximum, and eta^2 for quant, character, depth."""
    rows = []
    for c in CRITERIA:
        s = first[f"score_{c}"]
        counts = s.value_counts().reindex(range(1, 6), fill_value=0)
        total = ((s - s.mean()) ** 2).sum()
        eta = {f"eta2_{g}": ((first.groupby(g)[f"score_{c}"].transform("mean") - s.mean()) ** 2).sum() / total
               for g in ("quant", "character", "depth")}
        rows.append({"criterion": c, **{str(k): int(v) for k, v in counts.items()},
                     "share_at_5": (s == 5).mean(), "mean": s.mean(), "sd": s.std(), **eta})
    return pd.DataFrame(rows)


def persona_tests(first, measure):
    rows = []
    for depth in [*sorted(first["depth"].unique()), "all"]:
        sub = first if depth == "all" else first[first["depth"] == depth]
        base = sub[sub["quant"] == BASELINE][measure]
        for q in QUANT_ORDER[1:]:
            other = sub[sub["quant"] == q][measure]
            p = stats.mannwhitneyu(other, base, alternative="two-sided").pvalue if len(other) and len(base) else np.nan
            rows.append({"depth": depth if depth == "all" else depth_label(depth), "quant": q,
                         "n": len(other), "mean_Q8_0": base.mean(), "mean_quant": other.mean(),
                         "diff": other.mean() - base.mean(), "p_mannwhitney": p})
    t = pd.DataFrame(rows)
    per_depth = t["depth"] != "all"
    t["p_holm"] = np.nan
    t.loc[per_depth, "p_holm"] = multipletests(t.loc[per_depth, "p_mannwhitney"].fillna(1), method="holm")[1]
    t.loc[~per_depth, "p_holm"] = multipletests(t.loc[~per_depth, "p_mannwhitney"].fillna(1), method="holm")[1]
    return t


def persona_trend(first):
    d = first.copy()
    d["bits_removed"] = 8 - d["quant"].map(BITS)   # 0 = Q8_0, so main effects are read at the baseline
    d["log2depth"] = np.log2(d["depth"] / 8192)
    d["item"] = d["depth"].astype(str) + "_" + d["character"]
    groups = pd.factorize(d["item"])[0]
    m = smf.ols("score_mean ~ bits_removed * log2depth", data=d).fit(cov_type="cluster", cov_kwds={"groups": groups})
    m_len = smf.ols("score_mean ~ bits_removed * log2depth + response_tokens", data=d).fit(
        cov_type="cluster", cov_kwds={"groups": groups})
    return m, m_len


def weighted_kappa(a, b, k=5):
    a, b = np.asarray(a) - 1, np.asarray(b) - 1
    obs = np.zeros((k, k))
    for i, j in zip(a, b):
        obs[i, j] += 1
    obs /= obs.sum()
    exp = np.outer(obs.sum(1), obs.sum(0))
    w = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    denom = (w * exp).sum()
    return 1 - (w * obs).sum() / denom if denom else float("nan")


def judge_consistency(judged):
    repeats = judged[judged["repeat"]]
    if repeats.empty:
        return None
    pairs = repeats.merge(judged[~judged["repeat"]], on="trial_id", suffixes=("_2", "_1"))
    rows = []
    for c in [*CRITERIA, "mean"]:
        a, b = pairs[f"score_{c}_1"], pairs[f"score_{c}_2"]
        if c == "mean":
            rows.append({"criterion": "mean (5 criteria)", "n": len(pairs),
                         "mean_abs_diff": (a - b).abs().mean(), "spearman": stats.spearmanr(a, b).statistic})
        else:
            rows.append({"criterion": c, "n": len(pairs), "exact": (a == b).mean(),
                         "within_1": ((a - b).abs() <= 1).mean(), "kappa_qw": weighted_kappa(a, b)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures

def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_recall_by_depth(table, path):
    fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=200)
    style_axes(ax)
    depths = sorted(table["depth"].unique())
    x = np.arange(len(depths))
    offsets = np.linspace(-0.16, 0.16, len(QUANT_ORDER))
    for q, off in zip(QUANT_ORDER, offsets):
        r = table[table["quant"] == q].set_index("depth").loc[depths]
        ax.errorbar(x + off, r["accuracy"], yerr=[r["accuracy"] - r["ci_low"], r["ci_high"] - r["accuracy"]],
                    color=QUANT_COLOR[q], marker=QUANT_MARKER[q], markersize=6, linewidth=2, capsize=0,
                    elinewidth=1, markeredgecolor=SURFACE, markeredgewidth=1, label=q)
    ax.set_xticks(x, [depth_label(d) for d in depths])
    ax.set_xlabel("Context depth (tokens)", color=INK, fontsize=10)
    ax.set_ylabel("Recall accuracy", color=INK, fontsize=10)
    lo = math.floor((table["ci_low"].min() - 0.02) * 20) / 20
    ax.set_ylim(lo, 1.005)
    ax.legend(title="Quantization", fontsize=8, title_fontsize=8, frameon=False, ncol=5,
              loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def fig_recall_by_position(main, path):
    fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=200)
    style_axes(ax)
    for band_edge in (1 / 3, 2 / 3):
        ax.axvline(band_edge, color=GRID, linewidth=1, linestyle="--", zorder=0)
    for depth in sorted(main["depth"].unique()):
        sub = main[main["depth"] == depth]
        g = sub.groupby("probe_id").agg(pos=("actual_position", "mean"), acc=("correct", "mean")).sort_values("pos")
        ax.plot(g["pos"], g["acc"], color=DEPTH_COLOR[depth], marker=DEPTH_MARKER[depth], markersize=5,
                linewidth=2, markeredgecolor=SURFACE, markeredgewidth=1, label=depth_label(depth))
    pooled = main.groupby("probe_id").agg(pos=("actual_position", "mean"), acc=("correct", "mean"))
    for fid, r in pooled[pooled["acc"] < 0.9].iterrows():
        ax.annotate(fid, (r["pos"], 0.12), xycoords=("data", "axes fraction"), ha="left", va="bottom",
                    xytext=(6, 0), textcoords="offset points", color=INK_2, fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Fact position in the conversation (fraction of tokens)", color=INK, fontsize=10)
    ax.set_ylabel("Recall accuracy (all quants, seeds)", color=INK, fontsize=10)
    for x, name in ((1 / 6, "early"), (0.5, "middle"), (5 / 6, "late")):
        ax.text(x, 1.02, name, transform=ax.get_xaxis_transform(), ha="center", color=INK_2, fontsize=8)
    ax.legend(title="Depth", fontsize=8, title_fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def fig_persona(first, path):
    fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=200)
    style_axes(ax)
    x = np.arange(len(QUANT_ORDER))
    depths = sorted(first["depth"].unique())
    offsets = np.linspace(-0.12, 0.12, len(depths))
    for depth, off in zip(depths, offsets):
        sub = first[first["depth"] == depth]
        g = sub.groupby("quant")["score_mean"].agg(["mean", "std", "count"]).reindex(QUANT_ORDER)
        half = stats.t.ppf(0.975, g["count"] - 1) * g["std"] / np.sqrt(g["count"])
        ax.errorbar(x + off, g["mean"], yerr=half, color=DEPTH_COLOR[depth], marker=DEPTH_MARKER[depth],
                    markersize=6, linewidth=2, elinewidth=1, capsize=0, markeredgecolor=SURFACE,
                    markeredgewidth=1, label=depth_label(depth))
    ax.set_xticks(x, QUANT_ORDER)
    ax.set_xlabel("Quantization level (more compressed to the right)", color=INK, fontsize=10)
    ax.set_ylabel("Persona score (mean of 5 criteria, 1-5)", color=INK, fontsize=10)
    ax.set_ylim(max(1, math.floor(first["score_mean"].min()) - 0.1), 5.05)
    ax.legend(title="Depth", fontsize=8, title_fontsize=8, frameon=False, ncol=3,
              loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------- main

def section(title):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def run(cfg):
    run_name = cfg["run_name"]
    out_dir = ROOT / "results"
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    fmt = lambda x: f"{x:.3f}"  # noqa: E731

    scored = pd.DataFrame(read_jsonl(f"{cfg['paths']['scored']}/{run_name}.jsonl"))
    section(f"RECALL ({run_name})")
    sources = scored["score_source"].value_counts().to_dict()
    print("Score sources: " + ", ".join(f"{k}={v}" for k, v in sources.items()))
    resolved = scored[scored["correct"].notna()].astype({"correct": bool})
    if sources.get("unresolved"):
        print(f"WARNING: {sources['unresolved']} unresolved trials excluded")
    flagged = scored[scored["flag_reason"].notna() & (scored["condition"] == "main")]
    print(f"Main-condition trials flagged for adjudication: {len(flagged)}; "
          f"adjudicator ruled correct: {int((flagged['adjudicator_correct'] == True).sum())}")  # noqa: E712

    control = resolved[resolved["condition"] == "control"]
    print(f"\nControl (no facts, no cards; {control['quant'].iloc[0] if len(control) else '-'}): "
          f"{int(control['correct'].sum())}/{len(control)} correct")

    main = resolved[resolved["condition"] == "main"]
    by_depth, by_band = recall_tables(main)
    print("\nAccuracy by quant x depth [Wilson 95% CI]")
    print(pivot_acc(by_depth, "depth").to_string())
    print("\nAccuracy by quant x position band [Wilson 95% CI]")
    print(pivot_acc(by_band, "position_band")[["early", "mid", "late"]].to_string())
    overall = main.groupby("quant")["correct"].agg(["sum", "count"]).reindex(QUANT_ORDER)
    print("\nOverall by quant: " + ", ".join(f"{q} {int(r['sum'])}/{int(r['count'])} ({r['sum'] / r['count']:.3f})"
                                           for q, r in overall.iterrows()))
    by_d = main.groupby("depth")["correct"].agg(["sum", "count"])
    print("Overall by depth: " + ", ".join(f"{depth_label(d)} {int(r['sum'])}/{int(r['count'])} ({r['sum'] / r['count']:.3f})"
                                           for d, r in by_d.iterrows()))
    by_depth.to_csv(out_dir / f"{run_name}_recall_by_depth.csv", index=False)
    by_band.to_csv(out_dir / f"{run_name}_recall_by_band.csv", index=False)

    print("\nH1 paired test vs Q8_0 (items = depth x fact, 45 items; per-item accuracy over 5 seeds)")
    paired = recall_paired_tests(main)
    print(paired.to_string(index=False, float_format=fmt))
    paired.to_csv(out_dir / f"{run_name}_recall_paired_tests.csv", index=False)

    facts = per_fact_table(main)
    print("\nAccuracy per fact (all depths and seeds)")
    print(facts.to_string(float_format=lambda x: f"{x:.2f}"))
    facts.to_csv(out_dir / f"{run_name}_recall_by_fact.csv")

    m1, m2, informative = recall_models(main)
    print(f"\nConditional logistic regression stratified by fact; informative facts: {informative}")
    print("Odds ratios vs Q8_0 and vs 8K")
    print(odds_table(m1).to_string(float_format=fmt))
    print("\nTrend: bits removed (0 = Q8_0 .. 5 = Q3_K_M) x log2(depth/8K); H3 = interaction term")
    print(odds_table(m2).to_string(float_format=fmt))
    print("Note: seeds are treated as independent within a fact here; the paired item-level test above "
          "is the conservative check.")

    fig_recall_by_depth(by_depth, fig_dir / f"{run_name}_recall_by_depth.png")
    fig_recall_by_position(main, fig_dir / f"{run_name}_recall_by_position.png")

    judged_path = ROOT / cfg["paths"]["judged"] / f"{run_name}.jsonl"
    if not judged_path.exists():
        print("\n(no persona judgments yet)")
        return
    judged = pd.DataFrame(read_jsonl(f"{cfg['paths']['judged']}/{run_name}.jsonl"))
    first = judged[~judged["repeat"]]
    section(f"PERSONA ({run_name}): {len(first)} judged trials, {int(judged['repeat'].sum())} repeats")
    flags = first[["target_absent", "broke_character"]].sum()
    print(f"Flags: target absent {int(flags['target_absent'])}, broke character {int(flags['broke_character'])}")
    t = persona_summary(first, ("quant", "depth"))
    print("\nMean scores by quant x depth\n" + t.to_string(index=False))
    t.to_csv(out_dir / f"{run_name}_persona_summary.csv", index=False)
    print("\nMean scores by quant\n" + persona_summary(first, ("quant",)).to_string(index=False))
    print("\nMean scores by character\n" + persona_summary(first, ("character",)).to_string(index=False))
    print("\nMean scores by depth\n" + persona_summary(first, ("depth",)).to_string(index=False))

    dist = persona_distribution(first)
    print("\nScore distribution per criterion, share at 5, and eta^2 (share of variance explained) by factor")
    print(dist.to_string(index=False, float_format=fmt))
    dist.to_csv(out_dir / f"{run_name}_persona_distribution.csv", index=False)
    band = first["score_mean"].between(4.2, 4.8).mean()
    print(f"score_mean: range {first['score_mean'].min():.1f}-{first['score_mean'].max():.1f}, "
          f"{band:.0%} of trials in [4.2, 4.8], {int((first['score_mean'] == 5).sum())} at 5.0")

    # knowledge and speech are the two criteria off the ceiling, so they are also tested on their own
    for measure in ("score_mean", "score_distinctness", "score_knowledge", "score_speech"):
        pt = persona_tests(first, measure)
        print(f"\nH2 {measure}: each quant vs Q8_0, Mann-Whitney U (Holm within per-depth / pooled sets)")
        print(pt.to_string(index=False, float_format=fmt))
        pt.to_csv(out_dir / f"{run_name}_persona_tests_{measure}.csv", index=False)

    m, m_len = persona_trend(first)
    print("\nTrend OLS score_mean ~ bits_removed (0 = Q8_0 .. 5) * log2(depth/8K), SEs clustered by item (depth x character)")
    print(m.summary2().tables[1].to_string(float_format=fmt))
    rho = stats.spearmanr(first["response_tokens"], first["score_mean"])
    print(f"\nLength bias: Spearman(response tokens, score_mean) = {rho.statistic:.3f} (p = {rho.pvalue:.3g})")
    tok = first.groupby("quant")["response_tokens"].mean().reindex(QUANT_ORDER).round(1)
    print("Mean persona response tokens by quant: " + ", ".join(f"{q} {v}" for q, v in tok.items()))
    print("Trend model with response tokens as covariate:")
    print(m_len.summary2().tables[1].to_string(float_format=fmt))

    fig_persona(first, fig_dir / f"{run_name}_persona_by_quant.png")

    section("JUDGE VALIDATION")
    cons = judge_consistency(judged)
    if cons is not None:
        print("Persona judge self-consistency (re-judged in a fresh session)")
        print(cons.to_string(index=False, float_format=fmt))
    both = scored[scored["adjudicator_correct"].notna() & scored["override_correct"].notna()]
    if len(both):
        print(f"Recall adjudicator vs human: {(both['adjudicator_correct'] == both['override_correct']).mean():.0%} "
              f"agreement on {len(both)} trials")
    else:
        print("Recall adjudicator vs human: no human overrides yet")

    from human_validation import persona_agreement  # imports this module; import here to avoid a cycle
    human = persona_agreement(cfg)
    if human is None:
        print("Persona judge vs human: no grading workbook yet")
    else:
        m, table, by_quant = human
        print(f"\nPersona judge vs human (author, blind to judge scores, level and depth; {len(m)} items,"
              " one per level x depth x character)")
        print(table.to_string(index=False, float_format=fmt))
        print("Mean persona score by quant, both raters on the same items (descriptive only)")
        print(by_quant.to_string(float_format=fmt))
        table.to_csv(out_dir / f"{run_name}_persona_human_agreement.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/experiment.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    buf = io.StringIO()
    with redirect_stdout(buf):
        run(cfg)
    text = buf.getvalue()
    print(text)
    (ROOT / "results" / f"{cfg['run_name']}_report.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
