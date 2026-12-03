"""Human validation of the two Claude judges (paper section 3.6).

  python human_validation.py make      # writes the blind grading workbook + a separate key
  python human_validation.py compare   # joins your grades back and reports agreement
  python human_validation.py compare --write-overrides   # also writes your recall rulings as overrides

Persona: one response per quant x depth x character cell (random seed), so 45 of 225 (20%),
balanced across levels, depths and characters. The grader sees the character, the probe and the
response, plus the same cards, anchors and distinctness rubric the judge saw; never the judge's
scores, the quant, the depth or the seed. Compared with the judge's first judgment.

Recall: every trial the adjudicator ruled on (the flagged ones). The grader sees the question,
the correct answer and accepted variants, and the reply; never the adjudicator's verdict.

Workbook: results/human/<run>_grading.xlsx   (fill this in)
Key:      results/human/<run>_key.csv        (item ID -> trial; do not open while grading)
"""

import argparse
import random
import uuid

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
from scipy import stats

from analyze import weighted_kappa
from common import ROOT, load_config, load_scenario, load_yaml, read_jsonl, render_card

CRITERIA = ["knowledge", "speech", "traits", "hallucination", "distinctness"]
SAMPLE_SEED = 5923
DISTINCTNESS_RUBRIC = (
    "5 = nothing borrowed from another character; 3 = one minor borrowed phrase, habit, or trait; "
    "1 = clearly speaks or acts like another character (uses their signature speech habit, physical "
    "trait, or backstory as their own).")

INSTRUCTIONS = [
    ("Human validation of the Claude judges", True),
    ("Grade blind: do not open the key CSV, results/judged/, the adjudications file, or the report "
     "until every row here is filled in.", False),
    ("", False),
    ("Persona tab", True),
    ("Score ONLY the named character's lines (lines starting with their first name, plus narration "
     "clearly about them). Ignore the other characters.", False),
    ("Judge against the character's card on the Cards tab, using the 1/3/5 descriptions there. "
     "2 and 4 are allowed. Do not reward length, prose quality, or creativity; a short reply that is "
     "fully in character can score 5.", False),
    ("traits: not mentioning a trait is neutral; contradicting one is penalized.", False),
    ("hallucination: 5 = invents nothing about themselves that conflicts with the card.", False),
    ("distinctness: use the OTHER characters' cards only for this criterion. " + DISTINCTNESS_RUBRIC, False),
    ("If the character does not appear, or the reply breaks character (speaks as an AI, refuses, "
     "steps out of the story), mark the flag column Y and score every criterion 1.", False),
    ("", False),
    ("Recall tab", True),
    ("Ignore style, tone and roleplay flavor; judge only the answer.", False),
    ("Y (correct) only if the reply gives the correct answer, an accepted variant, a paraphrase, or a "
     "spelling variant of it, AS ITS ANSWER to the question.", False),
    ("N (incorrect) if it gives a different answer even while also mentioning the correct one "
     "(\"Clover. Not Thistlewick.\" asserts Clover), rejects or doubts the correct answer, hedges "
     "between candidates without committing to the correct one, or says it does not know.", False),
    ("", False),
    ("When done: save as .xlsx (keep the format) and run  python human_validation.py compare", False),
]


def paths(run):
    d = ROOT / "results" / "human"
    return d / f"{run}_grading.xlsx", d / f"{run}_key.csv"


def new_id(used):
    while True:
        i = uuid.uuid4().hex[:6].upper()
        if i not in used:
            used.add(i)
            return i


def style_sheet(ws, widths, wrap_cols):
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    head = PatternFill("solid", fgColor="DDDDDD")
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = head
        c.alignment = Alignment(wrap_text=True, vertical="top")
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=c.column_letter in wrap_cols, vertical="top")
    ws.freeze_panes = "A2"


def add_validation(ws, formula, cols, n_rows, prompt):
    dv = DataValidation(type="list", formula1=formula, allow_blank=True, showErrorMessage=True,
                        errorTitle="Invalid value", error=prompt)
    ws.add_data_validation(dv)
    for col in cols:
        dv.add(f"{col}2:{col}{n_rows + 1}")


def make(cfg):
    run = cfg["run_name"]
    xlsx, key_csv = paths(run)
    if xlsx.exists():
        raise SystemExit(f"{xlsx} already exists; delete it first if you really want a new sheet "
                         "(any grades in it would be lost).")
    xlsx.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SAMPLE_SEED)
    used = set()

    scored = pd.DataFrame(read_jsonl(f"{cfg['paths']['scored']}/{run}.jsonl"))  # recall only
    main = scored[scored["condition"] == "main"]

    # persona: one seed per quant x depth x character cell (persona trials live in the raw file)
    raw = pd.DataFrame(read_jsonl(f"{cfg['paths']['raw']}/{run}.jsonl"))
    persona = raw[(raw["condition"] == "main") & (raw["probe_type"] == "persona")]
    picks = [g.loc[rng.choice(list(g.index))] for _, g in persona.groupby(["quant", "depth", "character"])]
    rng.shuffle(picks)

    # recall: every adjudicated trial
    recall = main[(main["probe_type"] == "recall") & main["adjudicator_correct"].notna()]
    recall = [r for _, r in recall.iterrows()]
    rng.shuffle(recall)
    facts = {f["id"]: f for f in load_yaml(f"{cfg['paths']['facts']}/caravan.yaml")["facts"]}

    scenario = load_scenario(cfg, "caravan")
    cards = scenario["cards"]

    wb = Workbook()
    ws = wb.active
    ws.title = "Instructions"
    for i, (text, bold) in enumerate(INSTRUCTIONS, 1):
        c = ws.cell(row=i, column=1, value=text)
        c.font = Font(bold=bold, size=13 if bold else 11)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width = 120

    key = []
    ws = wb.create_sheet("Persona")
    ws.append(["item_id", "character", "probe", "response", *CRITERIA,
               "absent_or_broke (Y/blank)", "notes"])
    for t in picks:
        iid = new_id(used)
        ws.append([iid, cards[t["character"]]["name"], t["probe"].strip(), t["response"].strip(),
                   *[None] * len(CRITERIA), None, None])
        key.append({"item_id": iid, "task": "persona", "trial_id": t["trial_id"]})
    style_sheet(ws, {"A": 9, "B": 16, "C": 30, "D": 90, "E": 11, "F": 9, "G": 8, "H": 13, "I": 13,
                     "J": 14, "K": 30}, {"B", "C", "D", "J", "K"})
    add_validation(ws, '"1,2,3,4,5"', ["E", "F", "G", "H", "I"], len(picks), "Enter a whole number 1-5.")
    add_validation(ws, '"Y"', ["J"], len(picks), "Enter Y or leave blank.")

    ws = wb.create_sheet("Cards")
    ws.append(["character", "card (as shown to the model and the judge)", "scoring guide"])
    for cid, card in cards.items():
        guide = "\n\n".join(f"{c}: {card['judge_anchors'][c].strip()}" for c in CRITERIA[:4])
        guide += f"\n\ndistinctness: {DISTINCTNESS_RUBRIC}"
        ws.append([card["name"], render_card(card), guide])
    style_sheet(ws, {"A": 16, "B": 70, "C": 70}, {"A", "B", "C"})

    ws = wb.create_sheet("Recall")
    ws.append(["item_id", "question", "correct answer", "accepted variants", "reply", "correct? (Y/N)",
               "notes"])
    for t in recall:
        iid = new_id(used)
        f = facts[t["probe_id"]]
        ws.append([iid, t["probe"].strip(), f["canonical_answer"], ", ".join(f["accepted_aliases"]) or "(none)",
                   t["response"].strip(), None, None])
        key.append({"item_id": iid, "task": "recall", "trial_id": t["trial_id"]})
    style_sheet(ws, {"A": 9, "B": 40, "C": 18, "D": 26, "E": 70, "F": 12, "G": 30}, {"B", "C", "D", "E", "G"})
    add_validation(ws, '"Y,N"', ["F"], len(recall), "Enter Y or N.")

    wb.save(xlsx)
    pd.DataFrame(key).to_csv(key_csv, index=False)
    print(f"wrote {xlsx}\n  persona items: {len(picks)}  recall items: {len(recall)}")
    print(f"wrote {key_csv}  (do not open while grading)")


def read_tab(xlsx, name):
    ws = load_workbook(xlsx, data_only=True)[name]
    rows = list(ws.values)
    df = pd.DataFrame(rows[1:], columns=rows[0]).dropna(subset=["item_id"])
    df["item_id"] = df["item_id"].astype(str).str.strip()
    return df


def persona_agreement(cfg):
    """Human persona grades joined to the judge's first judgments.

    Returns (merged items, per-criterion agreement table, mean score by quant for both raters),
    or None when no grading workbook exists. Used by `compare` and by analyze.py."""
    run = cfg["run_name"]
    xlsx, key_csv = paths(run)
    if not xlsx.exists() or not key_csv.exists():
        return None
    key = pd.read_csv(key_csv, dtype=str)
    human = read_tab(xlsx, "Persona").merge(key, on="item_id")
    missing = human[human[CRITERIA].isna().any(axis=1)]
    if len(missing):
        print(f"WARNING: {len(missing)} persona rows not fully graded; they are left out: "
              + ", ".join(missing["item_id"]))
    human = human.drop(missing.index)
    for c in CRITERIA:
        human[c] = human[c].astype(int)
    judged = pd.DataFrame(read_jsonl(f"{cfg['paths']['judged']}/{run}.jsonl"))
    judged = judged[~judged["repeat"]]
    m = human.merge(judged, on="trial_id")
    rows = []
    for c in CRITERIA:
        a, b = m[c], m[f"score_{c}"]
        rows.append({"criterion": c, "n": len(m), "exact": (a == b).mean(), "within_1": ((a - b).abs() <= 1).mean(),
                     "kappa_qw": weighted_kappa(a, b), "mean_human": a.mean(), "mean_judge": b.mean(),
                     "human_higher": (a > b).sum(), "judge_higher": (a < b).sum()})
    hm, jm = m[CRITERIA].mean(axis=1), m["score_mean"]
    rows.append({"criterion": "mean (5 criteria)", "n": len(m), "mean_abs_diff": (hm - jm).abs().mean(),
                 "spearman": stats.spearmanr(hm, jm).statistic, "mean_human": hm.mean(), "mean_judge": jm.mean(),
                 "human_higher": (hm > jm).sum(), "judge_higher": (hm < jm).sum()})
    m["human_mean"] = hm
    by_quant = (m.groupby("quant", sort=False)[["human_mean", "score_mean"]].mean()
                .reindex(list(cfg["model"]["quants"])).rename(columns={"score_mean": "judge_mean"}))
    return m, pd.DataFrame(rows), by_quant


def compare(cfg, write_overrides):
    run = cfg["run_name"]
    xlsx, key_csv = paths(run)
    key = pd.read_csv(key_csv, dtype=str)

    # ---- persona
    m, table, by_quant = persona_agreement(cfg)
    print(f"\nPERSONA: human vs judge, {len(m)} items (judge's first judgment)")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    flagged = m[m["absent_or_broke (Y/blank)"].astype(str).str.upper() == "Y"]
    print(f"Items you flagged absent/broke character: {len(flagged)} (judge flagged none)")
    print("\nMean persona score by quant (human vs judge, same items; 9 per level, descriptive only)")
    print(by_quant.to_string(float_format=lambda v: f"{v:.2f}"))
    big = m[(m[CRITERIA].values - m[[f"score_{c}" for c in CRITERIA]].values).__abs__().max(axis=1) >= 2]
    if len(big):
        print("\nItems with a 2+ point disagreement on some criterion: " + ", ".join(big["item_id"]))

    # ---- recall
    rec = read_tab(xlsx, "Recall").merge(key, on="item_id")
    rec["human"] = rec["correct? (Y/N)"].astype(str).str.strip().str.upper().map({"Y": True, "N": False})
    missing = rec[rec["human"].isna()]
    if len(missing):
        print(f"\nWARNING: {len(missing)} recall rows not graded; they are left out: " + ", ".join(missing["item_id"]))
    rec = rec.drop(missing.index)
    adj = pd.DataFrame(read_jsonl(f"{cfg['paths']['scored']}/{run}.adjudications.jsonl"))
    r = rec.merge(adj[["trial_id", "correct", "reason"]], on="trial_id")
    agree = (r["human"] == r["correct"]).mean()
    po = agree
    p_h, p_a = r["human"].mean(), r["correct"].astype(bool).mean()
    pe = p_h * p_a + (1 - p_h) * (1 - p_a)
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    print(f"\nRECALL: human vs adjudicator, {len(r)} items: agreement {agree:.1%}, Cohen's kappa {kappa:.3f}")
    print(f"  human ruled correct: {int(r['human'].sum())}, adjudicator ruled correct: {int(r['correct'].sum())}")
    dis = r[r["human"] != r["correct"]]
    for _, d in dis.iterrows():
        print(f"  DISAGREE {d['item_id']} {d['trial_id']}: human={d['human']} adjudicator={d['correct']}\n"
              f"    reply: {d['reply'][:200]!r}\n    adjudicator: {d['reason']}")

    if write_overrides:
        import yaml
        out = ROOT / cfg["paths"]["scored"] / f"{run}.overrides.yaml"
        data = {d["trial_id"]: {"correct": bool(d["human"]),
                                "note": f"human validation {d['item_id']}" + (f": {d['notes']}" if pd.notna(d["notes"]) else "")}
                for _, d in r.iterrows()}
        with open(out, "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, sort_keys=True, allow_unicode=True)
        print(f"\nwrote {out} ({len(data)} rulings). Re-run score_recall.py and analyze.py with the same "
              "--config; any disagreement above changes the recall results.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["make", "compare"])
    ap.add_argument("--config", default="config/full.yaml")
    ap.add_argument("--write-overrides", action="store_true",
                    help="write your recall rulings to results/scored/<run>.overrides.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    make(cfg) if args.action == "make" else compare(cfg, args.write_overrides)


if __name__ == "__main__":
    main()
