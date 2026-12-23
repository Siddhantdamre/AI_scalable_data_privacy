"""python paper/build.py    Writes docs/paper.html from docs/results. Every measured number comes from those files."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "docs" / "results"
load = lambda f: json.loads((R / f).read_text())
S, H, VISITS = load("summary.json"), load("hospital.json"), load("visits.json")
PUSH = {(e, v): p for e, v, p in load("push.json")}
CHECK = load("push_check.json")
cell = lambda key, size: [r for r in S[key] if r["size"] == size]
G = lambda e, v: v * PUSH[e, v] / PUSH[e, 1]
sg = lambda x: f"{x:+.3f}".replace("-", "−")
MAIN, FULL = cell("sepsis_auc", 2000), cell("hospital_auc", 57214)
ONE = cell("sepsis_auc_patient", 2000)
CAP = [r["cap"]["gain"] for k in ("hospital_auc", "sepsis_auc") for r in S[k]]
rng = lambda v: f"{min(v):.3f} to {max(v):.3f}"
assert all(r[m]["low"] > 0 for r in MAIN for m in ("whole", "userwise", "cap")) and min(CAP) > 0
assert max(r["google"] - r["budget"] for r in CHECK) < 0

NAMES = dict(blocks="Blocks (ours)", userwise="Sample patients, use some rows", whole="Sample patients, use all rows",
             cap="Drop rows beyond <i>k</i>", even="Every row, weight ∝ 1/rows", taper="Every row, calibrated weight",
             flat="Blocks without the bonus")


def table(rows, note=""):
    head = "".join(f"<th>ε = {r['eps']}</th>" for r in rows)
    body = "<tr><td>" + NAMES["blocks"] + "</td>" + "".join(f"<td><b>{r['blocks']:.3f}</b></td>" for r in rows) + "</tr>"
    for m in ("userwise", "whole", "cap", "even", "taper", "flat"):
        body += f"<tr><td>{NAMES[m]}</td>" + "".join(
            f"<td>{r[m]['auc']:.3f}<small>{sg(r[m]['gain'])} [{sg(r[m]['low'])}, {sg(r[m]['high'])}]</small></td>" for r in rows) + "</tr>"
    body += "<tr class=ref><td>Row privacy only (promise not kept)</td>" + "".join(f"<td>{r['rows']:.3f}</td>" for r in rows) + "</tr>"
    body += "<tr class=ref><td>No privacy</td>" + "".join(f"<td>{r['plain']:.3f}</td>" for r in rows) + "</tr>"
    return f"<table><thead><tr><th>Method</th>{head}</tr></thead><tbody>{body}</tbody></table>"


def difference(size, key):
    return "".join(f"<td>{sg(r['userwise']['gain'])}<small>[{sg(r['userwise']['low'])}, {sg(r['userwise']['high'])}]</small></td>" for r in cell(key, size))


attack = "".join(f"<tr><td>{n}</td><td>{H['runs'][k]['claimed']:.2f}</td><td>{t}</td><td>{H['runs'][k]['proven']:.2f}</td>"
                 f"<td>{'<b>disproved</b>' if H['runs'][k]['disproved'] else 'not disproved'}</td>"
                 f"<td>{sum(H['runs'][k]['auc']) / 4:.3f}</td></tr>"
                 for k, n, t in (("correct", "Ordinary DP-SGD, patient with 1 visit", f"{VISITS['eps']['1']:.1f}"),
                                 ("visits4", "Ordinary DP-SGD, patient with 4 visits", f"{VISITS['eps']['4']:.1f}"),
                                 ("visits10", "Ordinary DP-SGD, patient with 10 visits", f"{VISITS['eps']['10']:.1f}"),
                                 ("one_visit", "Keep one visit per patient", f"{VISITS['eps']['1']:.1f}"),
                                 ("blocks10", "Blocks, patient with 10 visits", "2.0")))
tried = {n: {(r["size"], r["eps"], r["method"]): r for r in load(f"tuned_{n}.json")} for n in ("hospital", "sepsis")}
chosen = "".join(f"<tr><td>{'Sepsis' if n == 'sepsis' else 'Hospital'}, {size:,}</td>" + "".join(
    f"<td>{tried[n][size, e, 'blocks']['k'] if tried[n][size, e, 'blocks']['k'] < 99 else 'all'}</td>" for e in (1, 2, 4, 8)) + "</tr>"
    for n, size in (("hospital", 2000), ("hospital", 8000), ("hospital", 57214), ("sepsis", 500), ("sepsis", 2000)))
mean = lambda v: sum(v) / len(v)
g500, h2000 = mean([r["whole"]["gain"] for r in cell("sepsis_auc", 500)]), mean([r["whole"]["gain"] for r in cell("hospital_auc", 2000)])
full = max(abs(r["whole"]["gain"]) for r in FULL)
score = [
    ("Sepsis, 2,000 patients: blocks beat whole-patient sampling at all four ε, by about 0.03", "85%", f"Right. Average {sg(mean([r['whole']['gain'] for r in MAIN]))}", 1),
    ("… with the interval excluding zero at three or more", "70%", f"Right. {sum(r['whole']['low'] > 0 for r in MAIN)} of 4", all(r['whole']['low'] > 0 for r in MAIN)),
    ("Sepsis, 500 patients: average gain between 0 and 0.02, mostly not resolved", "55%", f"Right. {sg(g500)}", 0 <= g500 <= .02),
    ("Hospital, 2,000 patients: average gain about 0.008", "60%", f"<b>Wrong.</b> {sg(h2000)}: no gain", h2000 < .003),
    ("Hospital, all patients: within 0.003, no advantage", "95%", f"Right. Largest gap {full:.3f}", full < .003),
    ("Blocks beat dropping rows in all 20 settings", "85%", f"Right. {sum(g > 0 for g in CAP)} of 20", min(CAP) > 0),
    ("Removing the bonus costs at least 0.005 (sepsis, 2,000, ε = 8)", "70%", f"Right. {MAIN[3]['flat']['gain']:.3f}", MAIN[3]['flat']['gain'] >= .005),
    ("The attack does not disprove ε = 2 for blocks", "97%", f"Right. Proven: {H['runs']['blocks10']['proven']:.2f}", not H['runs']['blocks10']['disproved']),
]
assert all(s[3] for s in score), [s for s in score if not s[3]]
score = "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td></tr>" for a, b, c, _ in score)

REFS = [
    ("abadi", "M. Abadi et al. Deep learning with differential privacy. CCS 2016.", "https://arxiv.org/abs/1607.00133"),
    ("balle", "B. Balle, Y.-X. Wang. Improving the Gaussian mechanism for differential privacy. ICML 2018.", "https://arxiv.org/abs/1805.06530"),
    ("boenisch", "F. Boenisch et al. Have it your way: individualized privacy assignment for DP-SGD. NeurIPS 2023.", "https://arxiv.org/abs/2303.17046"),
    ("charles", "Z. Charles et al. Fine-tuning large language models with user-level differential privacy. 2024.", "https://arxiv.org/abs/2407.07737"),
    ("choquette", "C. A. Choquette-Choo, A. Ganesh, T. Steinke, A. Thakurta. Privacy amplification for matrix mechanisms. ICLR 2024.", "https://arxiv.org/abs/2310.15526"),
    ("chua", "L. Chua et al. Mind the privacy unit! User-level differential privacy for language model fine-tuning. COLM 2024.", "https://arxiv.org/abs/2406.14322"),
    ("dots", "V. Doroshenko et al. Connect the dots: tighter discrete approximations of privacy loss distributions. PETS 2022.", "https://arxiv.org/abs/2207.04380"),
    ("epasto", "A. Epasto, M. Mahdian, J. Mao, V. Mirrokni, L. Ren. Smoothly bounding user contributions in differential privacy. NeurIPS 2020.", "https://papers.nips.cc/paper/2020/hash/a0dc078ca0d99b5ebb465a9f1cad54ba-Abstract.html"),
    ("ganesh", "A. Ganesh. Tight group-level DP guarantees for DP-SGD with sampling via mixture of Gaussians mechanisms. 2024.", "https://arxiv.org/abs/2401.10294"),
    ("kato", "F. Kato et al. ULDP-FL: federated learning with across-silo user-level differential privacy. VLDB 2024.", "https://arxiv.org/abs/2308.12210"),
    ("mironov", "I. Mironov. Rényi differential privacy. CSF 2017.", "https://arxiv.org/abs/1702.07476"),
    ("reyna", "M. A. Reyna et al. Early prediction of sepsis from clinical data: the PhysioNet/Computing in Cardiology Challenge 2019. Critical Care Medicine 48, 2020.", "https://doi.org/10.1097/ccm.0000000000004145"),
    ("steinke", "T. Steinke, M. Nasr, M. Jagielski. Privacy auditing with one (1) training run. NeurIPS 2023.", "https://arxiv.org/abs/2305.08846"),
    ("strack", "B. Strack et al. Impact of HbA1c measurement on hospital readmission rates. BioMed Research International, 2014.", "https://doi.org/10.1155/2014/781670"),
    ("opacus", "A. Yousefpour et al. Opacus: user-friendly differential privacy library in PyTorch. 2021.", "https://arxiv.org/abs/2109.12298"),
]
number = {k: i + 1 for i, (k, *_) in enumerate(REFS)}


def cite(*keys):
    return "[" + ", ".join(f'<a href="#r{number[k]}">{number[k]}</a>' for k in sorted(keys, key=number.get)) + "]"


text = (ROOT / "paper" / "paper.template.html").read_text(encoding="utf-8")
values = dict(
    eps10=f"{VISITS['eps']['10']:.1f}", main_whole=rng([r["whole"]["gain"] for r in MAIN]), main_user=rng([r["userwise"]["gain"] for r in MAIN]),
    cap=rng(CAP), blocks8=f"{MAIN[3]['blocks']:.3f}", plain=f"{MAIN[3]['plain']:.3f}",
    one8=f"{-ONE[3]['userwise']['gain']:.3f}", one8ci=f"{sg(ONE[3]['userwise']['low'])} to {sg(ONE[3]['userwise']['high'])}",
    old=f"{H['runs']['visits10']['proven']:.1f}", new=f"{H['runs']['blocks10']['proven']:.1f}",
    g4_10=f"{G(4, 10):.1f}", g8_10=f"{G(8, 10):.1f}",
    flat=rng([r["flat"]["gain"] for r in MAIN]), fullwhole=f"{FULL[0]['whole']['auc']:.3f}", fullcap=f"{FULL[0]['cap']['auc']:.3f}", fullplain=f"{FULL[0]['plain']:.3f}",
    main_table=table(MAIN), full_table=table(FULL), attack=attack, score=score, chosen=chosen,
    diffs="".join(f"<tr><td>{n}</td>{difference(size, key)}</tr>" for n, size, key in (
        ("Sepsis, 2,000 patients, every hour", 2000, "sepsis_auc"), ("Sepsis, 2,000 patients, one hour each", 2000, "sepsis_auc_patient"),
        ("Sepsis, 500 patients, every hour", 500, "sepsis_auc"), ("Sepsis, 500 patients, one hour each", 500, "sepsis_auc_patient"),
        ("Hospital, 2,000 patients, every visit", 2000, "hospital_auc"), ("Hospital, 8,000 patients, every visit", 8000, "hospital_auc"),
        ("Hospital, 57,214 patients, every visit", 57214, "hospital_auc"))),
    refs="".join(f'<li id="r{number[k]}"><a href="{u}">{t}</a></li>' for k, t, u in REFS),
    **{"c_" + "_".join(k): cite(*k) for k in (("abadi",), ("steinke",), ("ganesh",), ("charles", "ganesh"), ("chua", "charles"), ("epasto",), ("boenisch",),
                                           ("kato",), ("dots",), ("balle",), ("mironov",), ("opacus",), ("reyna",), ("strack",), ("choquette", "ganesh"), ("charles",))})
for k, v in values.items():
    text = text.replace("{{" + k + "}}", v)
assert "{{" not in text, text[text.index("{{"):][:60]
(ROOT / "docs" / "paper.html").write_text(text, encoding="utf-8", newline="\n")
print("docs/paper.html written")
