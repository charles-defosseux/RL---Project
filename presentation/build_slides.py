"""Build presentation/slides.html (single offline file) from results/*.csv.

Chart values are read from the experiment results. The official test result (0% vs +21.1%) is the
already known figure and is hard-coded: the submission CSV and the test data are never opened here.
Run: uv run python presentation/build_slides.py
"""
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
exp, base = pd.read_csv(R / "experiments.csv"), pd.read_csv(R / "baselines.csv")
conf, conf_base = pd.read_csv(R / "confirmation.csv"), pd.read_csv(R / "confirmation_baselines.csv")
S = [f"val_share_pos_{p}" for p in ["-1", "0", "0.5", "1", "2"]]
for d in (exp, conf):
    d[S] = d[S].fillna(0)

INK, INK2, GRID, GRAY = "#191919", "#666666", "#e4e4e4", "#b4b4b4"
BLUE, ORANGE, RAMP = "#257de0", "#f47230", {"E1": "#84b9f3", "E2": "#257de0", "E3": "#0e3d7e"}


def sg(v, nd=0):
    """Signed number, half rounded away from zero, real minus sign, no "-0"."""
    q = np.floor(abs(v) * 10 ** nd + 0.5 + 1e-9) / 10 ** nd
    return (f"{q:.{nd}f}" if q == 0 else f"{'+' if v > 0 else '−'}{q:.{nd}f}")


def runs(name, df=exp):
    return df[df.name == name]


def ref(agent, df=base):
    return df[df.agent == agent].set_index("fold").portfolio_return


def mem(name):
    return np.log1p(runs(name).train_portfolio_return.clip(lower=-0.999)).median()


def passive(name, df=exp):
    return int((runs(name, df)[S].max(axis=1) >= 0.95).sum())


def gain(name, df=exp, b=base):
    return ((runs(name, df).groupby("fold").val_portfolio_return.mean() - ref("half long (0.5)", b)).mean()) * 100


# ------------------------------------------------------------------ SVG helpers
def txt(x, y, s, size=17, fill=INK2, anchor="start", weight=400):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{escape(str(s))}</text>'


def line(x1, y1, x2, y2, c=GRID, w=1):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-width="{w}"/>'


def svg(w, h, body, label):
    return f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{escape(label)}">{"".join(body)}</svg>'


def hbar(x, y, w, h, c, tip):
    r = min(4, w / 2)
    d = f"M{x},{y} H{x+w-r:.1f} Q{x+w:.1f},{y} {x+w:.1f},{y+r} V{y+h-r} Q{x+w:.1f},{y+h} {x+w-r:.1f},{y+h} H{x} Z"
    return f'<path class="hb" d="{d}" fill="{c}"><title>{escape(tip)}</title></path>' if w > 0.5 else ""


def vbar(x, y0, y1, w, c, tip):
    s = 1 if y1 > y0 else -1
    r = min(4, abs(y1 - y0) / 2)
    d = f"M{x:.1f},{y0:.1f} V{y1-s*r:.1f} Q{x:.1f},{y1:.1f} {x+r:.1f},{y1:.1f} H{x+w-r:.1f} Q{x+w:.1f},{y1:.1f} {x+w:.1f},{y1-s*r:.1f} V{y0:.1f} Z"
    return f'<path class="vb {"dn" if s > 0 else "up"}" d="{d}" fill="{c}"><title>{escape(tip)}</title></path>'


def legend(items, x=0, y=16):
    out = []
    for name, c in items:
        out += [f'<rect x="{x}" y="{y-12}" width="14" height="14" rx="3" fill="{c}"/>', txt(x + 20, y, name)]
        x += 44 + 8.2 * len(name)
    return out


def grouped(cats, series, w, h, fmt, ymin, ymax, ticks, label, label_all=True, bw=24):
    L, T, B = 62, 40, 34
    Y = lambda v: T + (ymax - v) / (ymax - ymin) * (h - T - B)
    out = legend([(n, c) for n, c, _ in series], L)
    for t in ticks:
        out += [line(L, Y(t), w, Y(t), "#999" if t == 0 else GRID), txt(L - 8, Y(t) + 6, sg(t), 16, anchor="end")]
    slot = (w - L) / len(cats)
    for i, c in enumerate(cats):
        x = L + slot * (i + .5) - (len(series) * (bw + 2) - 2) / 2
        for n, col, v in series:
            out.append(vbar(x, Y(0), Y(v[i]), bw, col, f"{c} – {n}: {fmt(v[i])}"))
            if label_all:
                out.append(txt(x + bw / 2, Y(v[i]) + (-7 if v[i] >= 0 else 20), fmt(v[i]), 16, INK, "middle", 600))
            x += bw + 2
        out.append(txt(L + slot * (i + .5), h - 6, c, 17, INK, "middle"))
    return svg(w, h, out, label)


def lines(series, w, h, ymin, ymax, ticks, label, fmt, end=True, xmax=500_000, xt=(0, 250_000, 500_000)):
    L, T, B, RR = 56, 14, 34, (104 if end else 30)
    X = lambda v: L + v / xmax * (w - L - RR)
    Y = lambda v: T + (ymax - v) / (ymax - ymin) * (h - T - B)
    out = []
    for t in ticks:
        out += [line(L, Y(t), w - RR, Y(t), "#999" if t == 0 else GRID), txt(L - 8, Y(t) + 6, f"{t:g}".replace("-", "−"), 16, anchor="end")]
    for t in xt:
        out.append(txt(X(t), h - 8, f"{t//1000}k" if t else "0", 16, anchor="middle"))
    for n, c, xs, ys, el in series:
        out.append(f'<polyline class="ln" pathLength="1" fill="none" stroke="{c}" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round" points="{" ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(xs, ys))}"/>')
        out += [f'<circle cx="{X(a):.1f}" cy="{Y(b):.1f}" r="9" fill="transparent"><title>{n}, step {a:,.0f}: {fmt(b)}</title></circle>' for a, b in zip(xs, ys)]
        out.append(f'<circle cx="{X(xs[-1]):.1f}" cy="{Y(ys[-1]):.1f}" r="5" fill="{c}" stroke="#fff" stroke-width="2" class="pt"/>')
        if end:
            out.append(txt(X(xs[-1]) + 10, Y(ys[-1]) + 6, el, 17, INK, weight=600))
    return svg(w, h, out, label)


# ------------------------------------------------------------------ slide 2: walk-forward
def walk_forward():
    w, h, L = 1120, 262, 78
    a, b = pd.Timestamp("2023-08-17"), pd.Timestamp("2026-09-17")
    X = lambda t: L + (pd.Timestamp(t) - a) / (b - a) * (w - L - 4)
    out = legend([("Training", "#b6d5f8"), ("Validation (1 month)", BLUE), ("Official test", ORANGE)], L)
    for k in range(6):
        y, vs = 36 + k * 27, pd.Timestamp("2026-02-17") + pd.DateOffset(months=k)
        ve = vs + pd.DateOffset(months=1)
        out += [txt(L - 10, y + 15, f"Fold {k+1}", 16, INK, "end"), f'<rect class="hb" style="--d:{k*0.08:.2f}s" x="{L}" y="{y}" width="{X(vs)-L-2:.1f}" height="18" rx="3" fill="#b6d5f8"/>',
                f'<rect class="pt" x="{X(vs):.1f}" y="{y}" width="{X(ve)-X(vs):.1f}" height="18" rx="3" fill="{BLUE}"/>']
    y = 36 + 6 * 27
    out += [txt(L - 10, y + 15, "Test", 16, INK, "end"), f'<rect class="pt" x="{X("2026-08-17"):.1f}" y="{y}" width="{X(b)-X("2026-08-17"):.1f}" height="18" rx="3" fill="{ORANGE}"/>']
    for d in ("2024-01-01", "2025-01-01", "2026-01-01"):
        out += [line(X(d), 34, X(d), 222, "#fff"), txt(X(d), 246, d[:4], 16, anchor="middle")]
    return svg(w, h, out, "Walk-forward split: six one-month validation folds before the official test")


# ------------------------------------------------------------------ slide 4
bl = runs("ppo_baseline")
baseline_chart = grouped([f"Fold {k}" for k in range(1, 7)],
                         [("PPO baseline (3-seed mean)", BLUE, (bl.groupby("fold").val_portfolio_return.mean() * 100).tolist()),
                          ("Market", GRAY, (ref("buy & hold") * 100).tolist())], 740, 400, lambda v: sg(v), -20, 20, (-20, -10, 0, 10, 20),
                         "Baseline and market return per fold, percent", bw=32)


# ------------------------------------------------------------------ slide 5
def curve(name, col, f):
    h = pd.concat([pd.read_csv(p) for p in sorted((R / "runs" / name).glob("*_history.csv"))]).dropna(subset=["val_portfolio_return"])
    g = h.groupby("timesteps")[col].apply(f)
    return g.index.tolist(), g.tolist()


four = [("Baseline", GRAY, "ppo_baseline"), ("E1 normalised", RAMP["E1"], "ppo_E1_norm"), ("E2 + indicators", RAMP["E2"], "ppo_E2_norm_ext"),
        ("E3 + 24 past returns", RAMP["E3"], "ppo_E3_norm_ext_lags24")]


def big(v):
    m = np.exp(v)
    return f"×{m/1e6:.0f}M" if m >= 1e6 else f"×{round(m, -2):,.0f}" if m >= 100 else f"×{m:.0f}"


tr = [(n, c, *curve(k, "train_portfolio_return", lambda s: np.median(np.log1p(s.clip(lower=-0.999)))), "") for n, c, k in four]
tr = [(n, c, x, y, big(y[-1])) for n, c, x, y, _ in tr]
va = [(n, c, *curve(k, "val_portfolio_return", lambda s: s.mean() * 100), "") for n, c, k in four]
train_chart = lines(tr, 550, 330, -1, 18, (0, 5, 10, 15), "Training log wealth", lambda v: f"{v:.1f}")
val_chart = lines(va, 520, 330, -12, 12, (-10, -5, 0, 5, 10), "Validation return", lambda v: f"{v:+.1f}%", end=False)
leg5 = svg(820, 24, legend([(n, c) for n, c, _ in four], 0, 17), "Legend")


# ------------------------------------------------------------------ slides 6 and 7
def bars(rows, w, xmax, fmt, L=330, step=46, col_title=None):
    out, h = [], 34 + step * len(rows)
    for i, (lab, v, c, extra) in enumerate(rows):
        y = 34 + i * step
        wd = v / xmax * (w - L - (190 if col_title else 70))
        out += [txt(L - 14, y + 17, lab, 18, INK, "end"), hbar(L, y, wd, 24, c, f"{lab}: {fmt(v)}"), txt(L + wd + 10, y + 18, fmt(v), 18, INK, weight=600)]
        if extra is not None:
            out.append(txt(w - 4, y + 18, extra, 18, INK, "end"))
    if col_title:
        out.append(txt(w - 4, 16, col_title, 16, INK2, "end"))
    out.append(line(L, 28, L, h - 12, "#999"))
    return svg(w, h, out, "Horizontal bars")


m6 = [("E2 (reference)", "ppo_E2_norm_ext", GRAY), ("E5 observation noise", "ppo_E5_obsnoise", GRAY), ("E7 no hour/day features", "ppo_E7_nocal", GRAY),
      ("E4 trade penalty", "ppo_E4_tradepen", BLUE), ("E8 reward ×100", "ppo_E8_rewscale", BLUE), ("E6 small net + short training", "ppo_E6_small_short", BLUE)]
mem_chart = bars([(l, mem(k), c, sg(runs(k).val_n_position_changes.mean()).lstrip("+")) for l, k, c in m6], 1010, 8, lambda v: f"{v:.1f}", col_title="Trades / month")
p7 = [("E4 penalty alone", "ppo_E4_tradepen"), ("E6 small + short alone", "ppo_E6_small_short"), ("E8 reward ×100 alone", "ppo_E8_rewscale"), ("A1 = E4 + E6", "ppo_A1_E4E6"),
      ("A2 = E4 + E8", "ppo_A2_E4E8"), ("A3 = E6 + E8", "ppo_A3_E6E8"), ("E9 = all three", "ppo_E9_combo")]
pas_chart = bars([(l, passive(k), BLUE if "E9" in l else GRAY, None) for l, k in p7], 690, 18, lambda v: f"{v:.0f}", L=230, step=48)

# ------------------------------------------------------------------ slide 8
g_sel = [gain("ppo_A2_E4E8"), gain("ppo_E9_combo")]
g_new = [gain("confirm_A2_E4E8", conf, conf_base), gain("confirm_E9", conf, conf_base)]
conf_chart = grouped(["A2 (E4 + E8)", "E9 (submitted)"], [("Selection months", BLUE, g_sel), ("New months", ORANGE, g_new)], 560, 370,
                     lambda v: sg(v, 1), -3, 5, (-2, 0, 2, 4), "Gain versus always 0.5, percentage points", bw=54)

# ------------------------------------------------------------------ slide 9
fh = pd.read_csv(ROOT / "models/final_E9/training_history.csv").dropna(subset=["train_portfolio_return"])
cash = lines([("Final agent", BLUE, fh.timesteps.tolist(), (fh.train_share_pos_0 * 100).tolist(), f"{fh.train_share_pos_0.iloc[-1]*100:.1f}%")], 600, 300, 0, 105, (0, 25, 50, 75, 100),
             "Share of training time in cash", lambda v: f"{v:.1f}%", xmax=150_000, xt=(0, 50_000, 100_000, 150_000))

# ------------------------------------------------------------------ appendix tables
rows = []
for n, r in exp.groupby("name", sort=False):
    f = r.groupby("fold").val_portfolio_return.mean()
    d = f - ref("half long (0.5)")
    rows.append((n, f.mean() * 100, d.mean() * 100, d.mean() / (d.std() / 6 ** .5), int((f > ref("cash")).sum()), r.val_max_drawdown.mean() * 100, passive(n), mem(n)))
N_CFG = len(rows)


def table(head, body, cls=""):
    return f'<table class="{cls}"><thead><tr>{"".join(f"<th>{h}</th>" for h in head)}</tr></thead><tbody>' + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in body) + "</tbody></table>"


H = ["Configuration", "Return %", "vs 0.5 (pts)", "t", "Folds > cash", "Drawdown %", "Passive /18", "Memor."]
fmt_row = lambda r: (r[0].replace("ppo_", "").replace("_", " "), sg(r[1], 1), sg(r[2], 1), sg(r[3], 1), f"{r[4]}/6", f"{r[5]:.1f}", r[6], f"{r[7]:.1f}")
half_n = (N_CFG + 1) // 2
all_tables = f'<div class="cols">{table(H, map(fmt_row, rows[:half_n]), "small")}{table(H, map(fmt_row, rows[half_n:]), "small")}</div>'
tune = table(H, [fmt_row(r) for r in rows if r[0].startswith("ppo_E9") or r[0].startswith("ppo_E1") and r[0][5:7] in {"10", "11", "12", "13", "14", "15", "16", "17"}], "mid")
dq = table(["", "PPO baseline", "DQN D0", "PPO E9", "DQN D1 (E9 env.)"], [
    ("Mean validation return", *[f"{sg(runs(n).val_portfolio_return.mean()*100, 1)}%" for n in ("ppo_baseline", "dqn_D0_baseline", "ppo_E9_combo", "dqn_D1_E9env")]),
    ("Std across seeds", *[f"{runs(n).groupby('fold').val_portfolio_return.std().mean()*100:.1f}%" for n in ("ppo_baseline", "dqn_D0_baseline", "ppo_E9_combo", "dqn_D1_E9env")]),
    ("Memorisation (log train wealth)", *[f"{mem(n):.1f}" for n in ("ppo_baseline", "dqn_D0_baseline", "ppo_E9_combo", "dqn_D1_E9env")]),
    ("Passive runs /18", *[passive(n) for n in ("ppo_baseline", "dqn_D0_baseline", "ppo_E9_combo", "dqn_D1_E9env")])], "mid")


def box(x, y, w, t, s):
    return f'<rect x="{x}" y="{y}" width="{w}" height="104" rx="10" fill="#f4f7fb" stroke="#b6d5f8"/>' + txt(x + w / 2, y + 44, t, 23, INK, "middle", 700) + txt(x + w / 2, y + 76, s, 17, INK2, "middle")


def arrow(x1, y1, x2, y2):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{INK2}" stroke-width="2" marker-end="url(#a)"/>'


loop = svg(1120, 300, ['<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="#666"/></marker></defs>',
    box(30, 98, 300, "Agent", "neural network policy"), box(790, 98, 300, "Trading environment", "BTC/USDT, hourly"),
    arrow(330, 122, 788, 122), txt(560, 80, "Action: position −1, 0, 0.5, 1 or 2", 20, INK, "middle", 600), txt(560, 106, "short · cash · half long · long · 2× leverage", 17, INK2, "middle"),
    arrow(790, 180, 332, 180), txt(560, 214, "State: market features + current position", 20, INK, "middle", 600), txt(560, 242, "Reward: log return of the portfolio, after fees", 20, INK, "middle", 600)], "Agent and environment loop")

C, A = "Charles Defosseux", "Amandine Barcelo"
tr_end = {n: t[4] for n, t in zip(("base", "E1", "E2", "E3"), tr)}
sh = bl[S].mean() * 100
slides = [
 ("Can an RL agent trade BTC hourly?", C, loop + '<div class="facts"><div><b>0.01%</b> fee per trade</div><div><b>0.0003%</b> borrowing cost per hour</div><div><b>1 month</b> official test: Aug 17 – Sep 16, 2026</div></div><p class="names">Charles Defosseux &amp; Amandine Barcelo · Deep Reinforcement Learning project</p>'),
 ("How we tried not to fool ourselves", C, walk_forward() + '<div class="cards"><div><b>3 years</b>of hourly data, so the agent sees several market regimes</div><div><b>6 folds</b>of one month, always trained on the past only</div><div><b>3 seeds</b>per fold: 18 runs for every configuration</div><div><b>Simple references</b>cash, buy &amp; hold, always 0.5</div></div>'),
 ("Why PPO, with Double DQN as comparison", A, f'<div class="cols"><div class="panel"><h3>PPO <span>main algorithm</span></h3><ul><li>Discrete positions: softmax policy</li><li>Clipping limits each policy update</li><li>GAE reduces advantage variance</li><li>Entropy bonus keeps exploration alive</li></ul></div><div class="panel"><h3>Double DQN <span>comparison</span></h3><ul><li>Off-policy: replay buffer reuses data</li><li>Double estimator limits overestimation</li><li>With our final PPO settings: memorisation <b>{mem("dqn_D1_E9env"):.1f}</b> against <b>{mem("ppo_E9_combo"):.1f}</b></li></ul></div></div><p class="note"><b>Caution.</b> Settings were tuned for PPO, and our final PPO agent rarely trades. This motivates our choice; it does not prove PPO is better. Memorisation = log of final wealth on the training data.</p>'),
 ("Baseline: a long bet, not a skill", A, f'<div class="cols wide"><div><p class="ct">Return on each validation month (%)</p>{baseline_chart}</div><div class="side"><div class="stat"><b>{sh.iloc[4]:.0f}%</b>of the time in 2× leverage</div><div class="stat"><b>{sh.iloc[0]:.0f}%</b>of the time short</div><div class="stat"><b>{sg(bl.val_portfolio_return.mean()*100, 1)}%</b>mean return, standard deviation {bl.val_portfolio_return.std()*100:.0f}% across runs</div></div></div>'),
 ("More information made it memorise", C, f'{leg5}<div class="cols"><div><p class="ct">Training: log of final wealth (median)</p>{train_chart}</div><div><p class="ct">Validation: return, % (mean of 18 runs)</p>{val_chart}</div></div><p class="note">E3 multiplies wealth by about <b>{tr_end["E3"][1:]}</b> on training data, but validation averages <b>{sg(va[3][3][-1], 1)}%</b>. We ruled out a feature leak.</p>'),
 ("What reduced memorisation, and what did not", C, f'<p class="ct">Memorisation: log of final wealth on training data (lower = less memorised)</p>{mem_chart}<p class="note">These changes altered <b>behaviour</b>. None gave a statistically established return gain.</p>'),
 ("E9 looked stable: it was mostly passive", A, f'<div class="cols wide"><div><p class="ct">Runs holding one position ≥ 95% of the month (out of 18)</p>{pas_chart}</div><div class="side"><div class="stat"><b>Fold 3</b>3 seeds, 3 frozen positions: cash, 0.5, 1</div><div class="stat"><b>3 hours</b>explain 88–107% of E9’s gain on its best fold</div><div class="stat"><b>Over-regularised</b>passivity needs all three changes together</div></div></div>'),
 ("The gains did not replicate", A, f'<div class="cols wide"><div><p class="ct">Gain versus always holding 0.5 (percentage points)</p>{conf_chart}</div><div class="side"><h3>A2: three criteria fixed beforehand</h3><table class="crit"><tr><td>Mean gain above 0</td><td>✓ {sg(g_new[0], 1)}</td></tr><tr><td>Positive on at least 4 of 6 months</td><td>✗ 3 of 6</td></tr><tr><td>At most 4 passive runs</td><td>✓ 0</td></tr></table><p class="small-note">A2 was the best t-value of {N_CFG} configurations: p ≈ 0.01, but ≈ 0.25 after Bonferroni.<br><br>Done after the test had been seen, without using test data. New months: Aug 2025 – Feb 2026.</p></div></div>'),
 ("Official test: 0% vs +21.1%", C, f'<div class="cols"><div><div class="hero"><div><b>≈ 0%</b>our agent</div><div><b>+21.1%</b>market</div></div><ul class="big"><li>The final agent <b>collapsed to cash</b></li><li>Already seen in <b>2 of 18</b> E9 runs before the test</li><li>One seed, and no behaviour check: <b>our mistake</b></li><li>Not replaced: any new choice would be influenced by the test</li></ul></div><div><p class="ct">Final agent: time in cash on its own training data (%)</p>{cash}</div></div>'),
 ("What we learned", A, '<div class="three"><div class="panel"><h3>Established</h3><ul><li>The baseline bets on a rising market</li><li>Richer states increase memorisation</li><li>E4, E6 and E8 reduce it, but together make the agent passive</li></ul></div><div class="panel"><h3>Not established</h3><ul><li>A return advantage that replicates</li><li>An ability to avoid crashes</li></ul></div><div class="panel"><h3>Next time</h3><ul><li>Penalise passivity when selecting</li><li>Read every run, not only means</li><li>Several seeds and a behaviour check before the test</li><li>Keep confirmation months from day one</li></ul></div></div><p class="note"><b>Our changes clearly altered the agent’s behaviour, but we found no return advantage that replicates. Checking our own claims is what showed us.</b></p>'),
]
appendix = [
 ("Appendix 1 · Hyperparameters", table(["", "PPO baseline", "PPO E9 (submitted)", "Double DQN D0"], [("Network", "2×128, Tanh", "2×32, Tanh", "2×64, ReLU"), ("Training steps", "500,000", "150,000", "500,000"), ("Learning rate / γ", "3e-4 / 0.99", "3e-4 / 0.99", "1e-4 / 0.99"), ("Features", "5 raw", "21, z-scored on train", "5 raw"), ("Trade penalty / reward scale", "0 / 1", "0.1% / 100", "0 / 1"), ("Algorithm", "clip 0.2, λ 0.95, β 0.01, 10 epochs, batch 64", "same", "buffer 50k, target every 250, ε 1 → 0.01, batch 64")], "mid")),
 (f"Appendix 2 · All {N_CFG} configurations", all_tables + '<p class="small-note">6 folds × 3 seeds. Memor. = median log of final wealth on training data. Only A1 and A2 reach |t| &gt; 2.4 on the positive side; no correction applied.</p>'),
 ("Appendix 3 · PPO and Double DQN", dq + '<p class="note">Possible reasons, <b>not tested</b>: each training hour reused about 380 times by DQN against about 60 by PPO; argmax picks extreme positions; Q-value overestimation.</p>'),
 ("Appendix 4 · Data leakage check", '<ul class="big"><li>Remove the future, recompute features: <b>difference exactly 0</b> for the 5, 21 and 45 feature sets</li><li>Normalisation statistics come from the training period only</li><li>Every fold trains strictly before its validation month</li><li>The submitted model was retrained from a fresh copy: <b>identical weights</b></li></ul>'),
 ("Appendix 5 · Tuning around E9", tune + '<p class="small-note">Differences are within the noise. 10 to 18 runs out of 18 are passive in this neighbourhood.</p>'),
]
CSS = """*{box-sizing:border-box}html,body{margin:0;height:100%;background:#dfe3e8;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;color:#191919;overflow:hidden}
#stage{position:absolute;left:50%;top:50%;width:1280px;height:720px;transform-origin:0 0}
section{position:absolute;inset:0;background:#fff;padding:44px 64px 52px;display:none;flex-direction:column}section.on{display:flex}
h1{font-size:40px;line-height:1.15;margin:0 0 24px;letter-spacing:-.01em;font-weight:700}h3{font-size:24px;margin:0 0 14px}h3 span{font-weight:400;color:#666;font-size:18px;margin-left:8px}
.body{flex:1;display:flex;flex-direction:column;justify-content:center;min-height:0}.foot{position:absolute;left:64px;right:64px;bottom:18px;display:flex;justify-content:space-between;font-size:15px;color:#666}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:36px;align-items:center}.cols.wide{grid-template-columns:auto 1fr}.three{display:grid;grid-template-columns:1fr 1fr 1fr;gap:24px}
.panel{background:#f4f7fb;border-radius:10px;padding:26px 28px;height:100%}ul{margin:0;padding-left:22px;font-size:21px;line-height:1.42}li{margin-bottom:9px}ul.big{font-size:23px}
.note{font-size:21px;line-height:1.42;margin:24px 0 0;padding:16px 22px;background:#f4f7fb;border-radius:10px}.small-note{font-size:17px;line-height:1.4;color:#555;margin:16px 0 0}.ct{font-size:18px;color:#555;margin:0 0 8px}
.facts,.cards{display:grid;gap:20px;margin-top:26px}.facts{grid-template-columns:1fr 1fr 1.5fr;font-size:20px}.facts div{border-top:2px solid #b6d5f8;padding-top:12px}.cards{grid-template-columns:repeat(4,1fr);font-size:19px;line-height:1.36}.cards b{display:block;font-size:25px;margin-bottom:6px}.cards div{border-top:2px solid #b6d5f8;padding-top:12px}
.names{font-size:20px;color:#555;margin:28px 0 0}.side{display:flex;flex-direction:column;gap:22px}.stat{font-size:19px;line-height:1.36;color:#555;border-top:2px solid #b6d5f8;padding-top:12px}.stat b{display:block;font-size:32px;color:#191919;line-height:1.2}
.hero{display:flex;gap:52px;margin-bottom:26px;font-size:20px;color:#555}.hero b{display:block;font-size:58px;color:#191919;line-height:1.1}
table{border-collapse:collapse;font-size:18px;width:100%}th,td{text-align:right;padding:9px 10px;border-bottom:1px solid #e4e4e4;font-variant-numeric:tabular-nums}th{font-weight:600;color:#555}th:first-child,td:first-child{text-align:left}.small{font-size:13px;align-self:start}.small td,.small th{padding:6px 4px}.mid{font-size:17px}.crit td{font-size:19px}.crit td:last-child{white-space:nowrap;font-weight:600}
svg{display:block;max-width:100%;height:auto;font-family:inherit}
#toast{position:fixed;left:50%;bottom:28px;transform:translateX(-50%);background:#191919;color:#fff;padding:9px 18px;border-radius:8px;font-size:16px;opacity:0;transition:opacity .2s;pointer-events:none}#toast.show{opacity:1}
@keyframes rise{from{opacity:0;transform:translateY(14px)}}@keyframes fade{from{opacity:0}}@keyframes growx{from{transform:scaleX(0)}}@keyframes growy{from{transform:scaleY(0)}}@keyframes draw{from{stroke-dashoffset:1}to{stroke-dashoffset:0}}
@media screen{
.anim section.on h1{animation:fade .35s ease-out both}
.anim section.on .body>*{animation:rise .45s ease-out .12s both}.anim section.on .body>.facts,.anim section.on .body>.cards{animation-delay:.3s}.anim section.on .body>.note,.anim section.on .body>.names{animation-delay:.6s}
.anim section.on .stat,.anim section.on .cards>div,.anim section.on .three>div,.anim section.on .body>.cols>.panel,.anim section.on li,.anim section.on .crit tr{animation:rise .4s ease-out both}
.anim section.on :is(.stat,.cards>div,.three>div,.panel,li,.crit tr):nth-child(1){animation-delay:.25s}.anim section.on :is(.stat,.cards>div,.three>div,.panel,li,.crit tr):nth-child(2){animation-delay:.4s}.anim section.on :is(.stat,.cards>div,.three>div,.panel,li,.crit tr):nth-child(3){animation-delay:.55s}.anim section.on :is(.stat,.cards>div,.three>div,.panel,li,.crit tr):nth-child(4){animation-delay:.7s}
.anim section.on .hb{transform-box:fill-box;transform-origin:left;animation:growx .7s cubic-bezier(.2,.7,.2,1) calc(.2s + var(--d,0s)) both}
.anim section.on .vb{transform-box:fill-box;animation:growy .7s cubic-bezier(.2,.7,.2,1) .2s both}.anim section.on .vb.up{transform-origin:bottom}.anim section.on .vb.dn{transform-origin:top}
.anim section.on .ln{stroke-dasharray:1;animation:draw 1.2s ease-in-out .25s both}.anim section.on .pt{animation:fade .3s ease-out .9s both}.anim section.on .body svg text[font-weight="600"]{animation:fade .35s ease-out .8s both}}
@media print{@page{size:1280px 720px;margin:0}html,body{overflow:visible;height:auto;background:#fff}#stage{position:static;transform:none!important;height:auto}section{display:flex!important;position:relative;width:1280px;height:720px;page-break-after:always}}"""
JS = """const s=[...document.querySelectorAll('section')];let i=Math.min(s.length-1,Math.max(0,(parseInt(location.hash.slice(1))||1)-1));
const show=n=>{i=Math.max(0,Math.min(s.length-1,n));s.forEach((e,k)=>e.classList.toggle('on',k===i));history.replaceState(null,'','#'+(i+1))};
const fit=()=>{const k=Math.min(innerWidth/1280,innerHeight/720);document.getElementById('stage').style.transform=`scale(${k}) translate(-50%,-50%)`};
addEventListener('resize',fit);addEventListener('hashchange',()=>show((parseInt(location.hash.slice(1))||1)-1));
addEventListener('keydown',e=>{if(['ArrowRight','PageDown',' '].includes(e.key)){e.preventDefault();show(i+1)}else if(['ArrowLeft','PageUp'].includes(e.key)){e.preventDefault();show(i-1)}else if(e.key==='Home')show(0);else if(e.key==='End')show(s.length-1);else if(e.key==='f')document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen()});
const root=document.documentElement,toast=document.getElementById('toast');let tm;
const store=v=>{try{if(v===undefined)return localStorage.getItem('anim');localStorage.setItem('anim',v)}catch(e){return null}};
const saved=store();root.classList.toggle('anim',saved?saved==='on':!matchMedia('(prefers-reduced-motion: reduce)').matches);
addEventListener('keydown',e=>{if(e.key.toLowerCase()==='a'&&!e.metaKey&&!e.ctrlKey&&!e.altKey&&!e.repeat){const on=root.classList.toggle('anim');store(on?'on':'off');toast.textContent='Animations '+(on?'on':'off');toast.classList.add('show');clearTimeout(tm);tm=setTimeout(()=>toast.classList.remove('show'),1200)}});
fit();show(i);"""
out = []
for k, (t, who, body) in enumerate(slides, 1):
    out.append(f'<section><h1>{escape(t)}</h1><div class="body">{body}</div><div class="foot"><span>{who}</span><span>{k} / {len(slides)}</span></div></section>')
for t, body in appendix:
    out.append(f'<section><h1>{escape(t)}</h1><div class="body">{body}</div><div class="foot"><span>Backup</span><span></span></div></section>')
(ROOT / "presentation/slides.html").write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Deep RL Trading — BTC/USDT</title><style>{CSS}</style></head><body><div id="stage">{"".join(out)}</div><div id="toast" role="status"></div><script>{JS}</script></body></html>')
print(len(slides), "slides +", len(appendix), "appendix |", "gains", np.round(g_sel, 2), np.round(g_new, 4), "| train x", tr_end)
