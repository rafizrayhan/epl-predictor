"""Premier League predictor: download data, fit the model, save predictions, build docs/data.json.

Usage:  python predict.py            full daily run
        python predict.py --offline  use the files already in data/raw, save no snapshot
"""
import datetime as dt, io, json, re, sys, urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

ROOT = Path(__file__).resolve().parent
RAW, SNAP = ROOT / "data/raw", ROOT / "data/snapshots"
FD = "https://www.football-data.co.uk"
OPEN = "https://raw.githubusercontent.com/openfootball/football.json/master"
UK = ZoneInfo("Europe/London")

# Model settings, chosen on 2018/19 to 2020/21. See the README for one caveat.
HALF_LIFE = 365      # days for a match to lose half its weight
RIDGE = 0.5          # pulls ratings towards the league average
SHOT_MIX = 0.3       # 30% shots on target (scaled to goals), 70% goals
SIMS = 10_000
POINTS_ADJUST = {}   # e.g. {"Everton": -10} if the league deducts points

NAMES = {"Manchester United": "Man United", "Manchester City": "Man City", "Nottingham Forest": "Nott'm Forest",
         "Brighton & Hove Albion": "Brighton", "Wolverhampton Wanderers": "Wolves", "West Bromwich Albion": "West Brom",
         "Queens Park Rangers": "QPR", "Sheffield United": "Sheffield United", "Sheffield Wednesday": "Sheffield Weds",
         "Bristol City": "Bristol City"}

def short(name):
    name = re.sub(r"\bA?FC\b", "", name).strip()
    return NAMES.get(name) or re.sub(r" (United|City|Town|Hotspur|County|Rovers|Athletic|Albion|North End|Argyle|Wanderers)$", "", name)

# ---------------------------------------------------------------- data
def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "epl-predictor (github.com/rafizrayhan)"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()

def season_start(day):
    return day.year if day.month >= 7 else day.year - 1

def code(y):
    return f"{y % 100:02d}{(y + 1) % 100:02d}"

def read_csv(raw):
    try: text = raw.decode("utf-8-sig")
    except UnicodeDecodeError: text = raw.decode("latin-1")
    return pd.read_csv(io.StringIO(text), on_bad_lines="skip")

def parse_dates(s):
    s = s.astype(str)
    iso = s.str.match(r"\d{4}-")
    return pd.to_datetime(s.where(iso), format="%Y-%m-%d").fillna(
        pd.to_datetime(s.where(~iso), format="mixed", dayfirst=True))

def download(y, started=True):
    """Refresh this season; fill in odds for past seasons once."""
    for s in range(y - 8, y + 1):
        f = RAW / f"{code(s)}.csv"
        if s < y and f.exists():
            saved = read_csv(f.read_bytes())
            if {"AvgH", "BbAvH"} & set(saved.columns) and len(saved.dropna(subset=["FTHG"])) >= 380: continue
        try:
            raw = get(f"{FD}/mmz4281/{code(s)}/E0.csv")
            new = read_csv(raw)
            if not {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "HST", "AST"} <= set(new.columns):
                raise ValueError("unexpected columns")
            old = len(read_csv(f.read_bytes()).dropna(subset=["FTHG"])) if f.exists() else 0
            if len(new.dropna(subset=["FTHG"])) < old:
                raise ValueError("fewer results than the saved copy")
            f.write_bytes(raw)
        except Exception as e:
            if (s == y and started) or (s < y and not f.exists()): raise RuntimeError(f"Could not download season {code(s)}: {e}") from e
            print(f"Keeping saved copy of {code(s)}: {e}")
    try: (RAW / "fixtures.csv").write_bytes(get(f"{FD}/fixtures.csv"))
    except Exception as e: print(f"No fixtures file today: {e}")

def load(y):
    out = []
    for s in range(y - 8, y + 1):
        f = RAW / f"{code(s)}.csv"
        if s == y and not f.exists(): continue   # new season, no results published yet
        d = read_csv(f.read_bytes()).copy()
        for k in "HDA":
            d[f"o{k}"] = pd.to_numeric(d.get(f"Avg{k}", d.get(f"BbAv{k}", pd.Series(np.nan, d.index))), errors="coerce")
        d = d.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG"])
        d = d.assign(season=s, d=parse_dates(d.Date), Time=d.get("Time"))
        out.append(d[["season", "d", "Time", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "HST", "AST", "oH", "oD", "oA"]])
    d = pd.concat(out, ignore_index=True).rename(columns={"HomeTeam": "h", "AwayTeam": "a", "FTHG": "hg", "FTAG": "ag"})
    d["y"] = np.select([d.hg > d.ag, d.hg == d.ag], [0, 1], 2)
    return d.sort_values("d", kind="stable").reset_index(drop=True)

def schedule(y):
    f = ROOT / f"data/schedule_{y}.csv"
    if not f.exists():
        js = json.loads(get(f"{OPEN}/{y}-{(y + 1) % 100:02d}/en.1.json"))
        pd.DataFrame([dict(gw=int(re.search(r"\d+", m["round"])[0]), date=m["date"], time=m.get("time", "15:00"),
                           h=short(m["team1"]), a=short(m["team2"])) for m in js["matches"]]).to_csv(f, index=False)
    s = pd.read_csv(f)
    assert len(s) == 380 and s.h.nunique() == 20 and not s.duplicated(["h", "a"]).any(), "bad schedule"
    return s

def confirmed():
    """Dates and bookmaker odds for matches in the next few days."""
    f = RAW / "fixtures.csv"
    if not f.exists(): return {}
    d = read_csv(f.read_bytes())
    d = d[d["Div"] == "E0"] if "Div" in d else d.iloc[:0]
    if d.empty: return {}
    d = d.assign(d=parse_dates(d.Date))
    return {(r.HomeTeam, r.AwayTeam): (r.d, getattr(r, "Time", None), [getattr(r, f"Avg{k}", np.nan) for k in "HDA"])
            for r in d.itertuples()}

# ---------------------------------------------------------------- model
G = np.arange(11)
I, J = np.indices((11, 11))

def score_grid(lh, la, rho):
    """Dixon-Coles scoreline probabilities, shape (matches, 11, 11)."""
    lh, la = np.atleast_1d(lh), np.atleast_1d(la)
    m = poisson.pmf(G[None, :], lh[:, None])[:, :, None] * poisson.pmf(G[None, :], la[:, None])[:, None, :]
    m[:, 0, 0] *= 1 - lh * la * rho; m[:, 0, 1] *= 1 + lh * rho
    m[:, 1, 0] *= 1 + la * rho;      m[:, 1, 1] *= 1 - rho
    return m / m.sum((1, 2), keepdims=True)

def outcome(m):
    return np.stack([m[:, I > J].sum(1), m[:, I == J].sum(1), m[:, I < J].sum(1)], 1)

class Model:
    def __init__(self, teams):
        self.ix = {t: i for i, t in enumerate(teams)}; self.n = len(teams); self.p = np.zeros(2 * self.n + 2)

    def fit(self, tr, now):
        n = self.n
        w = .5 ** ((now - tr.d).dt.days.to_numpy() / HALF_LIFE)
        h, a = tr.h.map(self.ix).to_numpy(), tr.a.map(self.ix).to_numpy()
        gh, ga, sh, sa = (tr[c].to_numpy(float) for c in ("hg", "ag", "HST", "AST"))
        ok = ~(np.isnan(sh) | np.isnan(sa))
        conv = (w * (gh + ga))[ok].sum() / (w * (sh + sa))[ok].sum()
        x = np.where(ok, (1 - SHOT_MIX) * gh + SHOT_MIX * conv * np.nan_to_num(sh), gh)
        y = np.where(ok, (1 - SHOT_MIX) * ga + SHOT_MIX * conv * np.nan_to_num(sa), ga)
        def f(p):
            A, D = p[:n], p[n:2 * n]
            eh, ea = p[-2] + p[-1] + A[h] - D[a], p[-2] + A[a] - D[h]
            lh, la = np.exp(eh), np.exp(ea); rh, ra = w * (lh - x), w * (la - y)
            v = (w * (lh - x * eh + la - y * ea)).sum() + RIDGE * (A @ A + D @ D)
            return v, np.r_[np.bincount(h, rh, n) + np.bincount(a, ra, n) + 2 * RIDGE * A,
                            -np.bincount(a, rh, n) - np.bincount(h, ra, n) + 2 * RIDGE * D, (rh + ra).sum(), rh.sum()]
        self.p = minimize(f, self.p, jac=True, method="L-BFGS-B").x
        lh, la = self.rates(h, a)
        t = np.ones((31, len(tr))); r = np.linspace(-.2, .1, 31)[:, None]
        for (u, v), val in {(0, 0): 1 - lh * la * r, (0, 1): 1 + lh * r, (1, 0): 1 + la * r, (1, 1): 1 - r + 0 * lh}.items():
            t = np.where((gh == u) & (ga == v), val, t)
        self.rho = r[np.argmax((w * np.log(np.clip(t, 1e-6, None))).sum(1)), 0]
        k = np.arange(len(tr)); X = np.zeros((2, len(tr), 2 * n + 2))
        X[0, k, h] = 1; X[0, k, n + a] = -1; X[0, :, -2:] = 1
        X[1, k, a] = 1; X[1, k, n + h] = -1; X[1, :, -2] = 1
        H = sum(X[i].T @ (X[i] * (w * l)[:, None]) for i, l in enumerate((lh, la)))
        H[np.arange(2 * n), np.arange(2 * n)] += 2 * RIDGE
        self.cov = np.linalg.inv(H)
        return self

    def rates(self, h, a, p=None):
        p = self.p if p is None else p; n = self.n
        return np.exp(p[..., -2:-1] + p[..., -1:] + p[..., h] - p[..., n + a]), np.exp(p[..., -2:-1] + p[..., a] - p[..., n + h])

    def grid(self, h, a):
        return score_grid(*self.rates(np.array([self.ix[t] for t in h]), np.array([self.ix[t] for t in a])), self.rho)

def window(d, now):
    return d[(d.d < now) & (d.d > now - pd.Timedelta(days=5 * HALF_LIFE))]

def likely_score(g, p):
    """Most likely score among those matching the most likely result."""
    k = int(np.argmax(p)); g = np.where([I > J, I == J, I < J][k], g, 0)
    return [int(v) for v in np.unravel_index(g.argmax(), g.shape)]

def walk_forward(d, teams, season):
    """What the model would have said, using only matches played on earlier days."""
    m, rows = Model(teams), {}
    s = d[d.season == season]
    for day, te in s.groupby("d"):
        g = m.fit(window(d, day), day).grid(te.h, te.a)
        for r, gi, p in zip(te.itertuples(), g, outcome(g)):
            rows[r.h, r.a] = (p, likely_score(gi, p))
    return rows

def simulate(m, d, rest, teams20, rng):
    now = {t: i for i, t in enumerate(teams20)}
    pts, gd, gf = (np.zeros(20) for _ in range(3))
    for r in d.itertuples():
        i, j = now[r.h], now[r.a]
        pts[i] += (3, 1, 0)[r.y]; pts[j] += (0, 1, 3)[r.y]
        gd[i] += r.hg - r.ag; gd[j] += r.ag - r.hg; gf[i] += r.hg; gf[j] += r.ag
    for t, v in POINTS_ADJUST.items(): pts[now[t]] += v
    P, D, F = (np.tile(v, (SIMS, 1)) for v in (pts, gd, gf))
    if len(rest):
        hi, ai = (np.array([m.ix[t] for t in rest[c]]) for c in "ha"); ht, at = (rest[c].map(now).to_numpy() for c in "ha")
        draws, per = 200, SIMS // 200
        for b, p in enumerate(rng.multivariate_normal(m.p, m.cov, draws)):
            cum = score_grid(*m.rates(hi, ai, p), m.rho).reshape(len(rest), 121).cumsum(1)
            s = (rng.random((per, len(rest), 1)) > cum[None]).sum(2).clip(max=120)
            x, y = s // 11, s % 11
            for t in range(20):
                H, A, sl = ht == t, at == t, slice(b * per, (b + 1) * per)
                P[sl, t] += (3 * (x > y) + (x == y))[:, H].sum(1) + (3 * (y > x) + (x == y))[:, A].sum(1)
                D[sl, t] += (x - y)[:, H].sum(1) + (y - x)[:, A].sum(1)
                F[sl, t] += x[:, H].sum(1) + y[:, A].sum(1)
    rank = np.argsort(np.argsort(-(P * 1e6 + D * 1e3 + F + rng.random(P.shape) * .5), 1), 1) + 1
    n = np.array([(d.h == t).sum() + (d.a == t).sum() for t in teams20])
    out = [dict(team=t, played=int(n[i]), pts=int(pts[i]), gd=int(gd[i]), gf=int(gf[i]), xpts=round(float(P[:, i].mean()), 1),
                lo=int(np.percentile(P[:, i], 10)), hi=int(np.percentile(P[:, i], 90)), title=float((rank[:, i] == 1).mean()),
                top4=float((rank[:, i] <= 4).mean()), down=float((rank[:, i] >= 18).mean())) for i, t in enumerate(teams20)]
    return sorted(out, key=lambda r: -r["xpts"])

# ---------------------------------------------------------------- track record
def snapshots(y):
    out = []
    for f in sorted(SNAP.glob("*.csv")):
        day = pd.Timestamp(f.stem)
        if season_start(day) == y: out.append((day, pd.read_csv(f).set_index(["h", "a"])))
    return out

def locked(snaps, h, a, day):
    """The last prediction saved on a day before the match. Later runs can never change it."""
    for d, s in reversed(snaps):
        if d < day and (h, a) in s.index:
            r = s.loc[(h, a)]; return [r.pH, r.pD, r.pA], [int(r.sh), int(r.sa)], d
    return None

def fair(odds):
    o = np.array(odds, float)
    return None if np.isnan(o).any() or (o <= 1).any() else (1 / o) / (1 / o).sum()

def summary(rows):
    """rows: (probabilities, bookmaker probabilities or None, result, baseline)"""
    def m(P, y):
        P = np.array(P); o = np.eye(3)[y]
        return dict(acc=float((P.argmax(1) == y).mean()), brier=float(((P - o) ** 2).sum(1).mean()))
    if not rows: return None
    y = np.array([r[2] for r in rows]); out = dict(n=len(rows), model=m([r[0] for r in rows], y), base=m([r[3] for r in rows], y))
    b = [r for r in rows if r[1] is not None]
    if b:
        yb = np.array([r[2] for r in b])
        out["book"] = dict(n=len(b), **m([r[1] for r in b], yb), model=m([r[0] for r in b], yb))
    return out

# ---------------------------------------------------------------- build
def build(today, offline=False):
    y = season_start(today)
    sch = schedule(y)
    if not offline: download(y, today > dt.date.fromisoformat(sch.date.min()) + dt.timedelta(days=4))
    d = load(y); cur = d[d.season == y]; now = pd.Timestamp(today)
    unknown = set(cur.h) | set(cur.a); unknown -= set(sch.h)
    assert not unknown, f"team names not in the schedule: {unknown}"
    assert not cur.duplicated(["h", "a"]).any(), "duplicate results"
    teams = sorted(set(d.h) | set(d.a) | set(sch.h)); base = lambda s: d[(d.season < s) & (d.season >= s - 3)].y.value_counts(normalize=True).reindex([0, 1, 2]).to_numpy()

    tomorrow = now + pd.Timedelta(days=1)
    m = Model(teams).fit(window(d, tomorrow), tomorrow)
    done = {(r.h, r.a): r for r in cur.itertuples()}
    rest = sch[[(h, a) not in done for h, a in zip(sch.h, sch.a)]]
    pred = {}
    if len(rest):
        g = m.grid(rest.h, rest.a)
        for h, a, gi, p in zip(rest.h, rest.a, g, outcome(g)): pred[h, a] = (p, likely_score(gi, p))
        if not offline:
            SNAP.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([dict(h=h, a=a, pH=round(p[0], 4), pD=round(p[1], 4), pA=round(p[2], 4), sh=s[0], sa=s[1])
                          for (h, a), (p, s) in pred.items()]).to_csv(SNAP / f"{today}.csv", index=False)
    snaps, conf, wf = snapshots(y), confirmed(), walk_forward(d, teams, y)

    matches, live, back = [], [], []
    b0 = base(y)
    for s in sch.itertuples():
        k = (s.h, s.a); r = done.get(k); c = conf.get(k)
        day, time, sure, odds = pd.Timestamp(s.date), s.time, False, None
        if r: day, time, sure, odds = r.d, r.Time, True, fair([r.oH, r.oD, r.oA])
        elif c and c[0] >= now - pd.Timedelta(days=1): day, time, sure, odds = c[0], c[1], True, fair(c[2])
        time = time if isinstance(time, str) and re.match(r"\d\d?:\d\d", time) else "15:00"
        ko = dt.datetime.combine(day.date(), dt.time(*map(int, time.split(":")[:2])), UK).astimezone(dt.timezone.utc)
        # Results can take a few days to be published. After that, treat the match as postponed.
        tbc = not r and not sure and day < now - pd.Timedelta(days=4)
        lock = locked(snaps, *k, day) if (r or (day <= now and not tbc)) else None
        kind = "live" if lock else "backtest" if r else "open"
        p, sc = lock[:2] if lock else wf[k] if r else pred[k]
        row = dict(gw=int(s.gw), h=s.h, a=s.a, ko=ko.strftime("%Y-%m-%dT%H:%MZ"), sure=sure, kind=kind,
                   p=[round(float(v), 4) for v in p], score=sc)
        if tbc: row["tbc"] = True
        elif not r and day < now: row["wait"] = True
        if odds is not None: row["book"] = [round(float(v), 4) for v in odds]
        if r:
            row["res"] = [int(r.hg), int(r.ag)]
            (live if lock else back).append((np.array(p, float), odds, r.y, b0))
        matches.append(row)
    up = [x for x in matches if not {"res", "tbc", "wait"} & set(x)]
    gw = min(up, key=lambda x: x["ko"])["gw"] if up else 38

    past = []
    for s in range(y - 5, y):
        w = walk_forward(d, teams, s); bs = base(s)
        past.append(dict(season=f"{s}/{(s + 1) % 100:02d}", **summary([(w[r.h, r.a][0], fair([r.oH, r.oD, r.oA]), r.y, bs)
                                                                       for r in d[d.season == s].itertuples()])))
        for r in d[d.season == s].itertuples(): past[-1].setdefault("_", []).append((w[r.h, r.a][0], r.y))
    P = np.concatenate([[q for q, _ in s["_"]] for s in past]); O = np.eye(3)[np.concatenate([[v for _, v in s.pop("_")] for s in past])]
    P, O = P.ravel(), O.ravel(); cal = []
    for lo in np.arange(0, 1, .1):
        k = (P >= lo) & (P < lo + .1)
        if k.sum() >= 30: cal.append(dict(said=round(float(P[k].mean()), 3), happened=round(float(O[k].mean()), 3), n=int(k.sum())))

    table = simulate(m, cur, rest, sorted(set(sch.h)), np.random.default_rng(int(today.strftime("%Y%m%d"))))
    return dict(updated=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), season=f"{y}/{(y + 1) % 100:02d}",
                through=str(cur.d.max().date()) if len(cur) else None, played=len(cur), gw=gw, matches=matches, table=table,
                live=summary(live), back=summary(back), past=past, cal=cal)

def check(o):
    assert len(o["matches"]) == 380 and all(abs(sum(x["p"]) - 1) < .001 and min(x["p"]) > 0 for x in o["matches"])
    for k, v in (("title", 1), ("top4", 4), ("down", 3)): assert abs(sum(t[k] for t in o["table"]) - v) < 1e-6

if __name__ == "__main__":
    off = "--offline" in sys.argv; today = dt.datetime.now(dt.timezone.utc).date()
    if today.month in (6, 7):
        print("Close season: nothing to update."); sys.exit()
    o = build(today, off); check(o)
    (ROOT / "docs/data.json").write_text(json.dumps(o, separators=(",", ":"), allow_nan=False))
    print(f"Saved. {o['played']} results to {o['through']}, next gameweek {o['gw']}, live record: {o['live'] and o['live']['n'] or 0} matches")
