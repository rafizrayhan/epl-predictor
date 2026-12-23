"""A prediction must come from before match day, and later runs must never change it."""
import datetime as dt, shutil, sys, tempfile
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import predict as P

def test_lock_and_postponement():
    tmp = Path(tempfile.mkdtemp()); shutil.copytree(P.RAW, tmp / "raw")
    P.RAW, P.SNAP, P.download = tmp / "raw", tmp / "snap", lambda *a: None
    f = P.RAW / "2627.csv"; full = pd.read_csv(f)
    dates = pd.to_datetime(full.Date, dayfirst=True)
    def run(day, results=None):
        (full[dates < pd.Timestamp(day)] if results is None else results).to_csv(f, index=False)
        o = P.build(dt.date.fromisoformat(day)); P.check(o)
        return {(m["h"], m["a"]): m for m in o["matches"]}
    k = ("Arsenal", "Man United")                    # played Sunday 20 December
    fri, sun = run("2026-12-18")[k], run("2026-12-20")[k]
    assert sun["kind"] == "live"                     # Sunday uses the last save before Sunday
    after = run("2026-12-22")[k]
    assert after["kind"] == "live" and after["p"] == fri["p"] and after["res"] == [3, 2]
    # Results before the first save are never counted as live.
    assert run("2026-12-22")["Arsenal", "Coventry"]["kind"] == "backtest"
    # Chelsea v Aston Villa put back to 4 January: the save from 3 January counts.
    late = full[dates < "2026-12-21"]
    jan = run("2027-01-03", late)["Chelsea", "Aston Villa"]
    row = full[(full.HomeTeam == "Chelsea") & (full.AwayTeam == "Aston Villa")].assign(Date="04/01/2027")
    assert jan.get("tbc") and run("2027-01-05", pd.concat([late, row]))["Chelsea", "Aston Villa"]["p"] == jan["p"]
    # The day after a match with no result yet, the locked prediction still shows.
    wait = run("2026-12-22", late)["Chelsea", "Aston Villa"]
    assert wait.get("wait") and wait["kind"] == "live"
    # Confirmed dates and odds
    pd.DataFrame([dict(Div="E0", Date="26/12/2026", Time="13:00", HomeTeam="Aston Villa", AwayTeam="Leeds", AvgH=2, AvgD=3.5, AvgA=4)]).to_csv(P.RAW / "fixtures.csv", index=False)
    m = run("2026-12-23")["Aston Villa", "Leeds"]
    assert m["sure"] and m["ko"].endswith("T13:00Z") and abs(sum(m["book"]) - 1) < .001

if __name__ == "__main__":
    test_lock_and_postponement(); print("Locking test passed")
