"""Offline test of the change-driven sample CSV: python3 test_csv_rows.py -> OK."""
import os, sys, tempfile, importlib.util
spec = importlib.util.spec_from_file_location("gov", os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu_governor.py"))
gov = importlib.util.module_from_spec(spec); sys.modules["gov"] = gov; spec.loader.exec_module(gov)

def run(hours, heartbeat=300.0, load_at=None):
    d = tempfile.mkdtemp(); path = os.path.join(d, "s.csv")
    cfg = gov.Config(role="master", csv_path=path, csv_every_s=10, csv_heartbeat_s=heartbeat, poll_s=2, idle_after_s=300)
    t = [1_000_000.0]
    def clock(): return t[0]
    def sampler():
        busy = load_at is not None and load_at[0] <= t[0] < load_at[1]
        return gov.Sample(t[0], 2190 if busy else 960, 14.0 if busy else 6.0, 50 if busy else 45, 80 if busy else 0, "P0", "0x0", True)
    g = gov.Governor(cfg, sampler=sampler, applier=lambda a, d: True, clock=clock)
    g.release("startup")
    for _ in range(int(hours * 3600 / 2)):
        t[0] += 2; g.poll()
    # the logging handler flushes per record
    return sum(1 for _ in open(path)) - 1, g.transitions

idle_rows, tr = run(24)
print("24h idle rows:", idle_rows, "transitions:", tr)
assert 280 <= idle_rows <= 300, idle_rows
old_rows, _ = run(1, heartbeat=0)
print("1h with heartbeat=0 (old behaviour) rows:", old_rows); assert 355 <= old_rows <= 365, old_rows
burst_rows, tr = run(2, load_at=(1_000_000 + 1800, 1_000_000 + 1800 + 120))
print("2h with a 2-min load burst rows:", burst_rows, "transitions:", tr)
assert 24 <= burst_rows <= 40, burst_rows
print("OK")
