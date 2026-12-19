from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()

ev = spark.table("events")
win = spark.table("windows")

# An equality under `~` / NOT is no join key.
a = ev.join(win, ~(ev.id == win.id))  # expect: PRF004
same = ev.id == win.id
b = ev.join(win, ~same)  # expect: PRF004
c = ev.join(win, F.expr("NOT (ev.id = win.id)"))  # expect: PRF004

# Column variables anywhere in the condition are followed, four names in a row.
rng = ev.ts >= win.start
d = ev.join(win, rng & (ev.ts < win.end))  # expect: PRF004
c1 = ev.ts >= win.start
c2 = c1
c3 = c2
c4 = c3
e = ev.join(win, c4)  # expect: PRF004

# Traps: a key ANDed next to the OR / negation, a chain past the name budget, a
# chained comparison (Python's `(a == b) and (b == c)`: two key equalities).
k1 = ev.join(win, (ev.id == win.id) & ((ev.ts < win.start) | (ev.ts > win.end)))
k2 = ev.join(win, same & ~(ev.kind == win.kind))
c5 = c4
k3 = ev.join(win, c5)
k4 = ev.join(win, ev.id == win.id == win.alt)

# Catalyst drops a double NOT, and `!=` is `NOT =`: these are keys. A negated range
# is still none.
n1 = ev.join(win, ~(ev.id != win.id))
n2 = ev.join(win, ~~same)
n3 = ev.join(win, F.expr("NOT (ev.id <> win.id)"))
n4 = ev.join(win, ~(ev.ts < win.start))  # expect: PRF004
