import functools
import operator
from functools import reduce

from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

ev = spark.table("events")
win = spark.table("windows")

# A condition list held in a name is an AND over its items, stores included.
conds = [ev.ts >= win.start]
a = ev.join(win, conds)  # expect: PRF004
grown = []
grown.append(ev.ts >= win.start)
grown.append(ev.ts < win.end)
b = ev.join(win, grown)  # expect: PRF004
held = (ev.ts >= win.start, ev.ts < win.end)
c = ev.join(win, on=held, how="left")  # expect: PRF004

# functools.reduce over `&` / `|` is an AND / OR over the items.
d = ev.join(win, reduce(operator.and_, [ev.ts >= win.start, ev.ts < win.end]))  # expect: PRF004
both = functools.reduce(lambda x, y: x & y, grown)
e = ev.join(win, both)  # expect: PRF004
f = ev.join(win, reduce(operator.and_, conds))  # expect: PRF004

# Traps: a key among the held items, a list of column names, a store that is not
# written out, a name bound on two paths, a fold that is not `&` / `|`, a mix of
# names and Columns (raises in Spark).
keys = [ev.id == win.id]
keys.append(ev.ts >= win.start)
k1 = ev.join(win, keys)
k2 = ev.join(win, reduce(operator.and_, keys))
names = ["id", "day"]
k3 = ev.join(win, names)
extra = [ev.ts >= win.start]
extra.extend(spark.conf.get("x"))
k4 = ev.join(win, extra)
if spark:
    two = [ev.id == win.id]
else:
    two = [ev.ts >= win.start]
k5 = ev.join(win, two)
k6 = ev.join(win, reduce(operator.add, conds))
mixed = ["id", ev.ts >= win.start]
k7 = ev.join(win, mixed)
k8 = ev.join(win, reduce(operator.and_, [ev.ts >= win.start], ev.id == win.id))
