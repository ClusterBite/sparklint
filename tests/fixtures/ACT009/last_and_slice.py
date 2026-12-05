from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
events = spark.table("events")

# Reading the last row or the first n rows of a full collect.
last = events.collect()[-1]  # expect: ACT009 ~"events.collect()[-1] pulls every row to the driver to read the last one" help~"tail(1)"
head = events.collect()[:5]  # expect: ACT009 ~"events.collect()[:5] pulls every row to the driver to keep 5 — use .take(5)" help~"take(n)"
head0 = events.where("x > 1").collect()[0:3]  # expect: ACT009 ~"keep 3"

# A name bound once to the collect and used only here: one finding, no fix.
rows = events.collect()
n = len(rows)  # expect: ACT009 ~"len() computed on the driver from events.collect()"
picked = events.orderBy("ts").collect()
top = picked[0]  # expect: ACT009 ~'events.orderBy("ts").collect()[0] pulls every row'

# Traps: not a first-n / last read, or the frame is row-bounded.
tail2 = events.collect()[1:]
step = events.collect()[:10:2]
second = events.collect()[1]
neg = events.collect()[-2]
small = events.limit(3).collect()[-1]
agg = events.agg(F.max("ts")).collect()[:1]
both = events.collect()
print(both[0], len(both))

# Index and bounds held in constants read like literals.
TOP_N = 4
LAST = -1
FIRST = 0
by_const = events.collect()[:TOP_N]  # expect: ACT009 ~"events.collect()[:TOP_N] pulls every row to the driver to keep TOP_N — use .take(TOP_N)"
last_const = events.collect()[LAST]  # expect: ACT009 ~"read the last one"
first_const = events.collect()[FIRST:TOP_N]  # expect: ACT009 ~"keep TOP_N"
one_const = events.collect()[FIRST]  # expect: ACT009 ~"read one"


# Traps: a bound that is not a constant (a parameter, a name bound twice to
# different values, a call result), or a zero / negative constant bound.
def first_rows(n):
    return events.collect()[:n]


if spark.conf.get("x"):
    var_n = 4
else:
    var_n = 8
by_var = events.collect()[:var_n]
by_call = events.collect()[: len("abc")]
ZERO = 0
empty = events.collect()[:ZERO]
NEG = -2
neg_const = events.collect()[:NEG]
