# Overlap fixture: linted alone, this rule fires on every marked line; with ALL or the
# default preset a higher-precedence rule fires at the same site and this finding is
# dropped (sparklint_linter::overlap::PRECEDENCE; checked by the preset pass).
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()

ev = spark.table("events")
win = spark.table("windows")

# An equality inside an OR is no join key (nested-loop join): PRF032 names the OR.
a = ev.join(win, (ev.id == win.id) | (ev.ts < win.start))  # expect: PRF004
b = ev.join(win, F.expr("ev.id = win.id OR ev.ts < win.start"))  # expect: PRF004
either = (ev.id == win.id) | (ev.alt == win.id)
c = ev.join(win, either)  # expect: PRF004
