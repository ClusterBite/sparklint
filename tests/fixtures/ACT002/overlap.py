# Overlap fixture: linted alone, this rule fires on every marked line; with ALL or the
# default preset a higher-precedence rule fires at the same site and this finding is
# dropped (sparklint_linter::overlap::PRECEDENCE; checked by the preset pass).
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.table("t")

for row in df.collect():  # expect: ACT002
    print(row)
for i, row in enumerate(df.collect()):  # expect: ACT002
    print(i, row)
n = len(df.collect())  # expect: ACT002
first = df.collect()[0]  # expect: ACT002
total = sum(r.x for r in df.collect())  # expect: ACT002
last = df.collect()[-1]  # expect: ACT002
head = df.collect()[:5]  # expect: ACT002
rows = df.collect()  # expect: ACT002
print(len(rows))
if df.columns:
    picked = df.collect()  # expect: ACT002
else:
    picked = df.where("x > 1").collect()  # expect: ACT002
print(len(picked))

# ACT004 at a loop over the name that holds the rows.
held = df.collect()  # expect: ACT002
for row in held:
    print(row)
used = df.collect()  # expect: ACT002
ids = [r.id for r in used]
print(used, ids)
if df.columns:
    either = df.collect()  # expect: ACT002
else:
    either = df.where("x > 1").collect()  # expect: ACT002
for row in either:
    print(row)
for pair in zip(df.collect(), df.where("x > 2").collect()):  # expect: ACT002, ACT002
    print(pair)
