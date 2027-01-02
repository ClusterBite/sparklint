from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
df = spark.table("events")

# A pandas frame derived from a pulled frame still holds every row (one pull each: a
# second loop over the same rows is not reported).
for _, r in df.toPandas().sort_values("a").iterrows():  # expect: ACT004 ~"sort_values("
    print(r)
pdf = df.toPandas()
clean = pdf.dropna().reset_index(drop=True)
for t in clean.itertuples():  # expect: ACT004 ~"(clean.itertuples())"
    print(t)
pdf = df.toPandas()
for t in pdf[pdf.a > 1].itertuples():  # expect: ACT004
    print(t)
pdf = df.toPandas()
for t in pdf[(pdf.a > 1) & (pdf.b < 2)].query("c == 1").itertuples():  # expect: ACT004
    print(t)
pdf = df.toPandas()
for rec in pdf.fillna(0).to_dict("records"):  # expect: ACT004
    print(rec)
for r in iter(df.collect()):  # expect: ACT004 ~"(for row in df.collect())"
    print(r)

# Traps: a few rows, one column, per-column pairs.
for _, r in pdf.head(5).iterrows():
    print(r)
for _, r in pdf.sort_values("a").head(3).iterrows():
    print(r)
for v in pdf["a"].dropna():
    print(v)
for name, column in pdf.dropna().items():
    print(name)
for c in pdf.dropna().columns:
    print(c)
