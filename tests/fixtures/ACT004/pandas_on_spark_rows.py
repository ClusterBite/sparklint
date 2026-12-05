import pyspark.pandas as ps
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
psdf = ps.read_table("events")
small = ps.DataFrame({"a": [1, 2]})

# pandas-on-Spark row iteration pulls every row through the driver.
for _, r in psdf.iterrows():  # expect: ACT004 ~"(psdf.iterrows())"
    print(r)
for t in psdf.itertuples():  # expect: ACT004 ~"(psdf.itertuples())"
    print(t)
for rec in psdf.to_dict("records"):  # expect: ACT004 ~"(psdf.to_dict("
    print(rec)
records = psdf.to_dict(orient="records")
for rec in records:  # expect: ACT004
    print(rec)

# Traps: driver-sized data, one pair per column, a dict of columns, values (not rows).
for _, r in small.iterrows():
    print(r)
for name, column in psdf.items():
    print(name)
for col in psdf.to_dict():
    print(col)
for v in psdf["id"].to_list():
    print(v)
