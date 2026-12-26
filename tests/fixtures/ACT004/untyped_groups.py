# Rows per group of a frame of no known type.
query = "SELECT a, b, c FROM weather"
df1 = sqlContext.sql(query)
df2 = df1.groupby(["a", "b"]).agg({"c": "mean"})
for index, row in df2.toPandas().iterrows():  # expect: ACT004[info]
    print(row["a"])


def show(frame):
    for r in frame.groupBy("k").count().collect():  # expect: ACT004[info]
        print(r)
