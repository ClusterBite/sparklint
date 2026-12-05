import pyspark.pandas as ps
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
psdf = ps.read_table("events")
small = ps.DataFrame({"a": [1, 2]})

# pandas-on-Spark methods whose result is on the driver pull every row from Spark.
recs = psdf.to_dict("records")  # expect: ACT003 ~".to_dict() on unbounded pandas-on-Spark data"
cols = psdf.to_dict()  # expect: ACT003
ids = psdf["id"].to_list()  # expect: ACT003 ~".to_list() on unbounded pandas-on-Spark data"
same = psdf["id"].tolist()  # expect: ACT003
uniq = psdf["id"].unique().to_list()  # expect: ACT003
picked = psdf[["id", "ts"]].to_dict("records")  # expect: ACT003

# Traps: driver-sized data (a column keeps its frame's rows), lazy pandas-on-Spark
# results, row iterators (ACT004's case when iterated), a few rows.
small_ids = small["a"].to_list()
small_recs = small.to_dict("records")
lazy = psdf["id"].unique()
rows = psdf.iterrows()
few = ps.range(5)["id"].to_list()
small_col = small["a"].to_pandas()
masked = small[small["a"] > 1].to_pandas()
big_col = psdf["id"].to_pandas()  # expect: ACT003
