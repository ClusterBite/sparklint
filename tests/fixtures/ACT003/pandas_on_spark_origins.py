from pyspark.sql import SparkSession
import pandas as pd
import pyspark.pandas as ps

spark = SparkSession.builder.getOrCreate()
psdf = ps.read_table("events")
pdf = pd.DataFrame({"a": [1, 2]})
N = 10

# Not reported: pandas-on-Spark data with a small constant row count or built from
# data already in driver memory.
ranged = ps.range(10).to_pandas()
named = ps.range(N).to_pandas()
stepped = ps.range(0, 10, 2).to_pandas()
keywords = ps.range(start=0, end=20).to_numpy()
from_dict = ps.DataFrame({"a": [1, 2]}).to_pandas()
from_list = ps.Series([1, 2]).to_numpy()
from_pdf = ps.from_pandas(pdf).to_pandas()
from_pdf_kw = ps.DataFrame(data=pdf).to_pandas()
spark_stepped = spark.range(0, 100, 10).toPandas()
spark_keywords = spark.range(start=0, end=50).toPandas()

# Reported: the row count is not a small constant, or the data is a Spark table.
big = ps.range(1_000_000).to_pandas()  # expect: ACT003
from_spark = ps.DataFrame(spark.table("events")).to_pandas()  # expect: ACT003
copied = ps.DataFrame(psdf).to_pandas()  # expect: ACT003
big_stepped = spark.range(0, 10_000_000, 10).toPandas()  # expect: ACT003


def sized(n):
    return ps.range(n).to_pandas()  # expect: ACT003
