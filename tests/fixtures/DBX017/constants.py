from pyspark import pipelines as dp
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

BASE = ["us", "eu"]


# A local constant (with starred module-constant parts) is followed: three datasets.
def build():
    regions = (*BASE, "apac")
    for region in regions:

        @dp.table(name=f"orders_{region}")
        def orders(region=region):
            return spark.readStream.table("raw_orders_c").filter(f"region = '{region}'")  # expect: DBX017 ~"3 pipeline datasets/flows" ~"3 from a loop"


# Two datasets from a constant pair: below the default threshold of 3.
def build_pair():
    pair = ["a", "b"]
    for p in pair:

        @dp.table(name=f"pairs_{p}")
        def pairs(p=p):
            return spark.readStream.table("raw_pairs").filter(f"k = '{p}'")


# Nested constant loops multiply: 2 x 2.
for a in BASE:
    for b in ("x", "y"):

        @dp.table(name=f"grid_{a}_{b}")
        def grid(a=a, b=b):
            return spark.readStream.table("raw_grid")  # expect: DBX017 ~"4 pipeline datasets/flows"
