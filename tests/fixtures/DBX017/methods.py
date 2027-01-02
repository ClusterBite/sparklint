# A dataset made in a method counts once per call of the method.
from pyspark import pipelines as dp
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()


class Bronze:
    def make(self, name):
        @dp.table(name=f"orders_{name}")
        def t():
            return spark.readStream.table("raw_orders_m")  # expect: DBX017 ~"3 from calls of `make`"

    def build(self):
        for n in ["a", "b", "c"]:
            self.make(n)


Bronze().build()


# ---- not reported: called twice, below the threshold
class Silver:
    def make_two(self, name):
        @dp.table(name=name)
        def t():
            return spark.readStream.table("raw_two")

    def build(self):
        self.make_two("x")
        self.make_two("y")
