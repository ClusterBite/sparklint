from functools import partial

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()


class Tools:
    @staticmethod
    def ratio(s):
        return 0.5

    def flag(self, s):
        return s > 1

    def run(self):
        F.udf(self.flag, "int")  # expect: UDF007 ~"UDF flag is declared IntegerType but returns a bool"
        F.udf(self.flag, "boolean")


F.udf(Tools.ratio, "int")  # expect: UDF007
F.udf(Tools.ratio, "double")


def scale(k, x):
    return float(x) * k


def make_half():
    return lambda x: x * 0.5


F.udf(partial(scale, 2.0), "int")  # expect: UDF007
F.udf(partial(scale, 2.0), "double")
F.udf(make_half(), "int")  # expect: UDF007
