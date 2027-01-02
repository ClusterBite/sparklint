from pyspark.sql import DataFrame, SparkSession


# `loc` is an attribute of the class here, not the one of pandas.
class Tables:
    loc: dict[str, DataFrame]

    def __init__(self, spark: SparkSession):
        self.loc = {"a": spark.table("a"), "b": spark.table("b")}


class Joined(Tables):
    def run(self):
        df_a = self.loc["a"]
        df_b = self.loc["b"]
        return df_a.join(df_b)  # expect: PRF003
