from delta.tables import DeltaTable
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()


# The annotation says what a helper returns, its body how many rows.
def newest(name: str) -> DataFrame:
    return spark.table(name).orderBy(F.desc("ts")).limit(5)


def newest_or_none(name: str) -> DataFrame | None:
    if not name:
        return None
    return newest(name)


for row in newest("orders").collect():
    print(row)
for row in newest_or_none("orders").select("id").collect():
    print(row)


class Report:
    @staticmethod
    def stats(df: DataFrame) -> DataFrame:
        renamed = "summary" in df.columns
        if renamed:
            df = df.withColumnRenamed("summary", "summary_")
        out = df.describe().withColumnRenamed("summary", "measure")
        if renamed:
            out = out.withColumnRenamed("summary_", "summary")
        return out

    def show(self, df: DataFrame):
        for row in self.stats(df).where("measure in ('mean', 'stddev')").collect():
            print(row)

    # Below the method that calls it.
    def later(self):
        for row in self.last_one().collect():
            print(row)

    def last_one(self) -> DataFrame:
        return spark.table("runs").limit(1)


# One row per key: the first of each.
latest = Window.partitionBy("action").orderBy(F.desc("ts"))
ranked = spark.table("events").withColumn("_rank", F.row_number().over(latest)).filter(F.col("_rank") == 1)
for row in ranked.drop("_rank").collect():  # expect: ACT004[info] ~"one row per group"
    print(row)
# The first of the whole table.
first = spark.table("events").withColumn("n", F.row_number().over(Window.orderBy("ts"))).where("n = 1")
for row in first.collect():
    print(row)


# The last versions of a Delta table whose class is imported late.
def delta_class():
    from delta.tables import DeltaTable

    return DeltaTable


def history(path: str, limit: int = 20) -> DataFrame:
    Table = delta_class()
    return Table.forPath(spark, path).history(limit)


for row in history("/gold", limit=1).select("version").collect():
    print(row)
