from pyspark.sql import DataFrame, SparkSession

spark = SparkSession.builder.getOrCreate()
big = spark.table("events")

# Rows written in the query.
a = big.crossJoin(spark.sql("SELECT 1 AS n UNION ALL SELECT 2"))  # expect: PRF003[info]
b = big.crossJoin(spark.sql("SELECT * FROM (SELECT 1 AS n UNION ALL SELECT 2) s"))  # expect: PRF003[info]
c = big.crossJoin(spark.sql("SELECT 1 AS n UNION ALL SELECT id FROM users"))  # expect: PRF003[warning]
d = big.crossJoin(spark.sql("SELECT 1 AS n"))
e = big.crossJoin(spark.sql("SELECT id FROM range(10) r"))  # expect: PRF003[info]
f = big.crossJoin(spark.sql("SELECT id FROM range(50000000)"))  # expect: PRF003[warning]
g = big.crossJoin(spark.sql("SELECT explode(sequence(1, 5000000)) AS n"))  # expect: PRF003[warning]
h = big.crossJoin(spark.sql("SELECT explode(array(1, 2, 3)) AS n"))  # expect: PRF003[info]

i = big.crossJoin(spark.sql("SELECT 1 AS n UNION ALL (SELECT id FROM users)"))  # expect: PRF003[warning]
j = big.crossJoin(spark.sql("SELECT 1 AS n UNION ALL TABLE users"))  # expect: PRF003[warning]
k = big.crossJoin(spark.sql(f"SELECT 1 AS n UNION ALL {rest}"))  # expect: PRF003[warning]
l = big.crossJoin(spark.sql("SELECT explode(sequence(1, 5000000)) AS n FROM range(1)"))  # expect: PRF003[warning]
m = big.crossJoin(spark.sql("SELECT explode(sequence(0, 5000000)) AS date_id"))  # expect: PRF003[warning]
n = big.crossJoin(spark.sql("SELECT explode((SELECT collect_list(id) FROM users)) AS id"))  # expect: PRF003[warning]
o = big.crossJoin(spark.sql("SELECT explode(ids) AS id FROM (SELECT collect_list(id) AS ids FROM users)"))  # expect: PRF003[warning]


class Writer:
    # A session of unknown type, a side of unknown type.
    def go(self, df: DataFrame, ids: DataFrame) -> DataFrame:
        two = df.crossJoin(other=self.spark.sql("SELECT 1 AS n UNION ALL SELECT 2").alias("two"))  # expect: PRF003[info]
        one = df.crossJoin(self.spark.sql("SELECT max(day) AS d FROM runs").alias("one"))
        few = df.crossJoin(ids.limit(1).join(self.spark.sql("SELECT 1 AS n").alias("o")))
        return two.crossJoin(self.spark.sql("SELECT id FROM users").alias("u"))  # expect: PRF003[warning]
