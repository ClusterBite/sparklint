from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()


# A clear frees the caches made before it, not the ones made after it.
def before(spark):
    spark.catalog.clearCache()
    df = spark.table("t").cache()  # expect: PRF009
    df.count()
    df.collect()


def between(spark):
    a = spark.table("t").cache()
    a.count()
    a.collect()
    spark.sql("CLEAR CACHE")
    b = spark.table("u").cache()  # expect: PRF009
    b.count()
    b.collect()


def other_arm(spark, keep):
    if keep:
        df = spark.table("t").cache()  # expect: PRF009
        df.count()
        df.collect()
    else:
        spark.catalog.clearCache()


# The next turn clears it.
def each_turn(spark, days):
    for day in days:
        spark.catalog.clearCache()
        df = spark.table(day).cache()
        df.count()
        df.collect()


# Nothing here calls it.
def teardown(spark):
    spark.sql("CLEAR CACHE")


def free(spark):
    spark.catalog.clearCache()


def helper_after(spark):
    df = spark.table("t").cache()
    df.count()
    df.collect()
    free(spark)


def helper_before(spark):
    free(spark)
    df = spark.table("t").cache()  # expect: PRF009
    df.count()
    df.collect()


class Job:
    def run(self, spark):
        df = spark.table("t").cache()
        df.count()
        df.collect()
        self.close(spark)

    def close(self, spark):
        spark.catalog.clearCache()
