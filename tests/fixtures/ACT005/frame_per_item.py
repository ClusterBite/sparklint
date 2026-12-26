from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()


def orphans(frames, links):
    # Another table each turn: one job cannot take their place.
    facts = spark.read.table("facts")
    for link in links:
        other = frames[link["table"]]
        missing = facts.join(other.select("id"), "id", "left_anti")
        print(missing.count())  # expect: ACT005[info]
