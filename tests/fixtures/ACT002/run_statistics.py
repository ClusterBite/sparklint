from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()


# The statistics of an AI function's run, not its rows.
def read_stats(result):
    stats_df = result.ai.stats
    rows = stats_df.collect()
    return rows[0]


def read_rows(result):
    rows_df = result.ai.rows
    return rows_df.collect()  # expect: ACT002
