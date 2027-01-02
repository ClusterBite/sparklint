def total(df):
    from pyspark.sql import functions as fn  # expect: STY001

    return df.agg(fn.sum("amount"))
