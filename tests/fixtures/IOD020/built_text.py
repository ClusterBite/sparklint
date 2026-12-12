from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
TABLE = "db.events"


def optimize(table):
    # The ZORDER column list of a statement built with +, .format or %.
    spark.sql("OPTIMIZE " + table + " ZORDER BY (a, b, c, d, e, f)")  # expect: IOD020
    spark.sql("OPTIMIZE {} ZORDER BY (a, b, c, d, e, f)".format(table))  # expect: IOD020
    spark.sql("OPTIMIZE %s ZORDER BY (a, b, c, d, e, f)" % table)  # expect: IOD020
    spark.sql("OPTIMIZE %s ZORDER BY (a, b)" % TABLE)
