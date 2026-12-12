from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
TABLE = "db.events"
PREFIX = "MSCK REPAIR TABLE "


def repair(table):
    # The statement built with +, .format, % or a held prefix reads like the literal.
    spark.sql("MSCK REPAIR TABLE " + table)  # expect: IOD018
    spark.sql("MSCK REPAIR TABLE {}".format(table))  # expect: IOD018
    spark.sql("MSCK REPAIR TABLE %s" % table)  # expect: IOD018
    spark.sql(PREFIX + table)  # expect: IOD018
    spark.sql(f"MSCK REPAIR TABLE {TABLE}")  # expect: IOD018


def other(statement, table):
    # Nothing known about the text: no statement.
    spark.sql(statement)
    spark.sql(statement + table)
    # Python rejects these, so they are no text.
    spark.sql("MSCK REPAIR TABLE %s %s" % (table,))
    spark.sql("MSCK REPAIR TABLE {} {}".format(table))
