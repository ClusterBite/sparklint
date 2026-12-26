from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()


# A query text per path: small only when every one is.
def databases(catalog):
    if catalog is None:
        query = "show databases"
    else:
        query = f"show databases in {catalog}"
    return [r[0] for r in spark.sql(query).collect()]


def mixed(catalog):
    if catalog is None:
        query = "show databases"
    else:
        query = f"SELECT name FROM {catalog}.dbs"
    return [r[0] for r in spark.sql(query).collect()]  # expect: ACT004


def grown(where):
    query = "SHOW TABLES"
    if where:
        query = "SELECT * FROM t"
    query += where
    return [r[0] for r in spark.sql(query).collect()]  # expect: ACT004

