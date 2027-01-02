import pyspark.sql.functions as F
from pyspark.sql import SparkSession, Window

session = SparkSession.builder.getOrCreate()
orders = session.table("orders")
newest = Window.orderBy("day")
per_user = Window.partitionBy("user").orderBy("day")
