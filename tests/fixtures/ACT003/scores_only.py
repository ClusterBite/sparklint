from pyspark.sql import SparkSession
from sklearn.metrics import accuracy_score

spark = SparkSession.builder.getOrCreate()

# Spark scores predictions itself (pyspark.ml.evaluation).
pred = spark.table("ml.predictions").toPandas()  # expect: ACT003[warning]
print(accuracy_score(pred["y"], pred["p"]))
