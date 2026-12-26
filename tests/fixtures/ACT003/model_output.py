from pyspark.sql import SparkSession
from pyspark.sql.functions import col, rand

from explain import Explainer, load_model

spark = SparkSession.builder.getOrCreate()
training = spark.read.parquet("/in/training")
model = load_model()

# A transformer adds columns to the rows it is given: five of them.
few = model.transform(training).orderBy(rand()).limit(5)
explained = Explainer(model=model).transform(few)
shown = explained.withColumn("p", col("p"))
shown.toPandas()

# Every row.
scored = model.transform(training)
shown_all = scored.withColumn("p", col("p"))
shown_all.toPandas()  # expect: ACT003[warning]
