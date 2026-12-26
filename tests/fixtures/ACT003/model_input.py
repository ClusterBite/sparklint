import lightgbm as lgb
import matplotlib.pyplot as plt
from pyspark.sql import SparkSession
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

spark = SparkSession.builder.getOrCreate()

# The rows go into a library that trains on one machine, through names and columns.
rows = spark.table("gold.features").toPandas()  # expect: ACT003[info] ~"model library"
x = rows[["a", "b"]].astype(float)
y = rows["label"]
x_train, x_test, y_train, y_test = train_test_split(x, y)

scored = spark.table("gold.scored").toPandas()  # expect: ACT003[info] ~"model library"
model = LogisticRegression()
model.fit(scored[["a"]], scored["y"])

direct = lgb.Dataset(spark.table("gold.boost").toPandas())  # expect: ACT003[info] ~"model library"

# A chart or a file needs no whole table on the driver, whatever the file imports.
chart = spark.table("gold.sales").toPandas()  # expect: ACT003[warning] !~"model"
plt.plot(chart["day"], chart["amount"])
spark.table("gold.sales").toPandas().to_csv("/tmp/x.csv")  # expect: ACT003[warning]


# The labels of the model above are scored where it runs.
def score():
    from sklearn.metrics import accuracy_score

    pred = spark.table("ml.predictions").toPandas()  # expect: ACT003[info]
    return accuracy_score(pred["y"], pred["p"])
