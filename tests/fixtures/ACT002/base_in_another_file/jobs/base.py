from abc import ABC, abstractmethod

from pyspark.sql import DataFrame, SparkSession


class Job(ABC):
    name: str = "job"
    source: DataFrame
    target = None

    def __init__(self, spark: SparkSession):
        self.spark = spark
        self.sample = spark.table("a.b").limit(5)

    def read(self) -> DataFrame:
        return self.spark.table("a.b")

    def plain(self):
        return self.spark.table("a.b")

    def few(self):
        return self.spark.table("a.b").limit(5)

    def cleaned(self):
        return self.few()

    @property
    def session(self) -> SparkSession:
        return self.spark

    @abstractmethod
    def run(self):
        ...
