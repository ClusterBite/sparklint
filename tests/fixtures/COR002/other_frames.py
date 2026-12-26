import expectations
import polars as pl
from fugue import DataFrame as FugueFrame
from pyspark.sql import DataFrame
from pyspark.sql.types import StructType


# Tested against another library's class: not known to be a Spark frame.
def split(good_df, scope):
    if not isinstance(good_df, pl.DataFrame) or not good_df.height:
        return None
    return good_df


def reset(df, res):
    if res is not df and isinstance(df, FugueFrame) and df.has_metadata:
        res.reset_metadata(df.metadata)


# A streaming query behind a name that was guessed to be a frame.
def start(source_df):
    return source_df


query = start(None)
if query and query.isActive:
    print(query.lastProgress)


@expectations.check(target="t")
def checked() -> DataFrame:
    return source


checked_query = checked()
if checked_query and checked_query.isActive:
    print(checked_query.lastProgress)


# Parts of a schema are plain Python values.
def same_schema(df: DataFrame, schema: StructType) -> bool:
    df_schema = df.schema
    for i in range(len(schema)):
        df_field = df_schema[i]
        other = schema.fields[i]
        if df_field.name != other.name or df_field.dataType != other.dataType:
            return False
    return True


# The nearest real one: a frame known only by its name.
def active(good_df, scope):
    return good_df.filter(good_df.height > 1 and good_df.width > 2)  # expect: COR002
