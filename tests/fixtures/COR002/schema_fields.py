from pyspark.sql import DataFrame


# A field of a schema is no Column, whatever its name: `not` stays (`~True` is -2, true).
def check(orders: DataFrame, key_type):
    for df_field in orders.schema:
        if not df_field.dataType == key_type:
            raise ValueError(df_field.name)
    for i, df_col in enumerate(orders.schema.fields):
        if not df_col.nullable:
            print(i)


# The shape that was reported and "fixed": compared with the field of an earlier pass.
def same_type(orders: DataFrame):
    key_type = None
    for df_field in orders.schema:
        if key_type is None:
            key_type = df_field.dataType
        elif not df_field.dataType == key_type:
            raise ValueError(df_field.name)


# The same where nothing says what `raw` is.
def same_type_untyped(raw):
    key_type = None
    for df_field in raw.schema.fields:
        if key_type is None:
            key_type = df_field.dataType
        elif not df_field.dataType == key_type:
            raise ValueError(df_field.name)


def same_type_in_a_name(orders: DataFrame):
    schema = orders.schema
    key_type = None
    for i, df_field in enumerate(schema.fields):
        if key_type is None:
            key_type = df_field.dataType
        elif not df_field.dataType == key_type:
            raise ValueError(i)


# A schema kept in a class, also by its base class.
class Table:
    def __init__(self, orders: DataFrame):
        self.schema = orders.schema


class Wide(Table):
    def check(self, key_type):
        for df_field in self.schema:
            if not df_field.dataType == key_type:
                raise ValueError(df_field.name)
