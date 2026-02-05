import pandas as pd

df = pd.read_parquet("/home/dell/code/cyxy/so100/LEROBOT_HOME/yinxinyuchen/value_false0/data/chunk-000/episode_000001_value.parquet")

print(df[["value_target"]].head(20))

print(df["value_target"].describe())
