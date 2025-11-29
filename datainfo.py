import pandas as pd
from IPython.display import display

df = pd.read_csv('promedios_2024_ps.csv',skiprows=9)

display(df.head())

