# Lesson 2 - Working with tables in pandas

## DataFrames
A DataFrame is a table with labeled rows and columns. Each column is a Series and has a single type. You usually create one by reading a file: `df = pd.read_csv("exams.csv")`. Use `df.head()` to see the first rows and `df.info()` to check column types and missing values.

## Selecting data
Select a column with `df["age"]` and several columns with `df[["age", "weight"]]`. Filter rows with a boolean condition: `df[df["age"] > 60]`. Use `.loc` to select by label and `.iloc` to select by position.

## Missing values
Missing values appear as NaN. `df.isna().sum()` counts them per column. You can drop rows with `dropna()` or fill values with `fillna()`. Dropping is simple but throws away information; filling with the median is a common default for skewed numeric columns. Always record which choice you made, because it changes the results.

## Grouping and aggregation
`groupby` splits the table into groups, applies a function and combines the result. For example `df.groupby("sex")["weight"].mean()` returns the mean weight for each sex. Common aggregations are mean, median, count, min and max.

## Joining tables
`pd.merge(left, right, on="patient_id")` combines two tables using a key column. The `how` argument controls which rows are kept: inner keeps only matching keys, left keeps every row of the left table. Check the number of rows before and after a merge to catch duplicated keys.
