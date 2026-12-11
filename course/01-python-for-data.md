# Lesson 1 - Python for data analysis

## Why Python
Python is the most common language for data work because the same code can load a spreadsheet, clean it, fit a model and draw a chart. The core libraries are NumPy for arrays, pandas for tables, Matplotlib for plots and scikit-learn for machine learning.

## Variables and types
A variable is a name that points to a value. The basic types are int (whole numbers), float (decimal numbers), str (text) and bool (True or False). Python is dynamically typed: the type belongs to the value, not to the variable, so `x = 3` and later `x = "three"` is allowed.

## Lists and dictionaries
A list keeps items in order and can be changed: `heights = [1.62, 1.75, 1.80]`. Indexing starts at zero, so `heights[0]` is the first item. A dictionary maps keys to values: `patient = {"id": 7, "age": 54}`. Use a list when order matters and a dictionary when you look things up by name.

## Loops and functions
A for loop repeats a block for each item: `for h in heights: print(h)`. A function packages code you want to reuse. It is defined with `def`, receives parameters and returns a value with `return`. Small functions with clear names make analysis easier to test and to read.

## NumPy arrays
A NumPy array stores numbers of the same type in a contiguous block of memory. Operations are vectorized: `arr * 2` multiplies every element without a Python loop, which is usually tens of times faster. Prefer vectorized operations over explicit loops when working with numbers.
