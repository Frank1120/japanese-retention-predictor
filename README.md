# Presentation Upload
[Python Semester Project - Frank Atwood Jr.pdf](https://github.com/user-attachments/files/36251429/Python.Semester.Project.-.Frank.Atwood.Jr.pdf)


# Japanese Retention Predictor
- This program uses Logistic Regression with multiple input features to predict whether an Anki review was remembered or forgotten. 

## Functionality
- Connects an sqlite database into Python using the sqlite3 package.
- Uses pandas dataframes to extract and manipulate data, allowing for machine learning implementation.
- Uses sklearn to train and fit a model using Logistic Regression.
- Uses a custom prediction threshold to return a 1 (success) or 0 (failure).
- Implements a confusion matrix with custom quadrant descriptors to convey model accuracy.
- Calculates additional statistics that can be expanded on in the future (most common word, average time of review, etc).

## Used Technology
- Python
- sqlite3
- pandas
- sklearn
- matplotlib

## Requirements
- Install pandas (python -m pip install pandas)
- Install sklearn (python -m pip install scikit-learn)
- Install matplotlib (python -m pip install matplotlib)

## How to Run
- Open the folder with the main.py and collection.anki2 file directly in an IDE.
- Run the program.

## About
- This Python project was a program that I created for a final semester project assignment during my Python course. It uses machine learning concepts learned in class along with additional external learning about pandas dataframes/series and sqlite to create a Logistic Regression model that predicts a successful or unsuccessful flashcard review.  
