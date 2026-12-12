"""
Japanese Retention Predictor
Frank Atwood Jr  
This program creates a machine learning prediction model that will take all of my Japanese Anki reviews and determine whether or not the review was successful. The program uses logistic regression, analyzing multiple X features including days since review, previous successful reviews, previous failures, and whether the previous regular review was successful. 
"""

import sqlite3
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score
import matplotlib.pyplot as plt
import os

def main():
    ml_dataframe, full_dataframe = load_reviews()
    X, y = data_preparation(ml_dataframe)
    model, x_test, y_test = train_model(X, y)
    custom_prediction, accuracy = model_evaluation(model, x_test, y_test)
    confusion_matrix_graph(y_test, custom_prediction, accuracy)
    plt.show()
    additional_calculations(full_dataframe)

def load_reviews():
    # Initial connection to allow sqlite manipulation
    if os.path.exists('collection.anki2'):
        connection = sqlite3.connect('collection.anki2')
    else:
        print("Please open directly in the Semester Project folder containing the main.py file and try again")
        exit()

    # Actual machine learning dataframe that pulls particular columns needed to evaluate X features. Only includes columns that are actually used to calculate features.
    ml_dataframe = pd.read_sql_query('SELECT revlog.id, revlog.cid, ease, revlog.type FROM revlog JOIN cards ON revlog.cid = cards.id ' \
    'JOIN notes ON cards.nid = notes.id ' \
    'WHERE cards.did IN (1691725909438, 1691370644857, 1758915141730, 1758914389578) AND revlog.type < 4', connection
                                )

    # Full database including additional data to calculate data in the "additional_calculations" function that is not needed for the actual machine learning model.
    full_dataframe = pd.read_sql_query('SELECT revlog.id, revlog.cid, ease, lastIvl, time, revlog.type, flds, due, revlog.ivl, revlog.factor, reps FROM revlog JOIN cards ON revlog.cid = cards.id JOIN notes ON cards.nid = notes.id WHERE cards.did IN (1691725909438, 1691370644857, 1758915141730, 1758914389578)', connection)

    connection.close()

    return ml_dataframe, full_dataframe

def data_preparation(ml_dataframe):
    ml_dataframe = ml_dataframe.sort_values(['cid', 'id'])

    # Creating 4 X features for logistic regression, including adding a "Successful" column to determine if the current review was successful or not.
    # This Successful column allowed me to determine Previous Successes, Previous Failures, and Previous Regular Review Successful.
    ml_dataframe['Days Since Review'] = ml_dataframe.groupby('cid')['id'].diff() / 86400000
    ml_dataframe['Successful'] = ml_dataframe['ease'] > 1
    ml_dataframe['Previous Successes'] = ml_dataframe.groupby('cid')['Successful'].cumsum().groupby(ml_dataframe['cid']).shift().astype('Int64')
    inverted = ~ml_dataframe['Successful']

    # The below column was particularly tricky, needing to use groupby twice gave me trouble. Initially I was attempting to cumsum on a NaN value and receiving an error.
    # Two groupby() calls needed due to cumsum() returning a Series that is no longer grouped.
    ml_dataframe['Previous Failures'] = inverted.groupby(ml_dataframe['cid']).cumsum().groupby(ml_dataframe['cid']).shift().astype('Int64')

    # Creating a new dataframe with only type = 1, since in Anki, this signifies a regular scheduled review (as opposed to relearning, custom, etc).
    full_training_dataframe = ml_dataframe.query('type == 1').sort_values('id')
    full_training_dataframe['Previous Regular Review Successful'] = full_training_dataframe.groupby('cid')['Successful'].shift()

    # Dropping empty values from Previous Regular Review Successful, necessary because the shift creates null (NaN) values which are unacceptable when fitting a model.
    full_training_dataframe = full_training_dataframe.dropna()

    # Creating x and y axis's with x representing only the data needed to train/make a prediction and y representing whether the respective training/prediction was correct/incorrect.
    X = full_training_dataframe[['Days Since Review', 'Previous Successes', 'Previous Failures', 'Previous Regular Review Successful']]
    y = full_training_dataframe['Successful']
    return X, y

def train_model(X, y):
    """
    This splits the original x and y Dataframes into two separate lists for each variable, one for training the model and one for testing it. The test size being .20 allocates 20% as leftover data and 80% as training data. 
    The class_weight variable being set to balanced helps with an imbalanced class (ground truth).
    Shuffle is set to false since the order of the data must be chronological for multiple features to work as intended.
    """
    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size = 0.20, shuffle=False)
    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=1000))

    # Training and fitting the model
    model.fit(x_train, y_train)
    return model, x_test, y_test
    
def model_evaluation(model, x_test, y_test):
    # Using a custom prediction to adjust threshold, casting to astype(int) so that the answer is a 0 or 1 for logistic regression.
    custom_prediction = (model.predict_proba(x_test)[:, 0] <= 0.48).astype(int)
    accuracy = accuracy_score(y_test, custom_prediction)

    return custom_prediction, accuracy

def confusion_matrix_graph(y_test, custom_prediction, accuracy):
    # Confusion Matrix graph that visually displays the number of predictions correct and incorrect as a 2x2 matrix.
    matrix = ConfusionMatrixDisplay.from_predictions(y_test, custom_prediction, display_labels=['Forgotten', 'Remembered'],)
    tn = (matrix.confusion_matrix[0,0] / (matrix.confusion_matrix[0,0] + matrix.confusion_matrix[0, 1]) * 100)
    fp = 100 - tn
    fn = (matrix.confusion_matrix[1,0] / (matrix.confusion_matrix[1,0] + matrix.confusion_matrix[1,1]) * 100)
    tp = 100 - fn
    # The below code changes the text of the matrix quadrants, allowing for a more detailed description and data.
    matrix.text_[0,0].set_text(f'Correctly Predicted \nForgotten Reviews: \n{matrix.confusion_matrix[0,0]}\n\nPercent: {tn:.1f}%')
    matrix.text_[0,1].set_text(f'Incorrectly Predicted \nRemembered Reviews: \n{matrix.confusion_matrix[0,1]}\n\nPercent: {fp:.1f}%')
    matrix.text_[1,0].set_text(f'Incorrectly Predicted \nForgotten Reviews: \n{matrix.confusion_matrix[1,0]}\n\nPercent: {fn:.1f}%')
    matrix.text_[1,1].set_text(f'Correctly Predicted \nRemembered Reviews: \n{matrix.confusion_matrix[1,1]}\n\nPercent: {tp:.1f}%')

    plt.suptitle('Anki Review Prediction Confusion Matrix')
    plt.title(f'Total accuracy: {accuracy * 100:.2f}%')

def additional_calculations(full_dataframe):
    # The below section finds the word with the most reviews, the unique id (cid) of that card, splits it using str.split and Anki's unique field splitter (\x1f), and finds the total number of that particular word. 
    cid = full_dataframe['cid'].value_counts().idxmax()
    most_frequent_word = full_dataframe.query('cid == @cid')['flds'].str.split('\x1f', expand=True)
    most_frequent_word_count = len(full_dataframe.query('cid == @cid'))
    print(f'The word I have reviewed the most times is: {most_frequent_word[0].iloc[0]}, with a total number of {most_frequent_word_count}')

    # Below section calculates average time a review was conducted at across entire dataframe
    # https://stackoverflow.com/questions/26089670/unable-to-apply-methods-on-timestamps-using-series-built-ins | Fantastic Stack Overflow forum that helped me work with localizing the timezone.
    review_times = pd.to_datetime(full_dataframe['id'], unit='ms').dt.tz_localize('UTC').dt.tz_convert('America/Denver')
    # The below lines take the review times' hour and minute variables and convert them to just minutes, allowing for an average to be calculated. 
    # After the average is calculated, the average minutes value is converted back to hours and minutes.
    review_times = review_times.dt.hour * 60 + review_times.dt.minute
    average_time_of_review = review_times.sum() / len(review_times)
    average_time_of_review_hours = int(average_time_of_review // 60) 
    average_time_of_review_minutes = int(average_time_of_review % 60)
    
    print(f"Average time of review across entire dataframe: {average_time_of_review_hours}:{average_time_of_review_minutes}")

if __name__ == "__main__":
    main()