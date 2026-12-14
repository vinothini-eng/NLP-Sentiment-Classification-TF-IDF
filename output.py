Python 3.14.5 (tags/v3.14.5:5607950, May 10 2026, 10:43:50) [MSC v.1944 64 bit (AMD64)] on win32
Enter "help" below or click "Help" above for more information.

======= RESTART: C:\Users\Vinothini\Desktop\deathon intern\task4\task4.py ======
Dataset Preview:
   review_id                                        review_text sentiment
0          1  The product quality is exceptional, exceeded a...  positive
1          2  Terrible customer service and the item arrived...  negative
2          3  Average performance, decent for the price poin...   neutral
3          4  Absolutely love this! Easy to setup, robust, a...  positive
4          5  Stopped working after two days. Extremely disa...  negative

Dataset Shape: (10, 3)

Missing Values:
review_id      0
review_text    0
sentiment      0
dtype: int64

Sentiment Distribution:
sentiment
positive    5
negative    4
Name: count, dtype: int64
[nltk_data] Downloading package stopwords to
[nltk_data]     C:\Users\Vinothini\AppData\Roaming\nltk_data...
[nltk_data]   Package stopwords is already up-to-date!
[nltk_data] Downloading package wordnet to
[nltk_data]     C:\Users\Vinothini\AppData\Roaming\nltk_data...
[nltk_data]   Package wordnet is already up-to-date!
[nltk_data] Downloading package omw-1.4 to
[nltk_data]     C:\Users\Vinothini\AppData\Roaming\nltk_data...
[nltk_data]   Package omw-1.4 is already up-to-date!

Cleaned Reviews:
                                         review_text                                     cleaned_review
0  The product quality is exceptional, exceeded a...   product quality exceptional exceeded expectation
1  Terrible customer service and the item arrived...  terrible customer service item arrived complet...
3  Absolutely love this! Easy to setup, robust, a...  absolutely love easy setup robust work flawlessly
4  Stopped working after two days. Extremely disa...  stopped working two day extremely disappointed...
5  Customer support helped resolve my setup quest...  customer support helped resolve setup question...

TF-IDF Shape: (9, 59)

Training Shape: (7, 59)
Testing Shape: (2, 59)

Both Models Trained Successfully!

--------------------------------
Naive Bayes
--------------------------------
Accuracy: 0.5
Precision: 0.5
Recall: 1.0
F1 Score: 0.6666666666666666

Classification Report:
              precision    recall  f1-score   support

           0       0.00      0.00      0.00         1
           1       0.50      1.00      0.67         1

    accuracy                           0.50         2
   macro avg       0.25      0.50      0.33         2
weighted avg       0.25      0.50      0.33         2


--------------------------------
Logistic Regression
--------------------------------
Accuracy: 0.5
Precision: 0.5
Recall: 1.0
F1 Score: 0.6666666666666666

Classification Report:
              precision    recall  f1-score   support

           0       0.00      0.00      0.00         1
           1       0.50      1.00      0.67         1

    accuracy                           0.50         2
   macro avg       0.25      0.50      0.33         2
weighted avg       0.25      0.50      0.33         2


Review: This product is amazing and I really love it
Naive Bayes Prediction: Positive
Logistic Regression Prediction: Positive

Review: Very bad quality and disappointing product
Naive Bayes Prediction: Positive
Logistic Regression Prediction: Positive

Review: The product is excellent and easy to use
Naive Bayes Prediction: Positive
Logistic Regression Prediction: Positive

NLP Sentiment Classification Completed!
