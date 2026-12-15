\# SMS Spam Detection Using NLP and Machine Learning



An end-to-end Natural Language Processing (NLP) project that classifies SMS messages as \*\*Spam\*\* or \*\*Ham (Legitimate)\*\* using machine learning.



This project explores text preprocessing, TF-IDF feature extraction, Linear Support Vector Machines, feature engineering, model evaluation, error analysis, and Streamlit deployment.



\## Project Overview



The objective is to build a machine learning model that identifies unwanted SMS messages while minimizing legitimate messages incorrectly classified as spam.



Two experiments were developed:



\- \*\*V1:\*\* Word-level TF-IDF + Linear Support Vector Machine.

\- \*\*V2:\*\* Word-level TF-IDF + Character-level TF-IDF + Contextual Features + Linear Support Vector Machine.



V1 was selected as the final production candidate based on its test performance.



\## Dataset



\- Dataset: SMS Spam Collection

\- Total messages after cleaning and deduplication: 5,169

\- Ham messages: 4,516

\- Spam messages: 653



| Class | Messages |

|---|---:|

| Ham | 4,516 |

| Spam | 653 |

| Total | 5,169 |



\### Dataset Split



Stratified train-validation-test split:



| Split | Records |

|---|---:|

| Training | 3,308 |

| Validation | 827 |

| Test | 1,034 |



Random state: `2026`



\## Technologies Used



\- Python 3.11

\- Pandas

\- NumPy

\- Scikit-learn

\- SciPy

\- TF-IDF Vectorization

\- Linear Support Vector Machine

\- Regular Expressions

\- Joblib

\- Streamlit

\- Jupyter Notebook



\## Project Workflow



1\. Data loading and inspection

2\. Data cleaning and duplicate removal

3\. Text normalization and contraction handling

4\. Stratified data splitting

5\. Word-level TF-IDF feature extraction

6\. Character-level TF-IDF feature extraction for V2

7\. Contextual feature engineering for V2

8\. Linear SVM model training

9\. Validation and threshold optimization

10\. Confusion matrix and error analysis

11\. Final test evaluation

12\. Model serialization

13\. Streamlit application development



\## Model Experiments



\### V1 — Word TF-IDF + Linear SVM



Model configuration:



\- Algorithm: LinearSVC

\- C: 1.0

\- Class weight: balanced

\- N-gram range: (1, 2)

\- Minimum document frequency: 2

\- Maximum features: 10,000

\- Actual vocabulary size: 8,064

\- Classification threshold: 0.19948364044947575



\### V2 — Word + Character TF-IDF + Contextual Features



Feature engineering:



| Feature Type | Features |

|---|---:|

| Word-level TF-IDF | 8,064 |

| Character-level TF-IDF | 18,368 |

| Contextual features | 20 |

| Total | 26,452 |



The contextual features include suspicious links, urgent language, financial rewards, account warnings, message length, word count, and other message characteristics.



V2 was trained using the same preprocessing and data splits as V1.



\## Final Model Comparison



Test-set performance:



| Metric | V1 | V2 Tuned |

|---|---:|---:|

| Accuracy | 99.13% | 98.65% |

| Spam Precision | 100.00% | 96.80% |

| Spam Recall | 93.13% | 92.37% |

| Spam F1-score | 96.44% | 94.53% |

| False Positives | 0 | 4 |

| False Negatives | 9 | 10 |



\### Final Model Selection



V1 was selected as the production candidate because it achieved stronger results across all reported test metrics.



An important finding was that adding more features did not automatically improve model performance.



The additional character-level and contextual features in V2 increased model complexity without improving final test results.



\## Streamlit Application



The project includes an interactive web application for classifying SMS messages.



Application features:



\- Enter an SMS message.

\- Predict Spam or Ham.

\- Display the model decision score.

\- Inspect normalized message text.

\- Load the saved model automatically.



\### Run Locally



Clone the repository:



```bash

git clone https://github.com/beginnercoder9099/sms-spam-detection-nlp.git

cd sms-spam-detection-nlp

```



Install dependencies:



```bash

pip install -r requirements.txt

```



Run the application:



```bash

streamlit run app/app.py

```



\## Project Structure



```text

sms-spam-detection-nlp/

│

├── app/

│   └── app.py

│

├── data/

│   └── processed/

│       └── sms\_spam\_processed.csv

│

├── Models/

│   └── sms\_spam\_model.joblib

│

├── Notebooks/

│   ├── Project\_04\_SMS\_Spam\_NLP.ipynb

│   └── Project\_04\_SMS\_Spam\_Detection\_V2.ipynb

│

├── reports/

│   ├── final\_test\_predictions.csv

│   ├── validation\_model\_comparison.csv

│   └── validation\_threshold\_search.csv

│

├── README.md

├── requirements.txt

└── .gitignore

```



\## Limitations



\- The dataset is relatively small and imbalanced.

\- The model may not recognize all modern phishing and financial scam patterns.

\- Some legitimate promotional messages may resemble spam.

\- False positives and false negatives are possible.

\- Test performance does not guarantee performance on new real-world SMS populations.



\## Future Improvements



\- Evaluate on newer SMS spam datasets.

\- Explore multilingual SMS classification.

\- Experiment with advanced NLP models.

\- Investigate transformer-based text classification.

\- Add model explainability.

\- Improve detection of phishing and impersonation messages.



\## Conclusion



This project demonstrates an end-to-end NLP classification workflow, from raw text preprocessing to model development, comparative experimentation, evaluation, and deployment.



The final production candidate is a TF-IDF + Linear SVM classifier, achieving \*\*99.13% test accuracy and 96.44% spam F1-score\*\* on the evaluated test set.



\---



\*\*Dataset note:\*\* Verify the original dataset's attribution and redistribution terms before publishing dataset files. The reported metrics apply to the evaluated dataset and split and are not a guarantee of real-world performance.

