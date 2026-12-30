\# Wine Quality Prediction Using Machine Learning



\## Project Overview

This project predicts wine quality using the UCI Wine Quality dataset containing red and white wine records.



\## Dataset

\- Red Wine Records: 1599

\- White Wine Records: 4898

\- Combined Records: 6497

\- Cleaned Records: 5320

\- Duplicate Records Removed: 1177

\- Missing Values: 0



\## Data Analysis

\- Wine quality distribution

\- Red vs White wine analysis

\- Alcohol vs Quality analysis

\- Correlation heatmap



\## Data Preprocessing

\- Combined red and white datasets

\- Removed duplicate records

\- Checked missing values

\- Created additional features



\## Machine Learning Models



| Model | Original Accuracy | Improved Accuracy |

|---|---:|---:|

| Random Forest | 51.41% | 52.16% |

| SGD Classifier | 51.88% | 48.78% |

| SVC | 53.57% | 54.70% |



\## Feature Engineering

\- Total Acidity

\- Sulfur Ratio

\- Alcohol Density Ratio



\## Feature Importance

Important features include:

\- Alcohol

\- Density

\- Chlorides

\- Free Sulfur Dioxide



\## Sample Prediction

Predicted Wine Quality: 5



\## Conclusion

SVC achieved the highest accuracy of 54.70% after feature engineering. Prediction performance is limited for quality classes with fewer samples.



\## Tools Used

\- Python

\- Pandas

\- NumPy

\- Matplotlib

\- Seaborn

\- Scikit-learn

\- Joblib

