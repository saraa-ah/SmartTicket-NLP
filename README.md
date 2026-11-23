# Smart Ticket Routing & Priority Classification Using NLP

## Overview

SmartTicket-NLP is a Natural Language Processing (NLP) project that aims to automatically classify customer support tickets based on their content.

The system is designed to predict the appropriate support department (`queue`) and ticket priority (`priority`) using the customer's complaint.

## Objectives

- Automate customer support ticket classification.
- Route tickets to the appropriate department.
- Predict ticket priority (Low, Medium, High).
- Reduce manual effort and improve support efficiency.

## Dataset

The project uses a multilingual customer support ticket dataset containing 28,587 records.

**Input:** Ticket subject and description (`subject`, `body`).

**Outputs:**
- `queue`: Support department (10 classes).
- `priority`: Ticket priority (3 classes).

## Technologies

- Python
- Natural Language Processing (NLP)
- Machine Learning
- Git & GitHub

## Workflow

1. Data Preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature Engineering
5. Model Training
6. Model Evaluation

## Status

In Progress — Data Preprocessing.
- Stage 4 – Hadeel: Tokenization, Lemmatization, Stopword Handling, Label Inspection, Train/Validation/Test Split.
- Stage 5 – Raneem: Feature Engineering, Text Vectorization, Class Imbalance Handling, Final Preprocessing Checks.

## Planned Models:

Multinomial Naive Bayes (Baseline)

Logistic Regression

Linear Support Vector Machine (Linear SVM)
