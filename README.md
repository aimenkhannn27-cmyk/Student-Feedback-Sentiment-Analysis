# Student Feedback Sentiment Analysis: Basic RNN vs LSTM

## Overview
Binary sentiment classification of student feedback comments using Basic RNN and LSTM models trained from scratch with PyTorch.

## Dataset
- File used: /kaggle/input/datasets/aimenkhan1/student-feedback-sentiment/student_feedback_sentiment.csv
- Source: https://huggingface.co/datasets/Hannes111/student_feedback_sentiment
- Original Kaggle source: https://www.kaggle.com/datasets/brarajit18/student-feedback-dataset
- Neutral examples were excluded; only positive and negative labels were used.
- Dataset is third-party/public, not personally collected.

Check the dataset licence and usage terms before redistributing the CSV.

## Method
- Text cleaning and lowercasing
- Vocabulary built from training text only
- 70% train / 15% validation / 15% test, stratified
- Same splits and vocabulary for both models
- Randomly initialized embeddings and recurrent layers
- Packed sequences to ignore padding
- BCEWithLogitsLoss with positive-class weighting
- Best checkpoint selected using validation macro F1

## Reproduce
1. Open the notebook in Kaggle.
2. Add the student_feedback_sentiment.csv dataset as an input.
3. Run all cells from top to bottom.

## Results
See the Results folder for model_comparison.csv, confusion matrices and metrics.

## Limitations
The dataset is relatively small and has subjective/ambiguous labels. Results should not be treated as a production-grade student-feedback classifier.
