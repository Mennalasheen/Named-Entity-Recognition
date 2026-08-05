# Named Entity Recognition using BERT

This notebook implements a Named Entity Recognition (NER) system by fine-tuning the **BERT Base Uncased** model on the **CoNLL-2003** dataset.

The project includes:
- Data loading and preprocessing
- Tokenization and label alignment
- Fine-tuning BERT for token classification
- Model evaluation using Precision, Recall, F1-score, and Accuracy
- Saving the trained model for deployment

The trained model recognizes the following entity types:
- Person (PER)
- Organization (ORG)
- Location (LOC)
- Miscellaneous (MISC)

This Streamlit application provides an interactive interface for the trained BERT Named Entity Recognition model.

Features:
- User authentication (Login/Signup)
- Text input for entity recognition
- Detection of named entities in English text
- Displays entity labels (Person, Organization, Location, and Miscellaneous)
- Modern user interface with custom backgrounds
