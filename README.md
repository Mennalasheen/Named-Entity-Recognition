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
  <img width="1910" height="830" alt="Screenshot (1884)" src="https://github.com/user-attachments/assets/52172c33-7d35-4669-bdae-5efc080e22ac" />
  -Selection Page
<img width="1543" height="920" alt="Screenshot (1886)" src="https://github.com/user-attachments/assets/0642f115-efc6-402e-b5f5-059ab8a87fce" />
-App Info Page
<img width="1567" height="752" alt="Screenshot (1887)" src="https://github.com/user-attachments/assets/815b2d96-2ccb-49d7-a426-f206af14a65b" />
<img width="1439" height="390" alt="Screenshot (1888)" src="https://github.com/user-attachments/assets/fbb92b99-f78b-4950-ae03-1619d68acceb" />


- Text input for entity recognition
- Detection of named entities in English text
  <img width="1259" height="782" alt="Screenshot (1889)" src="https://github.com/user-attachments/assets/9a818dfa-27f7-4773-83f1-049d03c2460b" />

- Displays entity labels (Person, Organization, Location, and Miscellaneous)
- Modern user interface with custom backgrounds
<img width="1403" height="825" alt="Screenshot (1890)" src="https://github.com/user-attachments/assets/4c514dfa-a91d-446c-8a4e-46784c294e4d" />
