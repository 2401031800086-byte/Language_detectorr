# Language Detection System

A machine learning app that identifies whether a sentence is **English, Hindi, Gujarati, Spanish or French**.

## How it works
Text is converted into character n-gram (1 to 3) TF-IDF features and classified with Multinomial Naive Bayes.

## Files
| File | Description |
|---|---|
| `app.py` | Streamlit user interface |
| `model.py` | Model building and accuracy test |
| `dataset.csv` | 100 short AI-written sentences, 20 per language |
| `requirements.txt` | Required Python libraries |
| `Project_Report.pdf` | Project overview and screenshots |

## How to run
```bash
pip install -r requirements.txt
python model.py
streamlit run app.py
```

## Result
100% accuracy on a test split of 20 sentences. The dataset is small, so accuracy on real-world text may be lower.

## Limitations
- Only five languages are supported. Other languages are still labelled as one of these.
- Very short or mixed-language text may be wrong.

## Technologies
Python, Pandas, Scikit-learn, Streamlit
