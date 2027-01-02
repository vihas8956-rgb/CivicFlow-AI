# CivicFlow AI

CivicFlow AI is a Streamlit prototype for registering and tracking civic
complaints. It helps route reports about local public issues to the suggested
department and gives administrators a simple dashboard for managing them.

## Features

- Register complaints with a name, location, and description.
- Suggest a complaint category using a local machine-learning text classifier.
- Recommend a department based on the selected category.
- Estimate complaint priority using keyword-based rules.
- Enter a location manually or request browser GPS coordinates.
- Submit a complaint by voice in the senior-citizen voice flow.
- View complaint counts, filter/manage complaints, and track a complaint by ID.
- Store complaints in a local SQLite database.

## Machine-learning classifier

The category classifier is a local scikit-learn pipeline that combines word and
character TF-IDF features with Logistic Regression. It is trained at runtime
from a small, built-in set of example complaints in English, Hinglish, and
Hindi. No model API key is needed, and complaint text is not sent to an external
AI service.

This is a prototype classifier, not a pretrained LLM or a model trained on a
large real-world complaint dataset. Its confidence is only an estimate. When a
prediction is below the confidence threshold, the app falls back to the
existing keyword rules. Citizens can also review and change the suggested
category before submitting. Priority detection currently uses keyword rules,
not the ML model.

## Requirements

- Python 3.10 or later
- pip

## Run locally

From the project directory, install the dependencies and start Streamlit:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit in your browser. The SQLite database
(`civicflow.db`) is created in the project directory when the app starts.

## Project files

- `app.py` — Streamlit interface and complaint workflows.
- `complaint_classifier.py` — example data and local ML classification pipeline.
- `database.py` — SQLite schema and complaint data operations.
- `requirements.txt` — Python dependencies.
- `senior_voice_component/` — browser-based voice complaint interface.

## Notes

- Browser GPS and voice input may require browser permissions and compatible
  browser support.
- The database is local to the machine running the app; it is not a shared
  cloud database.
- Review suggested categories and priorities before using the prototype for
  operational decisions.
