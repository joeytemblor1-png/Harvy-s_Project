# Water Resources Analytics Dashboard

Streamlit app for the midterm project: descriptive analytics, predictive analytics (ROC curves, what-if scoring)
and supervised models (Naive Bayes, Decision Tree, Logistic Regression) on the Physical Supply Table for Water Resources.

## Run
    python -m venv .venv
    .venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
    pip install -r requirements.txt
    streamlit run app.py

## Files
- app.py         main page: sidebar, tabs, layout
- data_utils.py  loading (skips the title row), cleaning, validation
- ml_utils.py    models and evaluation, same settings as the Colab notebook
- charts.py      every visualization
- styles.py      theme / CSS
- data/water_raw.csv  bundled sample dataset (used when nothing is uploaded)

Edit PROJECT_TITLE, AUTHOR and COURSE at the top of app.py before submitting.
