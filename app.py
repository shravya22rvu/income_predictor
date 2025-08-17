# pylint: skip-file
from flask import Flask, render_template, request
import pickle
import numpy as np

# Load your trained model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # --- Numeric features ---
        age = int(request.form["age"])
        education_num = int(request.form["education_num"])
        capital_gain = int(request.form["capital_gain"])
        capital_loss = int(request.form["capital_loss"])

        # --- Categorical features ---
        relationship = request.form["relationship"]
        occupation = request.form["occupation"]
        marital_status = request.form["marital_status"]

        # --- Mapping categorical features to numbers (same as during training) ---
        relationship_map = {
            'Not-in-family': 0,
            'Unmarried': 1,
            'Own-child': 2,
            'Other-relative': 3,
            'Husband': 4,
            'Wife': 5
        }

        occupation_map = {
            '?': 0,
            'Exec-managerial': 1,
            'Machine-op-inspct': 2,
            'Prof-specialty': 3,
            'Other-service': 4,
            'Adm-clerical': 5,
            'Craft-repair': 6,
            'Transport-moving': 7,
            'Handlers-cleaners': 8,
            'Sales': 9,
            'Farming-fishing': 10,
            'Tech-support': 11,
            'Protective-serv': 12,
            'Armed-Forces': 13,
            'Priv-house-serv': 14
        }

        marital_status_map = {
            'Widowed': 0,
            'Divorced': 1,
            'Separated': 2,
            'Never-married': 3,
            'Married-civ-spouse': 4,
            'Married-spouse-absent': 5,
            'Married-AF-spouse': 6
        }

        # Map categorical values
        rel = relationship_map[relationship]
        occ = occupation_map[occupation]
        mar = marital_status_map[marital_status]

        # --- Arrange features in the order your model expects ---
        # Example order (adjust if your model expects a different order):
        features = np.array([[capital_gain, education_num, age, rel, occ, capital_loss, mar]])

        # --- Predict ---
        prediction = int(model.predict(features)[0])
        result = ">50K" if prediction == 1 else "<=50K"

        return render_template("result.html", prediction=result)

    except Exception as e:
        return f"Error: {e}"

if __name__ == "__main__":
    app.run(debug=True)
    
# 22	Private	310152	Some-college	10	Never-married	Protective-serv	Not-in-family	White	Male	0	0	40	United-States	<=50K
# 74	State-gov	88638	Doctorate	16	Never-married	Prof-specialty	Other-relative	White	Female	0	3683	20	United-States	>50K