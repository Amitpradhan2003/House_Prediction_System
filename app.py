from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load ML model
model = joblib.load("house_model.joblib")

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        
        cols = ['MedInc', 'HouseAge', 'Population', 'AveOccup', 'AveRooms', 'Longitude']
        values = []

        for col in cols:
            val = float(request.form.get(col))
            values.append(val)

        values = np.array(values).reshape(1, -1)
        prediction = model.predict(values)[0]

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
