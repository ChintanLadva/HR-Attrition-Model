from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Trained Pipeline model load karein
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        # Form se values lena
        input_data = pd.DataFrame([{
            'Age': int(request.form['Age']),
            'MonthlyIncome': float(request.form['MonthlyIncome']),
            'OverTime': request.form['OverTime'],
            'BusinessTravel': request.form['BusinessTravel'],
            'Gender': request.form['Gender'],
            'MaritalStatus': request.form['MaritalStatus']
        }])

        # Prediction nikalna
        prediction = model.predict(input_data)[0]

        # Seedha Yes ya No mein convert karna
        if prediction == 1 or prediction == 'Yes':
            result_text = "Yes"
        else:
            result_text = "No"

        return render_template('index.html', prediction_text=result_text)

if __name__ == '__main__':
    app.run(debug=True)
