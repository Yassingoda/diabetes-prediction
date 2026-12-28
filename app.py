from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load the trained model + preprocessing objects saved in Step 7 of the notebook
model = pickle.load(open('model/model.pkl', 'rb'))
scaler = pickle.load(open('model/scaler.pkl', 'rb'))
imputer = pickle.load(open('model/imputer.pkl', 'rb'))

# Must match the exact column order used during training
FEATURE_ORDER = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
                  'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    # Pull the 8 form fields in the correct order
    input_data = [float(request.form[feat]) for feat in FEATURE_ORDER]
    input_array = np.array(input_data).reshape(1, -1)

    # Same preprocessing pipeline used during training: impute -> scale -> predict
    input_imputed = imputer.transform(input_array)
    input_scaled = scaler.transform(input_imputed)

    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    result = "Diabetic" if prediction == 1 else "Not Diabetic"
    return render_template(
        'result.html',
        result=result,
        probability=f"{probability * 100:.1f}%",
        inputs=dict(zip(FEATURE_ORDER, input_data))
    )


if __name__ == '__main__':
    app.run(debug=True)
