from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder
import json

# Initialize the Flask app
app = Flask(__name__)

# Load the trained model and data
model = joblib.load('models/random_forest_model.pkl')

crop_model = joblib.load('models/crop_recommendation.pkl')
with open("models/crop_mapping.json", "r") as f:
    crop_mapping = json.load(f)

fertilizer_recommendation_model = joblib.load('models/fertilizer_recommendation_model.pkl')
le_soil = joblib.load('models/soil_encoder.pkl')
le_crop = joblib.load('models/crop_encoder.pkl')
scaler = joblib.load('models/scaler.pkl')


# List of encoded columns used in the trained model
encoded_columns = model.feature_names_in_

# Function to preprocess the input data for crop yield prediction
def preprocess_input(crop, season, state, area, production, annual_rainfall, fertilizer, pesticide):
    # Create a dictionary from the input data
    input_data = {
        'Crop': [crop],
        'Season': [season],
        'State': [state],
        'Area': [area],
        'Production': [production],
        'Annual_Rainfall': [annual_rainfall],
        'Fertilizer': [fertilizer],
        'Pesticide': [pesticide]
    }

    # Convert input data to DataFrame
    input_df = pd.DataFrame(input_data)

    # Apply the same pd.get_dummies() transformation as in the original dataset
    input_df_encoded = pd.get_dummies(input_df, columns=['Crop', 'Season', 'State'])

    # Add any missing columns with a value of 0 (in case the input doesn't have all categories)
    for col in encoded_columns:
        if col not in input_df_encoded.columns:
            input_df_encoded[col] = 0

    # Reorder columns to match the training data columns
    input_df_encoded = input_df_encoded[encoded_columns]

    return input_df_encoded


# Route for the home page
@app.route('/')
def home():
    return render_template('index.html')


# Route for predicting the yield
@app.route('/yield_predict', methods = ['POST', 'GET'])
def yield_predict():
    if request.method == 'POST':
        # Get the form data from the HTML form
        crop = request.form['crop']
        season = request.form['season']
        state = request.form['state']
        area = float(request.form['area'])
        production = float(request.form['production'])
        annual_rainfall = float(request.form['annual_rainfall'])
        fertilizer = float(request.form['fertilizer'])
        pesticide = float(request.form['pesticide'])

        # Preprocess input data
        input_data_encoded = preprocess_input(crop, season, state, area, production, annual_rainfall, fertilizer, pesticide)

        # Predict the yield using the pre-trained model
        predicted_yield = model.predict(input_data_encoded)
        # Render the result in the HTML template
        return render_template('results.html', prediction=predicted_yield[0])
    return render_template('yield_prediction.html')


# Route for crop recommendation
@app.route('/crop_recommendation', methods = ['POST', 'GET'])
def crop_recommendation():
    if request.method == 'POST':
        # Accessing the form data
        nitrogen = request.form.get('nitrogen')
        phosphorus = request.form.get('phosphorus')
        potassium = request.form.get('potassium')
        temperature = request.form.get('temperature')
        humidity = request.form.get('humidity')
        ph = request.form.get('ph')
        rainfall = request.form.get('rainfall')

        data = np.array([nitrogen, phosphorus, potassium, temperature, humidity, ph, rainfall])
        data = data.reshape(1, -1)
        # Predict the yield using the pre-trained model
        predicted = crop_model.predict(data)
        predicted_crop = crop_mapping[str(predicted[0])]
        # Render the result in the HTML template
        return render_template('results.html', prediction=predicted_crop)
    return render_template('crop_recommendation.html')


# Route for fertilizer recommendation
@app.route('/fertilizer_recommendation', methods = ['POST', 'GET'])
def fertilizers_recommendation():
    soil_types = [soil.lower() for soil in ['clay', 'silt', 'sand', 'loam', 'peat', 'chalk', 'sandy']]
    crop_types = [crop.lower() for crop in ['Barley', 'Cotton', 'Ground Nuts', 'Maize', 'Millets', 
                                        'Oil seeds', 'Paddy', 'Pulses', 'Sugarcane', 'Tobacco', 'Wheat']]
    le_crop = LabelEncoder()
    le_soil = LabelEncoder()
    le_soil.fit(soil_types)
    le_crop.fit(crop_types)
    if request.method == 'POST':
        data = request.form
        temperature = float(data['temperature'])
        humidity = float(data['humidity'])
        moisture = float(data['moisture'])
        soil_type = data['soil_type']
        crop_type = data['crop_type']
        nitrogen = float(data['nitrogen'])
        potassium = float(data['potassium'])
        phosphorous = float(data['phosphorous'])
        
        # Transform categorical inputs
        soil_encoded = le_soil.transform([soil_type])[0]
        crop_encoded = le_crop.transform([crop_type])[0]
        
        # Create a DataFrame for scaling and prediction
        input_data = pd.DataFrame({
            'Temparature': [temperature], 'Humidity': [humidity], 'Moisture': [moisture],
            'Soil Type': [soil_encoded], 'Crop Type': [crop_encoded],
            'Nitrogen': [nitrogen], 'Potassium': [potassium], 'Phosphorous': [phosphorous]
        })
        
        # Scale the numerical features
        input_data[['Temparature', 'Humidity', 'Moisture', 'Nitrogen', 'Potassium', 'Phosphorous']] = scaler.transform(
            input_data[['Temparature', 'Humidity', 'Moisture', 'Nitrogen', 'Potassium', 'Phosphorous']]
        )
        
        # Make a prediction
        prediction = fertilizer_recommendation_model.predict(input_data)
        
        # Return the result as a JSON response
        return render_template('results.html', prediction = prediction[0])
    return render_template('fertilizer_recommendation.html')


@app.route('/info-yield-prediction')
def info_yield_prediction():
    return render_template('cpy.html')


@app.route('/info-fertilizer-prediction')
def info_fertilizer_prediction():
    return render_template('fr.html')


@app.route('/info-crop-prediction')
def info_crop_prediction():
    return render_template('cp.html')


@app.route('/contact')
def contact():
    return render_template('contact.html')


if __name__ == '__main__':
    app.run(debug=True)