from flask import Flask, render_template, request
from model.model_utils import predict_with_explanation

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get user input
    news_text = request.form['news']

    # Run prediction with explainability
    result = predict_with_explanation(news_text)

    # Unpack the dictionary returned from model_utils
    prediction = result["prediction"]
    confidence = result["confidence"]
    original_text = result["original_text"]
    translated_text = result.get("translated_text", None)  # optional
    highlighted_text = result["highlighted_text"]

    # Pass variables to template
    return render_template(
        'result.html',
        prediction=prediction,
        confidence=confidence,
        news_text=original_text,
        translated_text=translated_text,
        highlighted_text=highlighted_text
    )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
