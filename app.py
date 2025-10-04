from flask import Flask, request, render_template, jsonify
import dill as pickle
import joblib

app = Flask(__name__)

# Load the TF-IDF vectorizer
with open('tfidf_vectorizer.pkl', 'rb') as f:
    tfidf_vectorizer = pickle.load(f)

# Load the logistic regression model
with open('logistic_regression_model.pkl', 'rb') as f:
    sentiment_model = pickle.load(f)

with open('text_emotion.pkl', 'rb') as f:
    emotion_model = joblib.load(f)

def predict_sentiment(text):
    """
    Predicts the sentiment of a given text using the pre-trained TF-IDF vectorizer and logistic regression model.
    """
    text_vector = tfidf_vectorizer.transform([text])
    prediction = sentiment_model.predict(text_vector)
    sentiment = 'Positive' if prediction[0] == 1 else 'Negative'
    return sentiment

def predict_emotion(text):
    """
    Predict emotion using the pre-trained emotion analysis model pipeline.
    """
    prediction = emotion_model.predict([text])
    return prediction[0]  # Return the predicted emo

@app.route('/', methods=['GET', 'POST'])
def index():
    """
    Main route to input text and display sentiment prediction.
    """
    if request.method == 'POST':
        text = request.form.get('text')
        if not text:
            return render_template('input.html', error='Please provide some text.')
        sentiment = predict_sentiment(text)
        emotion = predict_emotion(text)
        return render_template('result.html', text=text, sentiment=sentiment, emotion=emotion)
    return render_template('input.html')

if __name__ == '__main__':
    app.run(debug=True)
