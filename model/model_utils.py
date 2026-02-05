import os
import joblib
import numpy as np
import re
try:
    from googletrans import Translator
except ImportError:
    # Set Translator to None if the library is not installed
    Translator = None

try:
    import shap
except ImportError:
    # Set shap to None if the library is not installed, disabling explainability
    shap = None


# Build absolute path to the saved model file
MODEL_PATH = os.path.join("model", "fake_news_model.pkl")
VECTORIZER_PATH = os.path.join("model", "vectorizer.pkl")
LABEL_ENCODER_PATH = os.path.join("model", "label_encoder.pkl")
SHAP_BACKGROUND_PATH = os.path.join("model", "shap_background_data.pkl")

# Load model, vectorizer, and label encoder
# These are loaded once at startup.
model = None
vectorizer = None
label_encoder = None
try:
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)
except Exception as e:
    print(f"CRITICAL ERROR: Failed to load core model files. Please run train_model.py. Error: {e}")
    # Setting to None for graceful failure inside predict_with_explanation
    model = None
    vectorizer = None
    label_encoder = None


# ================================
# SHAP Explainer Initialization
# ================================
explainer = None
if shap and os.path.exists(SHAP_BACKGROUND_PATH):
    try:
        # Load the background data
        background_data = joblib.load(SHAP_BACKGROUND_PATH)
        # TreeExplainer is highly optimized for tree-based models like RandomForest
        explainer = shap.TreeExplainer(model, data=background_data)
        print("✅ SHAP TreeExplainer initialized successfully.")
    except Exception as e:
        print(f"❌ [SHAP ERROR] Failed to initialize explainer: {e}")
        explainer = None
else:
    print("❌ SHAP background data not found or library missing. Explanations will be disabled.")

# Helper function to check if a token is punctuation
def is_punctuation(token):
    """Checks if a token is a common punctuation mark."""
    return re.match(r'^[.,!?;:()"]+$', token)

def clean_word_for_lookup(word):
    """Cleans word to match TF-IDF features (lowercase, no punctuation)."""
    return re.sub(r"[^a-zA-Z0-9\s]", "", word.lower()).strip()

def predict_with_explanation(text):
    """
    Predict whether the news is REAL or FAKE, with confidence score and advanced SHAP explanation.
    """
    if model is None:
        return {
            "prediction": "ERROR",
            "confidence": 0.0,
            "original_text": text,
            "translated_text": "N/A",
            "highlighted_text": "Model files missing. Run 'python train_model.py'."
        }

    original_text = text
    translated_text = text

    # --- Translation Logic ---
    if Translator:
        try:
            translator = Translator()
            detected = translator.detect(text)
            if detected.lang != 'en':
                translated = translator.translate(text, dest='en')
                translated_text = translated.text
        except Exception as e:
            # Fallback to original text on translation error
            print(f"Warning: Translation failed. {e}")
            translated_text = text

    # Clean text for the model (must match the cleaning in train_model.py)
    # The text used here must match the text used by the vectorizer
    clean_text_for_model = re.sub(r"[^a-zA-Z0-9\s]", "", translated_text.lower()).strip()

    if not clean_text_for_model:
        return {
            "prediction": "N/A",
            "confidence": 0.0,
            "original_text": original_text,
            "translated_text": translated_text,
            "highlighted_text": "Could not analyze the text."
        }
    
    try:
        # Vectorize the cleaned text
        X = vectorizer.transform([clean_text_for_model])
        
        # Make a prediction
        pred = model.predict(X)
        
        confidence = None
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(X)
            # Confidence is the probability of the predicted class
            confidence = float(proba[0][pred[0]])
        
        prediction = label_encoder.inverse_transform(pred)[0]
        
        highlighted_html = translated_text
        summary_html = "" # Initialize summary
        
        if explainer:
            try:
                # --- FIX 1: Convert sparse matrix X to dense array for SHAP explainer ---
                X_dense = X.toarray()
                shap_values_raw = explainer.shap_values(X_dense)
                
                # Determine which class index corresponds to the prediction
                class_idx = list(label_encoder.classes_).index(prediction) # 0 for FAKE, 1 for REAL
                
                
                feature_contributions_for_sample = None
                
                if isinstance(shap_values_raw, list):
                    # Case 1: Standard output for binary classification: [class_0_values, class_1_values]
                    if len(shap_values_raw) == 2:
                        feature_contributions_for_sample = shap_values_raw[class_idx]
                    else:
                        raise ValueError("Unexpected SHAP values structure (List length != 2).")
                elif isinstance(shap_values_raw, np.ndarray):
                    # Case 2: Alternative output: a single array (usually for the positive class, REAL/1)
                    feature_contributions_for_sample = shap_values_raw
                    
                    # If we predicted FAKE (class 0), and SHAP only returned one set of values, 
                    # we must negate them assuming they represent the REAL (positive) contribution.
                    if class_idx == 0:
                        feature_contributions_for_sample = -feature_contributions_for_sample
                else:
                    raise ValueError("Unexpected SHAP values structure from Explainer.")
                
                if feature_contributions_for_sample is None:
                    raise ValueError("Feature contributions could not be determined.")
                    
                feature_contributions = np.ravel(feature_contributions_for_sample)
                
                feature_names = vectorizer.get_feature_names_out()
                vocab_size = len(feature_names)
                
                # --- FIX 3: TRUNCATE contributions to match the vocabulary size (10000) ---
                if len(feature_contributions) > vocab_size:
                    print(f"Warning: Truncating SHAP contributions from {len(feature_contributions)} to {vocab_size} to match vocabulary size.")
                    feature_contributions = feature_contributions[:vocab_size]
                # --- END FIX 3 ---
                
                # --- IMPROVEMENT 1: N-gram Score Aggregation ---
                word_scores_map = {}
                active_features_with_scores = {}
                
                # Initialize word scores
                tokenized_words = clean_text_for_model.split()
                for word in tokenized_words:
                    word_scores_map[word] = 0.0

                # Aggregate feature scores onto constituent words
                for i, score in enumerate(feature_contributions):
                    if score != 0:
                        feature_name = feature_names[i]
                        active_features_with_scores[feature_name] = score
                        
                        # Split feature name into constituent words
                        feature_words = feature_name.split()
                        
                        # Distribute the SHAP score to each word in the feature
                        for word in feature_words:
                            # Only score words that are present in the text
                            if word in word_scores_map:
                                # We add the score (positive or negative) to the word's total influence
                                word_scores_map[word] += score
                
                # Filter out words with zero aggregate influence
                word_shap_values = {word: score for word, score in word_scores_map.items() if score != 0}
                active_scores = [abs(score) for score in word_shap_values.values()]
                
                # --- Dynamic Normalization ---
                max_abs_score = max(active_scores) if active_scores else 1.0

                if max_abs_score == 0.0:
                    highlighted_html = "No significant features were detected in the text."
                else:
                    # --- IMPROVEMENT 2: Generate Top Feature Summary ---
                    
                    # 1. Identify top positive and negative influencing words
                    sorted_words = sorted(word_shap_values.items(), key=lambda item: item[1], reverse=True)
                    
                    # Contributors towards the predicted class (positive score)
                    top_pos_words = [word for word, score in sorted_words if score > 0][:3]
                    # Contributors against the predicted class (negative score)
                    top_neg_words = [word for word, score in sorted(sorted_words, key=lambda item: item[1]) if score < 0][:2]
                    
                    prediction_class = label_encoder.inverse_transform(np.array([pred[0]]))[0]
                    other_class = "FAKE" if prediction_class == "REAL" else "REAL"
                    
                    summary_parts = []
                    
                    # 2. Build summary statement
                    if top_pos_words:
                        words_list = ', '.join([f"<b>'{w}'</b>" for w in top_pos_words])
                        summary_parts.append(f"The most influential terms pushing towards <b>{prediction_class}</b> are: {words_list}.")
                    
                    if top_neg_words:
                        words_list = ', '.join([f"<b>'{w}'</b>" for w in top_neg_words])
                        summary_parts.append(f"Words slightly pushing towards <b>{other_class}</b> include: {words_list}.")

                    if not summary_parts:
                        summary_html = f"<p>The model found no strong indicators to explain the <b>{prediction_class}</b> prediction.</p>"
                    else:
                        summary_html = "<p>" + " ".join(summary_parts) + "</p>"
                        summary_html += f"<p>Below, you can see the full text with **Green** highlights showing influence toward <b>{prediction_class}</b> and **Red** highlights showing influence toward <b>{other_class}</b>. Intensity indicates the strength of the influence.</p><hr>"
                        
                    # 3. Generate the highlighted HTML string
                    highlighted_html_parts = []
                    
                    # Split the text into tokens (words and punctuation)
                    words = re.findall(r"[\w']+|[.,!?;:()\"]+", translated_text)
                    
                    for i, word in enumerate(words):
                        clean_word = clean_word_for_lookup(word)
                        
                        # Lookup the aggregated score
                        score = word_shap_values.get(clean_word, 0)
                        
                        if score != 0:
                            # Normalize opacity: Min 0.1 for visibility, Max 1.0 for strongest feature
                            opacity = min(1.0, max(0.1, abs(score) / max_abs_score)) 
                            
                            # Determine color based on score direction relative to prediction
                            if score > 0:
                                # Positive contribution (towards the predicted class) -> Green background
                                color = "rgba(100, 200, 100, {})".format(opacity) 
                            else:
                                # Negative contribution (away from the predicted class) -> Red background
                                color = "rgba(255, 100, 100, {})".format(opacity)
                            
                            style = f"background-color: {color}; border-radius: 4px; padding: 1px 3px;"
                            highlighted_part = f'<span style="{style}">{word}</span>'
                        else:
                            highlighted_part = word
                        
                        # --- Improved Spacing ---
                        highlighted_html_parts.append(highlighted_part)
                        
                        # Add a space if the current token is not punctuation AND the next token is not punctuation
                        if i < len(words) - 1 and not is_punctuation(word) and not is_punctuation(words[i+1]):
                            highlighted_html_parts.append(' ')

                    full_highlighted_text = "".join(highlighted_html_parts).strip()
                    highlighted_html = summary_html + full_highlighted_text
                    
            except Exception as e:
                print(f"❌ [SHAP EXPLANATION ERROR] {e}")
                highlighted_html = f"An error occurred during explanation generation: {str(e)}"
        
        return {
            "prediction": prediction,
            "confidence": confidence,
            "original_text": original_text,
            "translated_text": translated_text,
            "highlighted_text": highlighted_html
        }
    
    except Exception as e:
        return {
            "prediction": "ERROR",
            "confidence": 0.0,
            "original_text": original_text,
            "translated_text": translated_text,
            "highlighted_text": f"An error occurred during prediction: {str(e)}"
        }
