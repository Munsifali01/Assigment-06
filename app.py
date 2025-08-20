# AI & ML - Task 6
# Sentiment Analysis using Machine Learning

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# ----------------------------
# 1. Dataset Preparation
# ----------------------------
positive_sentences = [
    "I love this product",
    "The movie was amazing",
    "I really enjoyed the food",
    "This is the best day ever",
    "The service was fantastic",
    "What a wonderful experience",
    "I am so happy with this result",
    "This place is awesome",
    "I absolutely loved it",
    "Everything was perfect",
    "The taste is delicious",
    "I feel great today",
    "It was a wonderful trip",
    "I am satisfied with my purchase",
    "This app is very useful"
]

negative_sentences = [
    "I hate this service",
    "The food was terrible",
    "This is the worst day",
    "I am very disappointed",
    "The movie was boring",
    "The product is awful",
    "I regret buying this",
    "This place is horrible",
    "I am not happy at all",
    "Everything went wrong",
    "The taste was disgusting",
    "I feel bad today",
    "It was a horrible trip",
    "I am unsatisfied with my purchase",
    "This app is useless"
]

# Labels (Positive = 1, Negative = 0)
sentences = positive_sentences + negative_sentences
labels = [1] * len(positive_sentences) + [0] * len(negative_sentences)

# ----------------------------
# 2. Data Preprocessing
# ----------------------------
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(sentences)

# ----------------------------
# 3. Model Training (Logistic Regression)
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, labels, test_size=0.2, random_state=42, stratify=labels
)

model = LogisticRegression()
model.fit(X_train, y_train)

# ----------------------------
# 4. Accuracy Check
# ----------------------------
y_pred = model.predict(X_test)
print("Model Accuracy:", accuracy_score(y_test, y_pred))

# ----------------------------
# 5. Prediction Function
# ----------------------------
def predict_sentiment(text):
    text_vector = vectorizer.transform([text])
    prediction = model.predict(text_vector)[0]
    return "Positive 😊" if prediction == 1 else "Negative 😡"

# ----------------------------
# 6. Tests
# ----------------------------
print("Test 1: I really love this movie ->", predict_sentiment("I really love this movie"))
print("Test 2: This is the worst day ->", predict_sentiment("This is the worst day"))
print("Test 3: I hate you ->", predict_sentiment("I hate you"))
print("Test 4: I am very happy today ->", predict_sentiment("I am very happy today"))

# Custom input
user_input = input("\nEnter a sentence: ")
print("Prediction:", predict_sentiment(user_input))