import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

st.set_page_config(page_title="SVM Iris Classifier", layout="centered")

st.title("🌸 SVM Classification using Streamlit")
st.write("This app trains an SVM classifier using the Iris dataset.")

# Load dataset
df = pd.read_csv("Iris.csv")

st.subheader("Dataset Preview")
st.dataframe(df.head())

# Features and target
X = df.drop(['Id', 'Species'], axis=1)
y = df['Species']

# Encode target labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# Sidebar settings
st.sidebar.header("Model Settings")

kernel = st.sidebar.selectbox(
    "Select Kernel",
    ['linear', 'rbf', 'poly', 'sigmoid']
)

C = st.sidebar.slider(
    "Regularization Parameter (C)",
    0.1,
    10.0,
    1.0
)

test_size = st.sidebar.slider(
    "Test Size",
    0.1,
    0.5,
    0.2
)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=test_size,
    random_state=42
)

# Train model
model = SVC(kernel=kernel, C=C)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

st.subheader("Model Accuracy")
st.success(f"Accuracy: {accuracy:.2f}")

# Classification report
st.subheader("Classification Report")

report = classification_report(
    y_test,
    y_pred,
    target_names=encoder.classes_,
    output_dict=False
)

st.text(report)

# Confusion matrix
st.subheader("Confusion Matrix")

cm = confusion_matrix(y_test, y_pred)

cm_df = pd.DataFrame(
    cm,
    index=encoder.classes_,
    columns=encoder.classes_
)

st.dataframe(cm_df)

st.subheader("Predict New Flower")

sepal_length = st.number_input("Sepal Length", value=5.1)
sepal_width = st.number_input("Sepal Width", value=3.5)
petal_length = st.number_input("Petal Length", value=1.4)
petal_width = st.number_input("Petal Width", value=0.2)

if st.button("Predict"):
    prediction = model.predict([[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]])

    predicted_class = encoder.inverse_transform(prediction)

    st.success(f"Predicted Species: {predicted_class[0]}")
