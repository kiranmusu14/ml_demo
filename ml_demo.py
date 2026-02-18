import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Intro to ML Demo", layout="centered")

# --- 1. THE DATASET (Easy to understand) ---
# We generate a simple synthetic dataset: Years of Experience vs. Salary
def generate_data():
    np.random.seed(42) # Ensures we get the same "random" data every time
    experience = np.array([1.1, 1.3, 1.5, 2.0, 2.2, 2.9, 3.0, 3.2, 3.2, 3.7, 
                           3.9, 4.0, 4.0, 4.1, 4.5, 4.9, 5.1, 5.3, 5.9, 6.0])
    # Salary = 30k base + 9k per year of experience + some random noise
    salary = 30000 + (experience * 9000) + np.random.normal(0, 2000, len(experience))
    return pd.DataFrame({"Years_of_Experience": experience, "Salary": salary})

df = generate_data()

# --- 2. THE "BLACK BOX" (The ML Algorithm) ---
# We train the model behind the scenes
X = df[["Years_of_Experience"]] # Input (Feature)
y = df["Salary"]                # Output (Target)

model = LinearRegression()
model.fit(X, y)

# --- APP LAYOUT ---

st.title("🤖 The Machine Learning 'Black Box'")
st.markdown("""
This app demonstrates how a basic **Machine Learning Algorithm** works.
We teach the computer patterns from existing data, and then ask it to predict new results.
""")

st.divider()

# Col1: The Input/Output Interaction
# Col2: The Data used to teach it
col1, col2 = st.columns([1, 1])

with col2:
    st.subheader("1. The Training Data")
    st.write("This is the data the computer studied to learn the pattern.")
    st.dataframe(df, height=250)

with col1:
    st.subheader("2. Make a Prediction")
    st.info("👇 Enter a number here to test the 'Black Box'")
    
    # USER INPUT
    user_experience = st.number_input("Years of Experience:", min_value=0.0, max_value=15.0, value=2.5, step=0.5)
    
    # RUN PREDICTION
    prediction = model.predict([[user_experience]])[0]
    
    st.write("---")
    st.write("Based on the pattern, the model predicts the salary will be:")
    # OUTPUT
    st.success(f"💰 ${prediction:,.2f}")

st.divider()

# --- 3. VISUALIZATION (Explaining the Black Box) ---
st.subheader("3. How did it know?")
st.write("The model didn't guess. It drew a 'Line of Best Fit' through the training data. When you gave it an input, it just looked up where that input falls on the line.")

# Create the plot
fig, ax = plt.subplots(figsize=(10, 5))

# Plot the training data (Blue dots)
ax.scatter(df["Years_of_Experience"], df["Salary"], color="blue", label="Actual Training Data", alpha=0.6)

# Plot the regression line (Red line)
x_range = np.linspace(0, 15, 100).reshape(-1, 1)
y_range = model.predict(x_range)
ax.plot(x_range, y_range, color="red", linewidth=2, label="The Pattern (Model)")

# Plot the User's Prediction (Green Star)
ax.scatter([user_experience], [prediction], color="lime", s=200, marker="*", edgecolors="black", label="Your Prediction", zorder=5)

# Add dashed lines to show the lookup
ax.vlines(user_experience, 0, prediction, linestyles='dashed', colors='gray')
ax.hlines(prediction, 0, user_experience, linestyles='dashed', colors='gray')

# Labels and Styling
ax.set_xlabel("Years of Experience")
ax.set_ylabel("Salary ($)")
ax.set_title("Visualizing the Prediction")
ax.legend()
ax.grid(True, alpha=0.3)

# Show plot in Streamlit
st.pyplot(fig)