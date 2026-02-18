import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="House Price Predictor", layout="centered")

# --- 1. THE DATASET (House Prices) ---
# We generate a dataset based on your slide example: Size vs. Price
def generate_data():
    np.random.seed(42) 
    # Generate random house sizes between 1000 and 3500 sq ft
    sq_ft = np.random.randint(1000, 3500, 30)
    sq_ft = np.sort(sq_ft) # Sort them so the chart looks nice
    
    # Formula from your slides: Price = $200 * Size + $50,000
    # We add 'np.random.normal' to add some "noise" so the dots aren't in a perfect line
    price = (sq_ft * 200) + 50000 + np.random.normal(0, 25000, len(sq_ft))
    
    return pd.DataFrame({"Size (Sq Ft)": sq_ft, "Price ($)": price})

df = generate_data()

# --- 2. THE "BLACK BOX" (The ML Algorithm) ---
X = df[["Size (Sq Ft)"]] # Input
y = df["Price ($)"]      # Output

model = LinearRegression()
model.fit(X, y)

# --- APP LAYOUT ---

st.title("🏡 House Price Predictor")
st.markdown("""
This app demonstrates how **Machine Learning** predicts house prices.
* **Input:** Size of the house (Square Feet)
* **Output:** Estimated Price
""")

st.divider()

col1, col2 = st.columns([1, 1])

with col2:
    st.subheader("1. The Training Data")
    st.write("The computer studied these houses to learn the pattern.")
    st.dataframe(df, height=300)

with col1:
    st.subheader("2. Make a Prediction")
    st.info("👇 Enter a house size below:")
    
    # USER INPUT (Adjusted for square footage)
    user_sq_ft = st.number_input("Size (Square Feet):", min_value=500, max_value=5000, value=1500, step=100)
    
    # RUN PREDICTION
    prediction = model.predict([[user_sq_ft]])[0]
    
    st.write("---")
    st.write("The model estimates this house costs:")
    # OUTPUT
    st.success(f"💰 ${prediction:,.2f}")

st.divider()

# --- 3. VISUALIZATION ---
st.subheader("3. How did it know?")
st.write("The model drew a 'Line of Best Fit' through the training data. It uses the pattern: **Bigger House = Higher Price**.")

# Create the plot
fig, ax = plt.subplots(figsize=(10, 5))

# Plot the training data (Blue dots)
ax.scatter(df["Size (Sq Ft)"], df["Price ($)"], color="blue", label="Past House Sales", alpha=0.6)

# Plot the regression line (Red line)
# We calculate the line for the full range of the slider (500 to 5000)
x_range = np.linspace(500, 5000, 100).reshape(-1, 1)
y_range = model.predict(x_range)
ax.plot(x_range, y_range, color="red", linewidth=2, label="The AI Pattern")

# Plot the User's Prediction (Green Star)
ax.scatter([user_sq_ft], [prediction], color="lime", s=200, marker="*", edgecolors="black", label="Your Prediction", zorder=5)

# Add dashed lines to show the lookup
ax.vlines(user_sq_ft, 0, prediction, linestyles='dashed', colors='gray')
ax.hlines(prediction, 0, user_sq_ft, linestyles='dashed', colors='gray')

# Labels and Styling
ax.set_xlabel("Size (Square Feet)")
ax.set_ylabel("Price ($)")
ax.set_title("Visualizing the Prediction")
ax.legend()
ax.grid(True, alpha=0.3)

# Format y-axis to show dollars (e.g. $200,000)
ax.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda x, loc: "${:,}".format(int(x))))

# Show plot in Streamlit
st.pyplot(fig)