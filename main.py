from src.data_preprocessing import load_data, preprocess_data
from src.model import train_model
from src.counterfactual import generate_counterfactuals, explain_counterfactuals
import numpy as np

# 1. Load and preprocess
df = load_data("data/adult.csv")
X, y, scaler, columns = preprocess_data(df)

# 2. Train model
model = train_model(X, y)

# 3. Pick a sample
x = np.array(X[0])  # ensure it's a numpy array

# 4. Define feature_info matching number of features
feature_info = [{"min":0, "max":100} for _ in range(X.shape[1])]  # adjust per feature
# For discrete features, add "discrete": True if needed

# 5. Define weights matching number of features
weights = np.ones(X.shape[1])  # or customize weights per feature

# 6. Generate multiple counterfactuals
cfs = generate_counterfactuals(x, model, feature_info, weights, n_solutions=3)

# 7. Explain results
explanations = explain_counterfactuals(x, cfs, columns)
for i, exp in enumerate(explanations):
    print(f"Option {i+1}:")
    print(", ".join(exp))

print("Original sample:", x)
print("Original prediction:", model.predict(x.reshape(1,-1))[0])

cfs = generate_counterfactuals(x, model, feature_info, weights, n_solutions=3)
print("Number of counterfactuals found:", len(cfs))

explanations = explain_counterfactuals(x, cfs, columns)
for i, exp in enumerate(explanations):
    print(f"Option {i+1}: {', '.join(exp)}")