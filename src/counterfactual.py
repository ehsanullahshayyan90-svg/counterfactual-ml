import numpy as np

def distance(x, x_new):
    return np.linalg.norm(x - x_new)

def generate_counterfactual(x, model):
    x_new = x.copy()

    for i in range(len(x)):
        for change in [-1, 1]:
            temp = x_new.copy()
            temp[i] += change * 0.5

            if model.predict(temp.reshape(1, -1)) != model.predict(x.reshape(1, -1)):
                return temp

    return None

import numpy as np
from scipy.optimize import minimize

# Distance function with feature weights
def weighted_distance(x, x_new, weights):
    return np.sqrt(np.sum(weights * (x - x_new) ** 2))

# Apply realistic constraints
def apply_constraints(x_new, feature_info):
    x_new = x_new.copy()
    for i, info in enumerate(feature_info):
        # Ensure min/max
        if "min" in info:
            x_new[i] = max(x_new[i], info["min"])
        if "max" in info:
            x_new[i] = min(x_new[i], info["max"])
        # Round discrete features
        if info.get("discrete", False):
            x_new[i] = round(x_new[i])
    return x_new

# Objective function for optimization
def objective(x_new, x_orig, model, weights):
    return weighted_distance(x_orig, x_new, weights)

# Constraint for optimization: prediction must flip
def prediction_constraint(x_new, model, target_class):
    pred = model.predict(x_new.reshape(1, -1))[0]
    return float(pred != target_class)  # must flip

# Generate multiple counterfactuals
def generate_counterfactuals(x_orig, model, feature_info, weights, n_solutions=3, step=0.1):
    target_class = model.predict(x_orig.reshape(1, -1))[0]
    counterfactuals = []

    for attempt in range(n_solutions * 5):  # allow extra attempts to find valid ones
        x_init = x_orig + np.random.uniform(-step, step, size=x_orig.shape)
        x_init = apply_constraints(x_init, feature_info)

        cons = ({'type': 'eq', 'fun': lambda x_new: prediction_constraint(x_new, model, target_class)})

        result = minimize(objective, x_init, args=(x_orig, model, weights),
                          method='SLSQP', constraints=cons,
                          options={'maxiter': 500, 'ftol': 1e-6})

        if result.success:
            cf = apply_constraints(result.x, feature_info)
            # Avoid duplicates
            if not any(np.allclose(cf, existing, atol=1e-3) for existing in counterfactuals):
                counterfactuals.append(cf)

        if len(counterfactuals) >= n_solutions:
            break

    return counterfactuals

# Convert counterfactuals to human-readable explanations
def explain_counterfactuals(x_orig, cfs, columns):
    explanations = []
    for cf in cfs:
        changes = []
        for i in range(len(x_orig)):
            if abs(x_orig[i] - cf[i]) > 1e-4:
                changes.append(f"{columns[i]}: {round(x_orig[i],2)} → {round(cf[i],2)}")
        explanations.append(changes)
    return explanations