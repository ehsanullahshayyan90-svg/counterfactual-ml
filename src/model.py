from sklearn.linear_model import LogisticRegression

def train_model(X, y):
    model = LogisticRegression()
    model.fit(X, y)
    return model

def predict(model, x):
    return model.predict(x.reshape(1, -1))
