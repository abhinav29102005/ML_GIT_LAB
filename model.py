import pandas as pd
from sklearn.preprocessing import StandardScaler

def preprocess_data():
    data=pd.read_csv("cleaned_flights.csv")
    data=data.drop_duplicates()
    data=data.ffill()
    if "FlightDate" in data.columns:
        data["FlightDate"]=pd.to_datetime(data["FlightDate"])
    return data

def feature_engineering(data):
    if "FlightDate" in data.columns:
        data["Year"]=data["FlightDate"].dt.year
        data["Month"]=data["FlightDate"].dt.month
        data["Day"]=data["FlightDate"].dt.day
    delay_col=None
    for col in data.columns:
        if "delay" in col.lower():
            delay_col=col
            break
    if delay_col is None:
        raise Exception("No delay column found in dataset")
    data["IsDelayed"]=(data[delay_col]>0).astype(int)
    categorical_cols=data.select_dtypes(include=["object","string"]).columns
    data=pd.get_dummies(data,columns=categorical_cols,drop_first=True)
    X=data.drop(delay_col,axis=1)
    y=data[delay_col]
    scaler=StandardScaler()
    X_scaled=scaler.fit_transform(X)
    pd.DataFrame(X_scaled).to_csv("features.csv",index=False)
    y.to_csv("target.csv",index=False)
    return X_scaled,y

def train_model(X, y):
    from sklearn.tree import DecisionTreeRegressor
    from sklearn.metrics import mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = DecisionTreeRegressor(random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    print("Model Performance (Decision Tree):")
    print(f"Mean Squared Error: {mean_squared_error(y_test, y_pred)}")
    print(f"R2 Score: {r2_score(y_test, y_pred)}")
    
    return model

if __name__=="__main__":
    data=preprocess_data()
    X, y = feature_engineering(data)
    train_model(X, y)