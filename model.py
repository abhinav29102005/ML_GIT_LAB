import pandas as pd
def preprocess_data():
    data=pd.read_csv("flights.csv")
    data=data.drop_duplicates()
    data=data.ffill()
    if "FlightDate" in data.columns:
        data["FlightDate"]=pd.to_datetime(data["FlightDate"])
    data.to_csv("cleaned_flights.csv",index=False)
    return data
if __name__=="__main__":
    preprocess_data()