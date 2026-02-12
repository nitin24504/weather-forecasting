import pandas as pd

#load dataset
df=pd.read_csv("data/weatherHistory.csv")

print(df.head())
print(df.info())

#step --data preprocessing

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# drop unncessary column
df=df.dropna()

# Encode categorical column
le = LabelEncoder()
df["Summary"]= le.fit_transform(df["Summary"])

X = df[['Humidity', 'Wind Speed (km/h)', 'Pressure (millibars)', 'Summary']]
y = df['Temperature (C)']

X_train, X_test, y_train, y_test =train_test_split(
    X,y, test_size=0.2 , random_state=42

)

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error ,r2_score
import joblib

model =LinearRegression()
model.fit(X_train,y_train)

y_pred =model.predict(X_test)


print("MAE:",mean_absolute_error(y_test,y_pred))
print("R2 Score:",r2_score(y_test,y_pred))

#save model

joblib.dump(model,"model/weather_model.pkl")

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

df = pd.read_csv("data/weatherHistory.csv")

sns.histplot(df['Temperature (C)'], kde=True)
plt.title("Temperature Distribution")
plt.show()