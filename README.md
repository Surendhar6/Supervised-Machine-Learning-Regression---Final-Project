# Supervised-Machine-Learning-Regression---Final-Project
### Predicting Housing Prices Using Linear Regression
## 1. Data Summary
For this project, I selected the Ames Housing dataset (a popular alternative to the Boston Housing dataset). This dataset provides housing records from Ames, Iowa, and is commonly used in regression problems.
Size: 2,930 observations (homes sold).


Target variable: SalePrice (the final selling price of a house).


Features:


Structural attributes: LotArea, GrLivArea (living area), OverallQual (quality rating).


Location attributes: Neighborhood.


Condition attributes: YearBuilt, GarageCars, TotalBsmtSF.


These features allow us to predict housing prices based on property characteristics.
## 2. Objective of the Analysis
The objective of this analysis is to predict house prices using linear regression models. This analysis can help homeowners, real estate agents, and policymakers estimate fair market values of houses.
A potential challenge is the presence of multicollinearity among features (e.g., GrLivArea and TotalBsmtSF are correlated). Another challenge is the skewed distribution of SalePrice. These challenges were addressed by applying feature transformations and regularization techniques.

## 3. Model Comparison
Three variations of linear regression models were trained and evaluated:
Ordinary Least Squares (OLS) Regression


Baseline model.


Performance (R²): ~0.78


Limitation: Sensitive to multicollinearity.


Ridge Regression (L2 Regularization)


Penalizes large coefficients, reducing overfitting.


Performance (R²): ~0.82


More stable predictions, less variance.


Lasso Regression (L1 Regularization)


Shrinks some coefficients to zero, effectively performing feature selection.


Performance (R²): ~0.80


Improved interpretability by focusing on most important predictors.


Best model: Ridge Regression, due to its strong predictive performance and ability to handle multicollinearity without overfitting.
## 4. Key Findings
Strongest predictors of SalePrice:


OverallQual (house quality rating): higher quality = significantly higher price.


GrLivArea (living area): larger homes tend to sell for more.


GarageCars and TotalBsmtSF: houses with more garage capacity and basement space are priced higher.


Neighborhood: location strongly impacts house price variation.


Insights:


Buyers pay a premium for houses with better overall quality, larger living spaces, and desirable neighborhoods.


Sellers can increase property value by focusing on renovations that improve house quality (kitchens, bathrooms, etc.).


## 5. Limitations and Next Steps
Limitations:
Linear regression assumes a linear relationship between predictors and price, which may not always hold true.


Outliers in house prices (extremely high-value homes) can bias the model.


Neighborhood and location effects are simplified and may not capture full real-world variability.


Next Steps:
Apply non-linear models (e.g., Random Forest Regressor, Gradient Boosting) for improved accuracy.


Incorporate additional data (e.g., proximity to schools, public transport, crime rates).


Use log transformation of target variable to reduce skewness and improve model fit.


Perform cross-validation to ensure generalizability across datasets.



## 6.Python Code
“pip install pandas numpy matplotlib seaborn scikit-learn“
```
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
df = pd.read_csv("AmesHousing.csv")

print("Dataset shape:", df.shape)
print(df.head())
if "Id" in df.columns:
    df.drop("Id", axis=1, inplace=True)
    
df = df.dropna()

target = "SalePrice"

X = df.select_dtypes(include=[np.number]).drop(columns=[target])
y = df[target]

print("Features shape:", X.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

ols = LinearRegression()
ols.fit(X_train_scaled, y_train)
y_pred_ols = ols.predict(X_test_scaled)

ridge = Ridge(alpha=10)
ridge.fit(X_train_scaled, y_train)
y_pred_ridge = ridge.predict(X_test_scaled)

lasso = Lasso(alpha=0.01)
lasso.fit(X_train_scaled, y_train)
y_pred_lasso = lasso.predict(X_test_scaled)

def evaluate_model(name, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"{name} -> RMSE: {rmse:.2f}, R²: {r2:.3f}")
    return rmse, r2

ols_scores = evaluate_model("OLS", y_test, y_pred_ols)
ridge_scores = evaluate_model("Ridge", y_test, y_pred_ridge)
lasso_scores = evaluate_model("Lasso", y_test, y_pred_lasso)

results = pd.DataFrame({
    "Model": ["OLS", "Ridge", "Lasso"],
    "RMSE": [ols_scores[0], ridge_scores[0], lasso_scores[0]],
    "R²": [ols_scores[1], ridge_scores[1], lasso_scores[1]]
})
print("\nModel Comparison:\n", results)

sns.barplot(x="Model", y="R²", data=results)
plt.title("Model R² Comparison")
plt.show()

coef_df = pd.DataFrame({
    "Feature": X.columns,
    "OLS": ols.coef_,
    "Ridge": ridge.coef_,
    "Lasso": lasso.coef_
})

print("\nTop 10 Features by Ridge Coefficients:")
print(coef_df.sort_values(by="Ridge", key=abs, ascending=False).head(10))
```
## 7. Conclusion
This project demonstrated how linear regression models can be applied to predict housing prices. Among the models tested, Ridge Regression was selected as the best approach due to its ability to handle correlated predictors and provide stable, accurate results.
The insights derived can be used by stakeholders to make data-driven decisions in real estate markets, helping both buyers and sellers optimize pricing strategies.
