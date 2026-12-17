'''
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,roc_auc_score,ConfusionMatrixDisplay,RocCurveDisplay
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler,LabelEncoder
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier,GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier


data = pd.read_csv("D:\Datasets\diabetes.csv")
x = data[['Pregnancies','Glucose','BloodPressure','SkinThickness','Insulin','BMI','DiabetesPedigreeFunction','Age']]
y = data['Outcome']

le = LabelEncoder()
y_en = le.fit_transform(y)
xtr,xts,ytr,yts = train_test_split(x,y_en,test_size=0.5,random_state=35)  

knn = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=5)
)
nb = GaussianNB()
dt = DecisionTreeClassifier(random_state=35)
rf = RandomForestClassifier(max_depth=None,random_state=35)
hgb = HistGradientBoostingClassifier(learning_rate=0.1)
lr = LogisticRegression(max_iter=1000)
gb = GradientBoostingClassifier(learning_rate=0.1)
xg = XGBClassifier(learning_rate=0.1)

knn.fit(xtr,ytr)
nb.fit(xtr,ytr)
dt.fit(xtr,ytr)
rf.fit(xtr,ytr)
hgb.fit(xtr,ytr)
lr.fit(xtr,ytr)
gb.fit(xtr,ytr)
xg.fit(xtr,ytr)

knn_pred = knn.predict(xts)
nb_pred = nb.predict(xts)
dt_pred = dt.predict(xts)
rf_pred = rf.predict(xts)
hgb_pred =hgb.predict(xts)
lr_pred = lr.predict(xts)
gb_pred = gb.predict(xts)
xg_pred = xg.predict(xts)
lr_prob = lr.predict_proba(xts)[:, 1]
rf_prob = rf.predict_proba(xts)[:, 1]

knn_ac = accuracy_score(yts,knn_pred)
nb_ac = accuracy_score(yts,nb_pred)
dt_ac = accuracy_score(yts,dt_pred)
rf_ac = accuracy_score(yts,rf_pred)*100
hgb_ac = accuracy_score(yts,hgb_pred)
lr_ac = accuracy_score(yts,lr_pred)*100
gb_ac = accuracy_score(yts,gb_pred)
xg_ac = accuracy_score(yts,xg_pred)
lr_auc = roc_auc_score(yts, lr_prob)
rf_auc = roc_auc_score(yts, rf_prob)
predicted_labels = le.inverse_transform(xg_pred)

print("-------------Accuracy Score----------------")
print("KNN Accuracy:", knn_ac*100)
print("Naive Bayes Accuracy:", nb_ac*100)
print("HistGradientBoostingClassifier Accuracy:",hgb_ac*100)
print("LogisticRegression Accuracy:",lr_ac)
print(f"Logistic Regression -> Accuracy: {lr_ac:.2f}% | ROC-AUC: {lr_auc:.4f}")
print(f"Random Forest       -> Accuracy: {rf_ac:.2f}% | ROC-AUC: {rf_auc:.4f}")

fig, ax = plt.subplots(figsize=(8, 6))

disp_lr = RocCurveDisplay.from_estimator(
    lr,
    xts,
    yts,
    ax=ax,
    name=f"Logistic Regression (AUC = {lr_auc:.3f})"
)
disp_lr.line_.set_color("#E63946")
disp_lr.line_.set_linewidth(2.5)

disp_rf = RocCurveDisplay.from_estimator(
    rf,
    xts,
    yts,
    ax=ax,
    name=f"Random Forest (AUC = {rf_auc:.3f})"
)
disp_rf.line_.set_color("#2A9D8F")
disp_rf.line_.set_linewidth(2.5)

ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Guess (AUC = 0.500)")

ax.set_title("ROC Curve Comparison: Logistic Regression vs. Random Forest", fontsize=12, fontweight="bold")
ax.set_xlabel("False Positive Rate (1 - Specificity)")
ax.set_ylabel("True Positive Rate (Sensitivity)")
ax.legend(loc="lower right", fontsize=10)
ax.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()
'''
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, RocCurveDisplay

data = pd.read_csv(r"D:\Datasets\diabetes.csv")
x = data[['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']]
y = data['Outcome']

xtr, xts, ytr, yts = train_test_split(x, y, test_size=0.5, random_state=35)

lr = LogisticRegression(max_iter=1000).fit(xtr, ytr)
rf = RandomForestClassifier(random_state=35).fit(xtr, ytr)

lr_ac = accuracy_score(yts, lr.predict(xts)) * 100
rf_ac = accuracy_score(yts, rf.predict(xts)) * 100
lr_auc = roc_auc_score(yts, lr.predict_proba(xts)[:, 1])
rf_auc = roc_auc_score(yts, rf.predict_proba(xts)[:, 1])

print(f"Logistic Regression -> Accuracy: {lr_ac:.2f}% | ROC-AUC: {lr_auc:.4f}")
print(f"Random Forest       -> Accuracy: {rf_ac:.2f}% | ROC-AUC: {rf_auc:.4f}")

fig, ax = plt.subplots(figsize=(8, 6))

disp_lr = RocCurveDisplay.from_estimator(lr, xts, yts, ax=ax, name=f"Logistic Regression (AUC = {lr_auc:.3f})")
disp_lr.line_.set_color("red")

disp_rf = RocCurveDisplay.from_estimator(rf, xts, yts, ax=ax, name=f"Random Forest (AUC = {rf_auc:.3f})")
disp_rf.line_.set_color("teal")

ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Guess")
ax.set_title("ROC Curve: Logistic Regression vs. Random Forest")
ax.legend(loc="lower right")
ax.grid(alpha=0.5)
plt.show()

pr = int(input("Enter pregnancies:"))
gl = int(input("Enter glucose:"))
bp = int(input("Enter Bloodpressure:"))
sk = int(input("Enter skinthickness:"))
ins = int(input("Enter insulin:"))
bmi = float(input("Enter bmi:"))
di = float(input("Enter pedigreefn:"))
age = int(input("Enter age:"))

user_x = pd.DataFrame([{'Pregnancies':pr ,
                        'Glucose':gl ,
                        'BloodPressure':bp ,
                        'SkinThickness':sk ,
                        'Insulin':ins ,
                        'BMI':bmi ,
                        'DiabetesPedigreeFunction':di ,
                        'Age':age
                        }])
user_lr_pred = lr.predict(user_x)
user_rf_pred = rf.predict(user_x)

if lr.predict(user_x)[0] == 1:
    print("\nLogistic Regression:", "Diabetic" )
else:
    print("\nLogistic Regression:Non-Diabetic")
    
if rf.predict(user_x)[0] == 1:
    print("\nRandom Forest:", "Diabetic" )
else:
    print("\nRandom Forest:Non-Diabetic")
