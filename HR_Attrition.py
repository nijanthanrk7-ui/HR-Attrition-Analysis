import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, ConfusionMatrixDisplay)

sns.set_theme(style="whitegrid")
print("✅ All libraries loaded!")



df = pd.read_csv('WA_Fn-UseC_-HR-Employee-Attrition.csv')

print(f"Rows    : {df.shape[0]}")
print(f"Columns : {df.shape[1]}")
print(f"Nulls   : {df.isnull().sum().sum()}")
print()
print(df['Attrition'].value_counts())
df.head()


df.drop(columns=['EmployeeCount', 'Over18', 'StandardHours'], inplace=True)
print(f"✅ Cleaned! New shape: {df.shape}")


df['Attrition_Flag']    = df['Attrition'].map({'Yes': 1, 'No': 0})
df['OverTime_Flag']     = df['OverTime'].map({'Yes': 1, 'No': 0})
df['SatisfactionIndex'] = (df['JobSatisfaction'] + df['EnvironmentSatisfaction'] + df['WorkLifeBalance']) / 3
df['StagnationScore']   = df['YearsSinceLastPromotion'] / (df['YearsAtCompany'] + 1)

df['TenureBand'] = pd.cut(df['YearsAtCompany'],
                           bins=[0,2,5,10,40],
                           labels=['0-2 yrs','3-5 yrs','6-10 yrs','10+ yrs'])

df['IncomeBand'] = pd.cut(df['MonthlyIncome'],
                           bins=[0,3000,7000,20000],
                           labels=['Low','Mid','High'])

df['AgeGroup'] = pd.cut(df['Age'],
                         bins=[18,25,35,45,60],
                         labels=['18-25','26-35','36-45','46-60'])

print("✅ New columns created!")
print(df[['SatisfactionIndex','StagnationScore','TenureBand','IncomeBand']].head())


fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("HR Attrition — Overview", fontsize=14, fontweight='bold')

sizes = df['Attrition'].value_counts()
axes[0].pie(sizes, labels=sizes.index, autopct='%1.1f%%',
            colors=['#2ECC71','#E74C3C'], startangle=90,
            wedgeprops=dict(edgecolor='white', linewidth=2))
axes[0].set_title("Attrition Split")

dept = df.groupby(['Department','Attrition']).size().unstack(fill_value=0)
(dept.div(dept.sum(axis=1), axis=0)*100)['Yes'].sort_values().plot(
    kind='barh', ax=axes[1], color='#E74C3C')
axes[1].set_title("Attrition % by Department")

age_att = df.groupby(['AgeGroup','Attrition']).size().unstack(fill_value=0)
age_att.plot(kind='bar', ax=axes[2], color=['#2ECC71','#E74C3C'], edgecolor='white', rot=0)
axes[2].set_title("Count by Age Group")
axes[2].legend(title='Attrition')

plt.tight_layout()
plt.savefig('fig1_overview.png', bbox_inches='tight')
plt.show()
print("✅ Fig 1 done!")


fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("Key Attrition Drivers", fontsize=14, fontweight='bold')

sns.boxplot(data=df, x='Attrition', y='MonthlyIncome', ax=axes[0,0],
            palette={'Yes':'#E74C3C','No':'#2ECC71'})
axes[0,0].set_title("Income vs Attrition")

ot = df.groupby(['OverTime','Attrition']).size().unstack(fill_value=0)
(ot.div(ot.sum(axis=1), axis=0)*100)['Yes'].plot(
    kind='bar', ax=axes[0,1], color=['#2ECC71','#E74C3C'], edgecolor='white', rot=0)
axes[0,1].set_title("Attrition % by OverTime")

jr = df.groupby(['JobRole','Attrition']).size().unstack(fill_value=0)
(jr.div(jr.sum(axis=1), axis=0)*100)['Yes'].sort_values().plot(
    kind='barh', ax=axes[0,2], color='#E74C3C')
axes[0,2].set_title("Attrition % by Job Role")

sns.violinplot(data=df, x='Attrition', y='SatisfactionIndex', ax=axes[1,0],
               palette={'Yes':'#E74C3C','No':'#2ECC71'}, inner='quartile')
axes[1,0].set_title("Satisfaction Index vs Attrition")

tb = df.groupby(['TenureBand','Attrition']).size().unstack(fill_value=0)
(tb.div(tb.sum(axis=1), axis=0)*100)['Yes'].plot(
    kind='bar', ax=axes[1,1], color='#E74C3C', edgecolor='white', rot=0)
axes[1,1].set_title("Attrition % by Tenure Band")

sns.kdeplot(data=df[df['Attrition']=='Yes'], x='DistanceFromHome',
            ax=axes[1,2], label='Attrited', color='#E74C3C', fill=True, alpha=0.4)
sns.kdeplot(data=df[df['Attrition']=='No'], x='DistanceFromHome',
            ax=axes[1,2], label='Stayed', color='#2ECC71', fill=True, alpha=0.4)
axes[1,2].set_title("Distance from Home")
axes[1,2].legend()

plt.tight_layout()
plt.savefig('fig2_drivers.png', bbox_inches='tight')
plt.show()
print("✅ Fig 2 done!")


num_cols = df.select_dtypes(include=np.number).columns.tolist()
corr = df[num_cols].corr()['Attrition_Flag'].drop('Attrition_Flag').sort_values()

fig, ax = plt.subplots(figsize=(10, 8))
colors = ['#E74C3C' if v > 0 else '#2ECC71' for v in corr]
corr.plot(kind='barh', ax=ax, color=colors, edgecolor='white')
ax.axvline(0, color='black', linewidth=0.8)
ax.set_title("Feature Correlation with Attrition", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('fig3_correlation.png', bbox_inches='tight')
plt.show()
print("✅ Fig 3 done!")


df_ml = df.copy()
cat_cols = [c for c in df_ml.select_dtypes(include=['object','category']).columns if c != 'Attrition']

le = LabelEncoder()
for col in cat_cols:
    df_ml[col] = le.fit_transform(df_ml[col].astype(str))

X = df_ml.drop(columns=['Attrition','Attrition_Flag'])
y = df_ml['Attrition_Flag']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"✅ Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")
print(f"   Attrition rate in train: {y_train.mean()*100:.1f}%")


models = {
    'Logistic Regression' : LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced'),
    'Random Forest'       : RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced'),
    'Gradient Boosting'   : GradientBoostingClassifier(n_estimators=200, random_state=42),
}

results = {}

for name, model in models.items():
    X_tr = X_train_sc if name == 'Logistic Regression' else X_train
    X_te = X_test_sc  if name == 'Logistic Regression' else X_test

    model.fit(X_tr, y_train)
    y_pred   = model.predict(X_te)
    y_prob   = model.predict_proba(X_te)[:,1]
    test_auc = roc_auc_score(y_test, y_prob)

    results[name] = {'model': model, 'y_pred': y_pred,
                     'y_prob': y_prob, 'test_auc': test_auc}

    print(f"\n📊 {name}  |  AUC: {test_auc:.4f}")
    print(classification_report(y_test, y_pred, target_names=['Stayed','Attrited']))

best_name = max(results, key=lambda k: results[k]['test_auc'])
print(f"\n🏆 Best Model: {best_name}  (AUC = {results[best_name]['test_auc']:.4f})")


fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
    axes[0].plot(fpr, tpr, label=f"{name} (AUC={res['test_auc']:.3f})")
axes[0].plot([0,1],[0,1],'k--')
axes[0].set_title("ROC Curves", fontweight='bold')
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].legend()

cm = confusion_matrix(y_test, results[best_name]['y_pred'])
ConfusionMatrixDisplay(cm, display_labels=['Stayed','Attrited']).plot(
    ax=axes[1], colorbar=False, cmap='RdYlGn')
axes[1].set_title(f"Confusion Matrix — {best_name}", fontweight='bold')

plt.tight_layout()
plt.savefig('fig4_models.png', bbox_inches='tight')
plt.show()
print("✅ Fig 4 done!")


rf_model = results['Random Forest']['model']
feat_imp = pd.Series(rf_model.feature_importances_, index=X.columns)
top15 = feat_imp.nlargest(15).sort_values()

fig, ax = plt.subplots(figsize=(10, 7))
top15.plot(kind='barh', ax=ax, color='#2C3E50', edgecolor='white')
ax.set_title("Top 15 Features — Random Forest", fontsize=13, fontweight='bold')
ax.set_xlabel("Importance Score")
plt.tight_layout()
plt.savefig('fig5_feature_importance.png', bbox_inches='tight')
plt.show()
print("✅ Fig 5 done!")


df_export = df.copy()
best_model = results[best_name]['model']
X_full = df_ml.drop(columns=['Attrition','Attrition_Flag'])

X_input = scaler.transform(X_full) if best_name == 'Logistic Regression' else X_full
df_export['Attrition_Risk_Score'] = best_model.predict_proba(X_input)[:,1]

df_export['Risk_Category'] = pd.cut(
    df_export['Attrition_Risk_Score'],
    bins=[0, 0.3, 0.6, 1.0],
    labels=['Low Risk','Medium Risk','High Risk']
)

for col in df_export.select_dtypes(include='category').columns:
    df_export[col] = df_export[col].astype(str)

df_export.to_csv('HR_Attrition_PowerBI.csv', index=False)

print("🎉 PYTHON PROJECT COMPLETE!")
print(f"✅ CSV exported → HR_Attrition_PowerBI.csv")
print(f"   Rows : {len(df_export):,}")
print(f"   Cols : {len(df_export.columns)}")
print()
print("📊 KEY STATS:")
print(f"   Attrition Rate      : {df['Attrition_Flag'].mean()*100:.1f}%")
print(f"   Avg Monthly Income  : ${df['MonthlyIncome'].mean():,.0f}")
print(f"   OverTime Attrition  : {df[df['OverTime']=='Yes']['Attrition_Flag'].mean()*100:.1f}%")
print(f"   High Risk Employees : {(df_export['Risk_Category']=='High Risk').sum()}")
print()
print("🚀 NOW OPEN POWER BI WITH HR_Attrition_PowerBI.csv !")