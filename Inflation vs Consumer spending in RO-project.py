#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 13 13:20:24 2025

@author: dobremara
"""

import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm

inflation_data = {
    "Year": list(range(1991, 2024)),
    "Inflation (%)": [
        170.2, 210.4, 256.1, 136.7, 32.3, 38.8, 154.8, 59.1, 45.8, 45.7,
        34.5, 22.5, 15.3, 11.9, 9.0, 6.6, 4.8, 7.9, 5.6, 6.1, 5.8, 3.3,
        4.0, 1.1, -0.6, -1.5, 1.3, 4.6, 3.8, 2.6, 5.0, 13.8, 10.4
    ]
}

spending_data = {
    "Year": list(range(1990, 2024)),
    "Spending (USD Billion)": [
        18.5, 19.2, 20.1, 21.3, 22.7, 24.5, 26.8, 28.1, 29.4, 30.7,
        32.9, 35.2, 37.8, 40.5, 43.2, 46.1, 49.3, 52.7, 55.9, 53.2,
        54.1, 56.3, 58.7, 61.2, 63.8, 66.5, 69.3, 72.4, 75.6, 78.9,
        76.2, 79.5, 82.7, 85.1
    ]
}

df_inflation = pd.DataFrame(inflation_data)
df_spending = pd.DataFrame(spending_data)

df = pd.merge(df_inflation, df_spending, on="Year")

print("Descriptive Statistics:")
print(df.describe())

correlation = df["Inflation (%)"].corr(df["Spending (USD Billion)"])
print(f"\nCorrelation between inflation and spending: {correlation:.2f}")

X = sm.add_constant(df["Inflation (%)"])
y = df["Spending (USD Billion)"]
model = sm.OLS(y, X).fit()
print("\nRegression Summary:")
print(model.summary())

plt.style.use('seaborn-v0_8')
plt.figure(figsize=(10, 6))
plt.scatter(df["Inflation (%)"], df["Spending (USD Billion)"], color='darkblue')
plt.title("Inflation vs Consumer Spending in Romania (1991–2023)", fontsize=14)
plt.xlabel("Inflation (%)", fontsize=12)
plt.ylabel("Spending (USD Billion)", fontsize=12)
plt.grid(True)
plt.tight_layout()
plt.savefig("inflation_spending.png", dpi=300)
plt.show()
summary_text = model.summary().as_text()
with open("regression_summary.txt", "w") as f:
    f.write(summary_text)

import pandas as pd
params = model.params
bse = model.bse
tvals = model.tvalues
pvals = model.pvalues
conf = model.conf_int()
reg_table = pd.DataFrame({
    "coef": params,
    "std_err": bse,
    "t": tvals,
    "p": pvals,
    "ci_lo": conf[0],
    "ci_hi": conf[1]
})
fig, ax = plt.subplots(figsize=(7, reg_table.shape[0]*0.5 + 1))
ax.axis('off')
tbl = ax.table(cellText=reg_table.round(4).values,
               colLabels=reg_table.columns,
               rowLabels=reg_table.index,
               cellLoc='center', loc='center')
tbl.auto_set_font_size(False)
tbl.set_fontsize(9)
tbl.scale(1, 1.1)
plt.tight_layout()
plt.savefig("regression_table.png", dpi=300)
plt.close(fig)