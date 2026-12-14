# IBM HR Employee Attrition Analysis and Prediction

An exploratory analysis and baseline machine-learning study of employee attrition using the IBM HR Analytics dataset. The project includes descriptive analysis, a rendered EDA report, and a separate notebook that compares Random Forest and Logistic Regression classifiers.

## Project at a glance

- **Dataset:** 1,470 employee records and 35 original columns.
- **Target:** `Attrition` (`Yes` = employee left, `No` = employee stayed).
- **Class distribution:** 1,233 stayed (83.9%) and 237 left (16.1%).
- **Data quality:** The supplied CSV has no missing values and no duplicate rows.
- **Purpose:** Explore historical patterns and demonstrate attrition classification. Results are exploratory, not causal or production-ready.

## Repository contents

| File | Purpose |
| --- | --- |
| `Employee_Attrition_Data.csv` | Source employee dataset used by the EDA notebook. |
| `Employee_Attrition_Data.ipynb` | Exploratory data analysis (EDA), visualizations, and descriptive findings. |
| `Employee_Attrition_Data.py` | Python export of the EDA workflow; expects the CSV in the working directory. |
| `Employee_Attrition_EDA_Report.html` | Rendered HTML export of the EDA notebook. |
| `Employee_Attrition_Report.pdf` | Dashboard and summary report. |
| `Employee_Attrition_Analysis.pbix` | Editable Power BI dashboard with the interactive report. |
| `Predicting-Employee-Attrition.ipynb` | Data preprocessing, model training, and evaluation experiments. |
| `LICENSE` | Apache License 2.0 for the project code. |

The Power BI `.pbix` file contains the interactive editable report. The dataset may have separate terms from the project code; review its source terms before redistribution.

## Findings from the supplied data

Rates below use the number of employees in each group as the denominator, rather than comparing raw departure counts. They describe this dataset only and do not establish causes.

- Overall attrition is **16.1%** (237 of 1,470 employees).
- The **Sales** department has a 20.6% attrition rate (92/446), compared with 13.8% in **Research & Development** (133/961). **Human Resources** is 19.0% (12/63), based on a much smaller group.
- By job role, **Sales Representatives** have the highest observed rate at 39.8% (33/83); **Laboratory Technicians** are at 23.9% (62/259). Small groups should be interpreted cautiously.
- **Single** employees have a 25.5% rate (120/470), versus 12.5% for married employees (84/673).
- Employees who left have lower observed averages than those who stayed: monthly income **4,787 vs. 6,833**, age **33.6 vs. 37.6 years**, and total working years **8.2 vs. 11.9**.

These comparisons are descriptive. They should not be interpreted as evidence that any single characteristic causes an employee to leave.

## Prediction experiments

The prediction notebook converts `Attrition` to a binary target, one-hot encodes selected categorical columns, removes constant fields and the employee identifier, then uses a stratified 80/20 train-test split (`random_state=42`). The table reflects the saved outputs in that notebook; it is not a new independent validation run.

| Model | Accuracy | Attrition precision | Attrition recall | Attrition F1 |
| --- | ---: | ---: | ---: | ---: |
| Random Forest | 84% | 57% | 9% | 15% |
| Class-weighted Random Forest | 84% | 48% | 28% | 35% |
| Class-weighted Logistic Regression | 74% | 33% | 60% | 43% |

Because only 16.1% of records represent attrition, a classifier that always predicts “stayed” would already achieve about **83.9% accuracy**. Accuracy alone therefore gives a misleading view of usefulness. In the recorded experiments, class-weighted Logistic Regression identifies more leavers (60% recall), while some predictions are false positives (33% precision). The preferred model depends on the costs of missed leavers versus unnecessary follow-up.

The notebook does not report ROC-AUC or PR-AUC, cross-validation, threshold tuning, calibration, or a fairness assessment. Its one test split is a baseline comparison, not evidence of deployment readiness. Feature importance or model associations should not be presented as causal explanations.

## Run the analysis

Use Python 3 and install the libraries used by the notebooks:

```bash
python -m pip install pandas numpy matplotlib seaborn scikit-learn jupyter kagglehub
```

Start Jupyter from the directory containing the project files:

```bash
jupyter lab
```

1. Open `Employee_Attrition_Data.ipynb` and run its cells from top to bottom. It reads `Employee_Attrition_Data.csv` from the current working directory.
2. Open `Predicting-Employee-Attrition.ipynb` and run its cells from top to bottom. As supplied, it downloads the dataset through KaggleHub and therefore needs internet access. To use the local CSV instead, replace the Kaggle download/loading cell with:

   ```python
   import pandas as pd
   df = pd.read_csv("Employee_Attrition_Data.csv")
   ```

3. The EDA script can be run from the project directory with `python Employee_Attrition_Data.py`. Plot display depends on the local Python/Matplotlib environment.

If a notebook kernel is restarted, rerun the cells in order so imports and variables are defined. No dependency lockfile or pinned package versions were included with the supplied files.

## Recommended next steps

- Put all preprocessing inside a scikit-learn `Pipeline` and fit it on the training data only; the current prediction notebook creates one-hot columns before splitting.
- Compare models with stratified cross-validation and report confusion matrices, attrition precision/recall/F1, PR-AUC, and ROC-AUC.
- Tune the decision threshold against an explicitly agreed HR follow-up cost, and check probability calibration.
- Assess subgroup performance and potential bias before any real-world use. Do not use this model as the sole basis for employment, promotion, or termination decisions.

## Data source and license

The prediction notebook downloads `pavansubhasht/ibm-hr-analytics-attrition-dataset` via KaggleHub. The repository includes an Apache License 2.0 `LICENSE`; that license does not automatically grant rights to the underlying dataset. Confirm the dataset's own license and terms before reuse or redistribution.

## Attribution

Prepared by **@Bablu Analyst**. See the project profile at [GitHub](https://github.com/Bablu-Analyst) and [LinkedIn](https://www.linkedin.com/in/bablu-yadav-62b625330/).
