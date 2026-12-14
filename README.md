# Employee Attrition Risk

**Question:** which employees are most likely to leave, and what can HR do about it?

## Results (held-out test set, 368 employees)

| Metric | Value |
|---|---|
| ROC AUC | 0.803 |
| Average precision | 0.596 (baseline 0.16) |
| Attrition in the riskiest 20% | 48.6% (vs 16% overall) |
| Leavers found in that 20% | 61% |

By reviewing 20% of employees, HR reaches about 3 in 5 of the people who left.
Logistic regression beat random forest in cross-validation (0.837 vs 0.808), so the simpler model won.

## What drives attrition

![Top drivers](reports/drivers.png)

In the full data, employees working overtime left at **30.5%**, against 10.4% for everyone else.

![Overtime](reports/overtime.png)

## Suggested actions
These are ideas to test, not proven fixes.
- Review workload for teams with regular overtime.
- Hold career conversations with people long overdue for promotion.
- Follow up on low job and environment satisfaction scores.

## Responsible use
- Gender, age and marital status are **not** model inputs.
- [fairness_audit.csv](reports/fairness_audit.csv) shows that single and younger employees are still flagged more often. Their actual attrition is also higher, but other features can act as proxies.
- Use scores to offer support, never for hiring, firing, pay or promotion decisions.

## Limitations
- The data is **fictional** (created by IBM data scientists), so results say nothing about a real company.
- One small snapshot with no dates, so it cannot say *when* someone will leave.
- Drivers are associations, not causes.

## Run it
```bash
pip install -r requirements.txt
python -m src.train
python -m pytest
```

## Data
[IBM HR attrition data](https://github.com/IBM/employee-attrition-aif360), from IBM's Apache 2.0 repository.
