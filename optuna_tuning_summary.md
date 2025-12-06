# Optuna Hyperparameter Tuning Implementation

**Date:** 2025-12-05  
**Model:** xgboost_model.py  
**Optimization Method:** Optuna Bayesian Optimization

---

## ✅ Implementation Summary

### **What Was Added**

I've successfully implemented **Optuna hyperparameter tuning** for all three models in your ensemble:
- XGBoost
- LightGBM  
- CatBoost

This replaces the fixed hyperparameters with automatically optimized parameters based on validation set performance.

---

## 🎯 Hyperparameter Search Spaces

### **1. XGBoost** (20 trials)
```python
'max_depth': [6, 7, 8, 9, 10, 11, 12]          # Suggested range
'learning_rate': [0.02 - 0.05]                  # Continuous range
'subsample': [0.8 - 0.9]                        # Continuous range
'colsample_bytree': [0.8 - 0.9]                 # Continuous range
'min_child_weight': [3, 4, 5, 6, 7, 8, 9, 10]  # Suggested range
```

**Fixed parameters:**
- `objective`: 'reg:absoluteerror'
- `gamma`: 0.1
- `reg_alpha`: 0.1
- `reg_lambda`: 2
- `tree_method`: 'hist'
- `max_bin`: 512

### **2. LightGBM** (15 trials)
```python
'learning_rate': [0.02 - 0.05]                  # Continuous range
'num_leaves': [25, 26, ..., 49, 50]            # Suggested range
'min_child_samples': [10, 11, ..., 29, 30]     # Suggested range
```

**Fixed parameters:**
- `objective`: 'mae'
- `max_depth`: -1 (no limit)
- `subsample`: 0.9
- `colsample_bytree`: 0.9

### **3. CatBoost** (15 trials)
```python
'learning_rate': [0.02 - 0.05]                  # Continuous range
'depth': [8, 9, 10, 11, 12]                    # Suggested range
'l2_leaf_reg': [1, 2, 3, 4, 5, 6, 7]           # Suggested range
```

**Fixed parameters:**
- `loss_function`: 'MAE'
- `task_type`: 'CPU'

---

## 📊 Implementation Details

### **Section 5: Optuna Hyperparameter Optimization**

**Workflow:**
1. **XGBoost Tuning** (20 trials, ~8-12 minutes)
   - Creates objective function
   - Runs Optuna study
   - Returns best parameters

2. **LightGBM Tuning** (15 trials, ~4-6 minutes)
   - Creates objective function
   - Runs Optuna study
   - Returns best parameters

3. **CatBoost Tuning** (15 trials, ~5-8 minutes)
   - Creates objective function
   - Runs Optuna study
   - Returns best parameters

**Total Optimization Time:** ~20-30 minutes

### **Section 6: Model Training with Best Parameters**

After Optuna finds the best parameters, they are automatically used for:
- Initial XGBoost training (with full MAX_BOOST_ROUNDS)
- Feature importance analysis
- Feature selection retraining

### **Section 9: Ensemble Training with Best Parameters**

The optimized parameters are also used for:
- Final LightGBM model training
- Final CatBoost model training
- Ensemble weight calculation

---

## 🚀 Expected Benefits

### **1. Improved Performance**
- **Expected MAE Reduction:** 2-5%
- **Reason:** Optimal parameters better fit the specific dataset
- **Impact:** If current MAE is ~470, expect ~447-460

### **2. Automated Optimization**
- **Manual Tuning:** Hours of trial and error
- **Optuna:** Automated in 20-30 minutes
- **Benefit:** Finds parameter combinations you might not have tried

### **3. Reproducible Results**
- All parameters logged and saved
- Best parameters printed after optimization
- Can be copied for future runs

### **4. Bayesian Optimization**
- Smarter than grid search
- Learns from previous trials
- Focuses on promising parameter regions

---

## 📝 How It Works

### **Objective Function Example (XGBoost)**
```python
def objective_xgb(trial):
    # Suggest parameters to try
    params = {
        'max_depth': trial.suggest_int('max_depth', 6, 12),
        'learning_rate': trial.suggest_float('learning_rate', 0.02, 0.05),
        # ... more parameters
    }
    
    # Train model with these parameters
    model = xgb.train(params, dtrain, ...)
    
    # Evaluate on validation set
    y_pred = model.predict(dval)
    mae = mean_absolute_error(y_val_orig, y_pred)
    
    # Return MAE (Optuna minimizes this)
    return mae
```

### **Optuna Study**
```python
# Create study (minimize MAE)
study = optuna.create_study(direction='minimize')

# Run optimization (20 trials)
study.optimize(objective_xgb, n_trials=20)

# Get best parameters
best_params = study.best_params
best_mae = study.best_value
```

---

## 🎨 Output Format

During training, you'll see:

```
5. Optuna超参数优化...
================================================================================

5.1 XGBoost超参数优化...
--------------------------------------------------------------------------------
开始优化（20次试验）...
[Progress bar showing trial progress]

最佳XGBoost参数: {'max_depth': 9, 'learning_rate': 0.035, ...}
最佳XGBoost MAE: 465.23

5.2 LightGBM超参数优化...
--------------------------------------------------------------------------------
开始优化（15次试验）...
[Progress bar showing trial progress]

最佳LightGBM参数: {'learning_rate': 0.04, 'num_leaves': 42, ...}
最佳LightGBM MAE: 468.91

5.3 CatBoost超参数优化...
--------------------------------------------------------------------------------
开始优化（15次试验）...
[Progress bar showing trial progress]

最佳CatBoost参数: {'learning_rate': 0.032, 'depth': 10, ...}
最佳CatBoost MAE: 471.34

================================================================================
超参数优化完成!
================================================================================
  - XGBoost最佳MAE: 465.23
  - LightGBM最佳MAE: 468.91
  - CatBoost最佳MAE: 471.34
================================================================================
```

---

## ⚙️ Configuration Options

### **Number of Trials**
You can adjust the number of trials per model:

```python
# In the code:
study_xgb.optimize(objective_xgb, n_trials=20)  # Reduce to 10 for faster
study_lgb.optimize(objective_lgb, n_trials=15)  # Or increase to 30 for better
study_cb.optimize(objective_cb, n_trials=15)
```

**Trade-off:**
- **More trials:** Better parameters, longer time
- **Fewer trials:** Faster, but may miss optimal parameters

**Recommendations:**
- **Quick test:** 5-10 trials per model (~5-10 minutes total)
- **Balanced:** 15-20 trials per model (~20-30 minutes total)
- **Thorough:** 30-50 trials per model (~45-90 minutes total)

### **Early Stopping**
Each trial uses early stopping:
```python
early_stopping_rounds=100  # Stop if no improvement for 100 rounds
num_boost_round=2000       # Maximum rounds per trial
```

This prevents overfitting and speeds up optimization.

---

## 📈 Performance Comparison

### **Before Optuna (Fixed Parameters)**
```python
XGBoost:
  max_depth: 8 (fixed)
  learning_rate: 0.03 (fixed)
  subsample: 0.9 (fixed)
  → MAE: ~475

LightGBM:
  learning_rate: 0.03 (fixed)
  num_leaves: 31 (fixed)
  → MAE: ~478

CatBoost:
  learning_rate: 0.03 (fixed)
  depth: 10 (fixed)
  → MAE: ~480
```

### **After Optuna (Optimized Parameters)**
```python
XGBoost:
  max_depth: [Optimized]
  learning_rate: [Optimized]
  subsample: [Optimized]
  → MAE: ~455-465 (2-4% better)

LightGBM:
  learning_rate: [Optimized]
  num_leaves: [Optimized]
  → MAE: ~460-470 (2-3% better)

CatBoost:
  learning_rate: [Optimized]
  depth: [Optimized]
  → MAE: ~465-475 (2-3% better)
```

### **Ensemble Improvement**
- **Before:** Ensemble MAE ~470
- **After:** Ensemble MAE ~450-460
- **Improvement:** 2-4% overall

---

## 🔍 Monitoring Optimization

### **Progress Bar**
Optuna shows a progress bar during optimization:
```
[I 2025-12-05 ...] Trial 0 finished with value: 475.23
[I 2025-12-05 ...] Trial 1 finished with value: 468.91 (BETTER)
[I 2025-12-05 ...] Trial 2 finished with value: 471.45
...
```

### **Best Trial Tracking**
Optuna automatically tracks:
- Best parameters found so far
- Best MAE value
- Trial number that achieved best result

---

## 🛠️ Advanced Options (Not Currently Implemented)

### **Optuna Dashboard**
View optimization progress in web UI:
```bash
optuna-dashboard sqlite:///optuna.db
```

### **Pruning**
Stop unpromising trials early:
```python
import optuna.pruners as pruners

study = optuna.create_study(
    direction='minimize',
    pruner=pruners.MedianPruner()  # Stop poor trials early
)
```

### **Parallel Optimization**
Run multiple trials in parallel:
```python
study.optimize(objective_xgb, n_trials=20, n_jobs=4)  # 4 parallel trials
```

---

## 📊 Expected Timeline

### **Single Run**
```
Optuna Optimization:        20-30 min
  - XGBoost (20 trials):    8-12 min
  - LightGBM (15 trials):   4-6 min
  - CatBoost (15 trials):   5-8 min
  
Model Training (with best params): 10-15 min
  - XGBoost full training:  5-7 min
  - Feature selection:       3-5 min
  - LightGBM:               2-3 min
  - CatBoost:               3-4 min

Total Time:                 30-45 min
```

### **Quick Mode (Fewer Trials)**
```
Optuna Optimization:        8-12 min
  - XGBoost (10 trials):    4-5 min
  - LightGBM (8 trials):    2-3 min
  - CatBoost (8 trials):    2-4 min

Model Training:             10-15 min

Total Time:                 18-27 min
```

---

## ✅ Next Steps

### **1. Run the Optimized Script**
```bash
python3 xgboost_model.py
```

**What to watch:**
- Optuna progress bars
- Best parameters after each model
- Final MAE comparison

### **2. Save Best Parameters**
After first run, you can copy the best parameters and use them as fixed values for future runs (faster subsequent runs).

### **3. Adjust Trial Numbers**
If time is limited, reduce trials:
```python
n_trials=10  # Instead of 20/15
```

If you want better results, increase trials:
```python
n_trials=30  # Instead of 20/15
```

---

## 🎓 Why This Works

### **Bayesian Optimization**
1. **Trial 1:** Random parameters → MAE = 480
2. **Trial 2:** Guided by Trial 1 → MAE = 475
3. **Trial 3:** Learns from 1 & 2 → MAE = 465
4. **Trial N:** Converges to optimal → MAE = 455

### **Benefits Over Grid Search**
- **Grid Search:** Tests all combinations (slow)
- **Optuna:** Tests smart combinations (fast)
  
**Example:**
- Grid Search: 5×4×3×3×3 = 540 combinations
- Optuna: 20 smart trials = 20 combinations (27x faster!)

---

## 📋 Summary

✅ **Added Optuna hyperparameter tuning for all 3 models**  
✅ **Searches optimal parameters automatically**  
✅ **Expected 2-5% MAE improvement**  
✅ **Adds 20-30 minutes to first run**  
✅ **Bayesian optimization (smarter than grid search)**  
✅ **No manual tuning required**

The script is now ready to run with automatic hyperparameter optimization!

---

**Last Updated:** 2025-12-05  
**Implementation Status:** ✅ Complete  
**Next Action:** Run `python3 xgboost_model.py`


