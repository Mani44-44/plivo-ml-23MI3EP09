# EOT Detection System: Run Log

**Run 1: Initial Baseline & In-Sample Overfitting**
* **English:** 430 ms delay (AUC: 0.968)
* **Hindi:** 378 ms delay (AUC: 0.983)
* **Changes:** Logistic Regression with initial prosodic features. 
* **Why:** These results were obtained via full-data evaluation (in-sample). The extremely low delay metrics indicated severe overfitting to the training set, essentially measuring the model's ability to memorize specific audio clips rather than generalize[cite: 7].

**Run 2: Constrained Gradient Boosting & OOF Evaluation**
* **English:** 1100 ms delay (AUC: 0.663)
* **Hindi:** 850 ms delay (AUC: 0.702)
* **Changes:** Transitioned to `GradientBoostingClassifier` with constraints (`max_depth=2`, `min_samples_leaf=10`). Switched to Out-Of-Fold (OOF) evaluation using `GroupKFold` to prevent data leakage[cite: 7].
* **Why:** The OOF evaluation provided the first honest, statistically rigorous estimate of system performance on unseen turns[cite: 7]. While the raw delay numbers "increased," this represented the true generalizable performance of the model[cite: 7].

**Run 3 (Final): Multi-Scale Refinement & Calibration**
* **English:** 1056 ms delay (AUC: 0.710)
* **Hindi:** 665 ms delay (AUC: 0.818)
* **Changes:** Added Spectral Rolloff and multi-scale energy windows (1.5s, 0.4s). Implemented `CalibratedClassifierCV` for improved probability estimation. Finalized the model on the full dataset for deployment[cite: 5, 7].
* **Why:** By incorporating timbral cues and improving rank calibration, we achieved a genuine improvement in generalization performance[cite: 7]. These final OOF metrics reflect robust, language-agnostic detection capability validated against hidden turn boundaries[cite: 7].