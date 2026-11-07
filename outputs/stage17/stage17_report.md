# Stage 17: Feature-family comparison

      feature_set         model  n_features  accuracy_mean  accuracy_std  macro_f1_mean  macro_f1_std
         Combined Random_Forest          38         0.8125      0.040505       0.809283      0.042816
         Combined       SVM_RBF          38         0.8525      0.036870       0.850012      0.038704
             MFCC Random_Forest          26         0.7550      0.039131       0.751315      0.039969
             MFCC       SVM_RBF          26         0.7725      0.070931       0.769863      0.074290
Temporal_Spectral Random_Forest          12         0.7250      0.060596       0.721969      0.059740
Temporal_Spectral       SVM_RBF          12         0.7150      0.065788       0.710096      0.066936

Historical MFCC comparison: {"allclose": true, "rtol": 1e-05, "atol": 1e-06, "max_absolute_difference": 1.5087890631093615e-05}

All models use official held-out folds. Full audio extraction completed in this run. This extension uses an already inspected benchmark: results are exploratory, not a new untouched test. No superiority or statistical significance is claimed solely from mean differences. MFCC has 26 features; Temporal_Spectral 12; Combined 38. Standard deviations describe fold variation, not confidence intervals.
