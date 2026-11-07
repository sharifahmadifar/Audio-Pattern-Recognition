# Stage 18: Combined-model explainability

All 800 combined-model predictions reproduced exactly from supplied stage17 features.
Five official held-out folds; 5 permutations per feature/group per fold; scoring: macro-F1.
Models and preprocessing match stage17. Scaler is fitted only on training rows.

## SVM_RBF

### feature
```
  model    kind                name  importance_mean  importance_fold_sd
SVM_RBF feature        mfcc_01_mean         0.057278            0.024454
SVM_RBF feature        time_rms_std         0.056918            0.017615
SVM_RBF feature        mfcc_02_mean         0.055375            0.018826
SVM_RBF feature       time_rms_mean         0.053928            0.030596
SVM_RBF feature spec_rolloff85_mean         0.046596            0.024465
SVM_RBF feature        mfcc_05_mean         0.045858            0.027230
SVM_RBF feature        mfcc_04_mean         0.042647            0.004546
SVM_RBF feature         mfcc_01_std         0.042176            0.019166
SVM_RBF feature        mfcc_06_mean         0.036022            0.015461
SVM_RBF feature        mfcc_13_mean         0.034159            0.010129
```

### group
```
  model  kind     name  importance_mean  importance_fold_sd
SVM_RBF group     MFCC         0.624377            0.029918
SVM_RBF group Spectral         0.203966            0.052623
SVM_RBF group Temporal         0.146648            0.019864
```

## Random_Forest

### feature
```
        model    kind              name  importance_mean  importance_fold_sd
Random_Forest feature      time_rms_std         0.036478            0.016148
Random_Forest feature     time_rms_mean         0.011563            0.015214
Random_Forest feature       mfcc_11_std         0.009983            0.016602
Random_Forest feature      mfcc_01_mean         0.005596            0.016012
Random_Forest feature spec_flatness_std         0.004569            0.017911
Random_Forest feature       mfcc_10_std         0.004477            0.021108
Random_Forest feature      mfcc_03_mean         0.004182            0.015759
Random_Forest feature      mfcc_04_mean         0.004170            0.009174
Random_Forest feature      mfcc_12_mean         0.003438            0.006692
Random_Forest feature       mfcc_01_std         0.002890            0.021358
```

### group
```
        model  kind     name  importance_mean  importance_fold_sd
Random_Forest group     MFCC         0.530178            0.056716
Random_Forest group Spectral         0.172708            0.030647
Random_Forest group Temporal         0.098269            0.034233
```

## Interpretation and limitations

Importance measures model reliance under shuffling, not causal effects or retraining gains.
Group shuffling preserves relationships within that group but disrupts relationships with other features.
Correlated features can mask or redistribute importance. Feature/group importances are not additive.
Negative values are retained. Fold SD is descriptive, not a confidence interval.
This is exploratory analysis of an already inspected benchmark, not new external validation.
Original audio extraction was not rerun here; the input is the user-supplied stage17 feature CSV.
