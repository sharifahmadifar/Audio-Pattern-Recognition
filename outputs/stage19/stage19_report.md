# Stage19: Group ablation

      feature_set         model  n_features  accuracy_mean  accuracy_sd  macro_f1_mean  macro_f1_sd
         Combined Random_Forest          38         0.8125     0.040505       0.809283     0.042816
         Combined       SVM_RBF          38         0.8525     0.036870       0.850012     0.038704
             MFCC Random_Forest          26         0.7550     0.039131       0.751315     0.039969
             MFCC       SVM_RBF          26         0.7725     0.070931       0.769863     0.074290
    MFCC_Spectral Random_Forest          34         0.7825     0.050467       0.778496     0.053525
    MFCC_Spectral       SVM_RBF          34         0.8100     0.045415       0.806811     0.050786
    MFCC_Temporal Random_Forest          30         0.8125     0.044194       0.811536     0.044568
    MFCC_Temporal       SVM_RBF          30         0.8175     0.057009       0.813694     0.061730
Temporal_Spectral Random_Forest          12         0.7250     0.060596       0.721969     0.059740
Temporal_Spectral       SVM_RBF          12         0.7150     0.065788       0.710096     0.066936

50 model fits, 4000 OOF predictions. All 2400 historical stage17 predictions match exactly.

Fixed C=10/gamma=scale and 300 trees, seed=42. The SVM scaler is fitted only on training folds. gamma=scale and the Forest default feature subsampling adapt to feature dimensionality; this is a comparison of fixed learning recipes, not a pure causal removal effect.

Same benchmark already inspected; comparisons are exploratory. Fold SD is not a confidence interval. No statistical-significance claim is made. Six SVM audio cases were selected by filename order, preferring distinct true classes within each transition. They are illustrative, not a random representative sample. No audio has been listened to in this stage. Acoustic explanations remain pending source-audio inspection.
