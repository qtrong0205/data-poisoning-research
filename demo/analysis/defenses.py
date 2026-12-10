from demo.analysis.base import AnalysisPlugin

LOSS_FILTERING_ANALYSIS = AnalysisPlugin(
    key="loss_based_filtering",
    title="Defense 1 — Loss-based Filtering",
    description=(
        "Khung phân tích pipeline lọc mẫu theo loss / kNN disagreement: hiệu năng model sau defense, "
        "Precision/Recall/F1/ROC-AUC/PR-AUC của detector, False Positive và Missed Poison. "
        "Lưu ý: Mã E-LF* trong thư mục loss-based_filtering chỉ kịch bản tấn công Label Flipping "
        "được đem ra phòng thủ."
    ),
    filename_keywords=("loss-based_filtering", "loss_based", "loss_filter", "lbf"),
    metric_columns=(
        "precision", "recall", "f1", "fpr", "retained_data_ratio", "roc_auc", "pr_auc",
        "baseline_acc", "attack_acc", "defense_acc", "oracle_acc", "recovery_ratio",
        "defense_f1", "attack_f1", "baseline_f1",
    ),
)

ACTIVATION_CLUSTERING_ANALYSIS = AnalysisPlugin(
    key="activation_clustering",
    title="Defense 2 — Activation Clustering",
    description=(
        "Khung phân tích pipeline phân cụm activation: hiệu năng sau lọc và "
        "các metrics phát hiện poison. Có thể mở rộng thêm cluster-level metrics."
    ),
    filename_keywords=("activation_cluster", "activation_clustering", "ac_"),
    metric_columns=("accuracy", "clean_accuracy", "macro_f1", "weighted_f1", "precision", "recall", "detector_f1", "false_positive_rate", "missed_poison_rate"),
)
