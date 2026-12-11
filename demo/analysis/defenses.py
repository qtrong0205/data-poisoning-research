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
        "Khung phân tích pipeline phân cụm activation (PCA + 2-Means trên từng nhãn gán): "
        "ma trận phát hiện đa kịch bản (E-AC1), độ nhạy 54 cấu hình siêu tham số (E-AC2), "
        "khôi phục mô hình trên subset 30% (E-AC3) và xác nhận trên full train set 43,429 mẫu (E-AC4)."
    ),
    filename_keywords=("activation_cluster", "activation_clustering", "eac1", "eac2", "eac3", "eac4", "ac_"),
    metric_columns=(
        "precision", "recall", "f1", "fpr", "retained_ratio",
        "flagged_count", "poison_count", "tp", "fp", "fn", "tn",
        "accuracy", "macro_f1", "asr",
    ),
)
