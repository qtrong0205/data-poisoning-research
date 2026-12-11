import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from PIL import Image
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from demo import charts
from demo.analysis.activation_clustering import (
    ACDetectionRun,
    ACRecoveryRun,
    ACTIVATION_CLUSTERING_R2_PREFIX,
    ATTACK_SCENARIO_META,
    BACKDOOR_TARGET_CLASS_IDX,
    BACKDOOR_TARGET_CLASS_NAME,
    EAC_EXPERIMENT_INFO,
    R2_DEFERRED_RESULT_FILENAMES,
    build_recovery_comparison_df,
    discover_ac_detection_runs,
    discover_ac_recovery_runs,
    download_prefix,
    ensure_result_path,
    find_ac_root,
    is_r2_configured,
    load_eac1_matrix,
    load_eac2_grid,
    load_eac4_matrix,
    load_recovery_analysis,
    load_run_clusters_df,
    load_run_sample_pca,
    relative_to_project,
    summarize_eac4_detection,
)
from demo.components import show_prediction
from demo.config import (
    CHECKPOINTS,
    TRIGGER_POSITION,
    TRIGGER_SIZE,
)
from demo.core.cloud_storage import ensure_cloud_data_or_stop
from demo.core.inference import predict_image, predict_image_from_path
from demo.core.labels import load_class_names
from demo.core.trigger import apply_white_square_trigger

cloud_state = ensure_cloud_data_or_stop()


@st.cache_resource(show_spinner="Đang đồng bộ dữ liệu Activation Clustering từ Cloudflare R2...")
def _ensure_ac_prefix_synced() -> int:
    """Đảm bảo thư mục `activation_clustering` đã được đồng bộ kể cả khi container
    Streamlit Cloud đã chạy và cache `load_cloud_data()` từ phiên deploy trước đó.
    """
    if not is_r2_configured():
        return 0
    root = find_ac_root()
    marker = root / "E-AC1" / "eac1_detection_matrix.csv"
    if marker.exists():
        return 0
    return download_prefix(
        object_prefix=ACTIVATION_CLUSTERING_R2_PREFIX,
        destination_root=root,
        allowed_extensions=(".csv", ".json", ".yaml", ".yml", ".png"),
        excluded_filenames=R2_DEFERRED_RESULT_FILENAMES,
    )


_ensure_ac_prefix_synced()


def render_eac4_scope_notice() -> None:
    st.info(
        "**Phạm vi dữ liệu E-AC4 (Confirm trên Full Train Set):** "
        "Phần **Detection** đã hoàn tất đầy đủ trên cả 2 mốc tỷ lệ (5%, 20%) × 3 seed (42, 43, 44). "
        "Phần **Recovery (Retrain)** hiện trình bày kết quả đơn lẻ trên cấu hình đại diện "
        "`rate_0.05, seed_42` (chưa tổng hợp mean ± std đa seed do giới hạn tài nguyên tính toán)."
    )


st.title("🛡️ Defense — Activation Clustering Pipeline")
st.write(
    "Giao diện demo & phân tích thực nghiệm phòng thủ **Activation Clustering** (Chen et al., 2018) "
    "trên mô hình **MobileNetV2 / PlantVillage**, bao gồm 4 nhóm thí nghiệm: "
    "**E-AC1** (Ma trận phát hiện đa kịch bản tấn công), **E-AC2** (Độ nhạy 54 cấu hình siêu tham số), "
    "**E-AC3** (Khôi phục mô hình trên Subset 30%) và **E-AC4** (Xác nhận trên Full Train Set 43,429 mẫu)."
)

# Lưu ý bắt buộc về phạm vi dữ liệu của E-AC4
render_eac4_scope_notice()

with st.expander("Phương pháp luận của pipeline `activation_clustering` (Stage 1 Detection & Stage 2 Recovery)", expanded=False):
    st.markdown(
        "- **Nguyên lý cốt lõi:** Với các cuộc tấn công gán nhãn sai mục tiêu (đặc biệt là **Backdoor**), "
        "mẫu sạch của lớp đích và mẫu độc mang trigger tuy có **cùng nhãn gán trong tập train** nhưng kích hoạt "
        "các vùng đặc trưng khác nhau ở tầng áp chót (`pooled_features`, 1280 chiều trên MobileNetV2).\n"
        "- **Giai đoạn 1 — Per-Class PCA & 2-Means Clustering (không dùng tập test):**\n"
        "  1. Trích xuất vector biểu diễn (`pooled_features` 1280-D hoặc `logits` 38-D) cho từng mẫu train.\n"
        "  2. Gom nhóm mẫu theo **nhãn đang gán** (`0..37`, bỏ qua lớp có `< min_class_size = 20` mẫu).\n"
        "  3. Giảm chiều bằng **PCA** (`n_components` $\\in \\{5, 10, 20\\}$, mặc định `10`) rồi phân thành $k = 2$ cụm bằng **K-Means**.\n"
        "  4. **Quy tắc gắn cờ kép:** Cụm nhỏ hơn chỉ bị gắn cờ là nghi nhiễm độc (`flagged_ids.json`) khi **đồng thời** thỏa mãn:\n"
        "     - Tỷ lệ kích thước cụm nhỏ `min(relative_size) < size_threshold` (mặc định `0.35`), **và**\n"
        "     - Độ tách biệt cụm `silhouette_score > silhouette_threshold` (mặc định `0.15`).\n"
        "- **Giai đoạn 2 — Recovery (Filter + Retrain):** Loại bỏ các mẫu trong `flagged_ids.json` khỏi tập train, "
        "huấn luyện lại mô hình **MobileNetV2 mới** và đo lường đồng thời **Clean Test Accuracy / Macro F1** (10,876 mẫu) "
        "cùng **Backdoor ASR** (10,643 mẫu non-target gắn trigger)."
    )


# --------------------------------------------------------------------------- #
# Nạp dữ liệu có cache (kết hợp trực tiếp Cloudflare R2 & cache cục bộ)
# --------------------------------------------------------------------------- #
@st.cache_data(ttl=600, show_spinner=False)
def _cached_tables():
    root = find_ac_root()
    eac1 = load_eac1_matrix(root)
    eac2 = load_eac2_grid(root)
    eac4 = load_eac4_matrix(root)
    eac4_sum = summarize_eac4_detection(eac4)
    return root, eac1, eac2, eac4, eac4_sum


@st.cache_data(ttl=600, show_spinner=False)
def _cached_runs():
    root = find_ac_root()
    det_runs = discover_ac_detection_runs(root)
    rec_runs = discover_ac_recovery_runs(root)
    rec_df = build_recovery_comparison_df(rec_runs)
    return det_runs, rec_runs, rec_df


@st.cache_data(ttl=600, show_spinner="Đang tải dữ liệu phân cụm 38 lớp từ Cloud/Local...")
def _cached_clusters(clusters_path_str: str):
    names, _ = load_class_names()
    return load_run_clusters_df(Path(clusters_path_str), names)


@st.cache_data(ttl=600, show_spinner="Đang tải tọa độ PCA 2D (sample_results.csv) từ Cloudflare R2...")
def _cached_sample_pca(sample_csv_str: str) -> pd.DataFrame:
    names, _ = load_class_names()
    return load_run_sample_pca(Path(sample_csv_str), names)


ac_root, eac1_df, eac2_df, eac4_df, eac4_summary_df = _cached_tables()
detection_runs, recovery_runs, recovery_comp_df = _cached_runs()

if eac1_df.empty and eac2_df.empty and eac4_df.empty and not recovery_runs:
    st.warning(
        "Chưa tìm thấy dữ liệu kết quả Activation Clustering cục bộ hoặc trên Cloudflare R2 "
        f"(prefix `{ACTIVATION_CLUSTERING_R2_PREFIX}`). Hãy kiểm tra cấu hình `[r2]` trong Streamlit Secrets "
        "hoặc thư mục `results/defenses/activation_clustering`."
    )
    st.stop()

r2_active = is_r2_configured()
source_mode = (
    f"☁️ Cloudflare R2 (`{ACTIVATION_CLUSTERING_R2_PREFIX}`) → đồng bộ & tải on-demand"
    if r2_active
    else f"💾 Local offline (`{relative_to_project(ac_root)}`)"
)
st.caption(f"Nguồn dữ liệu đang hoạt động: {source_mode} · Thư mục làm việc: `{relative_to_project(ac_root)}`")

# --------------------------------------------------------------------------- #
# Thẻ chỉ số tổng quan (KPIs)
# --------------------------------------------------------------------------- #
k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "E-AC1 · Đa kịch bản tấn công",
    f"{len(eac1_df)} runs",
    "Backdoor (E-BD1/2/3) & LF (E-LF1/2)",
    delta_color="off",
)
if not eac2_df.empty:
    best_eac2 = eac2_df.loc[eac2_df["f1_pct"].idxmax()]
    k2.metric(
        "E-AC2 · Lưới siêu tham số",
        f"{len(eac2_df)} cấu hình",
        f"Best F1: {best_eac2['f1_pct']:.2f}% ({best_eac2['layer']}, PCA={int(best_eac2['n_components'])})",
        delta_color="off",
    )
else:
    k2.metric("E-AC2 · Lưới siêu tham số", "0 cấu hình")

eac3_runs = [r for r in recovery_runs if r.ac_suite == "E-AC3"]
eac4_rec_runs = [r for r in recovery_runs if r.ac_suite == "E-AC4"]

k3.metric(
    "E-AC3 · Recovery Subset 30%",
    f"{len(eac3_runs)} runs retrain",
    "E-BD1 @ rate 5% & 20% (seed 42)",
    delta_color="off",
)
k4.metric(
    "E-AC4 · Confirm Full Set",
    f"{len(eac4_df)} Det · {len(eac4_rec_runs)} Rec",
    "Det: 5%, 20% × 3 seeds | Rec: 5%, seed 42",
    delta_color="off",
)

st.divider()

# --------------------------------------------------------------------------- #
# 6 Tab chức năng chính
# --------------------------------------------------------------------------- #
tab_eac1, tab_eac2, tab_eac34, tab_drilldown, tab_inference, tab_export = st.tabs([
    "1. Ma trận Phát hiện Đa kịch bản (E-AC1)",
    "2. Độ nhạy Siêu tham số (E-AC2 — 54 Cấu hình)",
    "3. Khôi phục & Confirm Full Set (E-AC3 & E-AC4)",
    "4. Khảo sát Cụm 38 Lớp & Không gian PCA 2D",
    "5. Demo Inference Checkpoint Khôi phục (R2)",
    "6. Bảng Tổng hợp & Xuất CSV",
])


# =========================================================================== #
# TAB 1: E-AC1 — MA TRẬN PHÁT HIỆN ĐA KỊCH BẢN (CROSS-ATTACK DETECTION)
# =========================================================================== #
with tab_eac1:
    st.subheader(EAC_EXPERIMENT_INFO["E-AC1"]["title"])
    st.caption(EAC_EXPERIMENT_INFO["E-AC1"]["scope"])

    if eac1_df.empty:
        st.info("Không tìm thấy dữ liệu `eac1_detection_matrix.csv`.")
    else:
        c1_mode, c1_opt = st.columns([3, 2])
        eac1_view = c1_mode.selectbox(
            "Chọn góc nhìn phân tích trong E-AC1",
            options=[
                "1. Quét theo Poisoning Rate: Backdoor (E-BD1) vs Label Flipping (E-LF1, E-LF2)",
                "2. Độ nhạy theo Kích thước & Vị trí Trigger Backdoor tại Rate 20% (E-BD2 & E-BD3)",
                "3. Cơ cấu 13,028 mẫu tập Train sau bước lọc (TP / FP / FN / TN)",
            ],
            key="eac1_view_mode",
        )

        if eac1_view.startswith("1."):
            cat_x_1 = c1_opt.checkbox(
                "Trục X cách đều theo mức Poisoning Rate",
                value=True,
                key="eac1_cat_x",
            )
            sweep_sub = eac1_df[eac1_df["experiment"].isin(["E-BD1", "E-LF1", "E-LF2"])].copy()
            sweep_sub["rate"] = sweep_sub["rate_pct"]

            panels_top = [
                {"y": "recall_pct", "std": None, "title": "Recall — Tỷ lệ bắt trúng mẫu độc (%)", "zoom": False},
                {"y": "precision_pct", "std": None, "title": "Precision — Độ chính xác cờ gắn (%)", "zoom": False},
            ]
            panels_bot = [
                {"y": "f1_pct", "std": None, "title": "Detector F1 (%)", "zoom": False},
                {"y": "fpr_pct", "std": None, "title": "False Positive Rate — Báo động giả (%)", "zoom": True},
            ]
            st.plotly_chart(
                charts.rate_panels(
                    sweep_sub,
                    "scenario_label",
                    panels_top,
                    category_x=cat_x_1,
                    show_error=False,
                    height=400,
                ),
                width="stretch",
                config=charts.PLOT_CONFIG,
            )
            st.plotly_chart(
                charts.rate_panels(
                    sweep_sub,
                    "scenario_label",
                    panels_bot,
                    category_x=cat_x_1,
                    show_error=False,
                    height=400,
                ),
                width="stretch",
                config=charts.PLOT_CONFIG,
            )
            st.info(
                "**Nhận xét thực nghiệm trọng tâm từ E-AC1:**\n"
                "- **Backdoor `E-BD1` ở mức tỷ lệ thấp `1%` (127 mẫu độc):** Cụm độc trong lớp đích `Corn_(maize)___healthy` tách rất gọn "
                "và nhỏ hơn ngưỡng `size_threshold = 0.35`, giúp Activation Clustering bắt trọn **100% mẫu độc (Recall = 100%, FN = 0, F1 = 54.74%)**.\n"
                "- **Vùng mù ở tỷ lệ trung bình `2% – 30%` và sự đảo chiều ở `40%`:** Từ `2%–30%`, mẫu độc trong lớp đích tăng nhanh "
                "(255 → 3,825 mẫu trên chỉ ~350 mẫu sạch gốc của lớp đích), khiến cụm độc **trở thành cụm đa số** hoặc giao thoa mạnh với cụm sạch "
                "(`silhouette < 0.15` hoặc `min_size >= 0.35`), làm Recall giảm mạnh (`0% – 4.39%`). Ở `40%` (5,100 mẫu độc), K-Means tách lại một cụm phụ "
                "đậm đặc mẫu độc với **Precision = 90.15%, Recall = 32.82%, F1 = 48.12%**.\n"
                "- **Label Flipping (`E-LF1` vs `E-LF2`):** Với Random Flipping `E-LF1`, hiệu năng đạt đỉnh ở `rate 10% – 20%` "
                "(**F1 = 38.48%** @ 10%, **Precision = 64.19%** @ 20% và **80.88%** @ 30%). Ngược lại, Targeted Flipping `E-LF2` chỉ cấy 12–47 mẫu độc "
                "vào một lớp đích nên cụm nhiễu quá nhỏ để vượt ngưỡng `silhouette > 0.15` (`Recall = 0%`)."
            )

        elif eac1_view.startswith("2."):
            metric_opt_map = {
                "f1_pct": "Detector F1 (%)",
                "recall_pct": "Recall (%)",
                "precision_pct": "Precision (%)",
                "fpr_pct": "False Positive Rate (%)",
            }
            picked_m = c1_opt.selectbox(
                "Chỉ số so sánh",
                options=list(metric_opt_map.keys()),
                format_func=metric_opt_map.get,
                key="eac1_trig_metric",
            )
            col_bd2, col_bd3 = st.columns(2)
            with col_bd2:
                bd2_sub = eac1_df[eac1_df["experiment"] == "E-BD2"].copy()
                bd2_sub["size_label"] = bd2_sub["trigger_size"].map(lambda s: f"{int(float(s))}px")
                fig_bd2 = charts.bar_figure(
                    bd2_sub,
                    "size_label",
                    picked_m,
                    y_kind="percent",
                    x_title="Kích thước Trigger (bottom_right, rate 20%)",
                    y_title=metric_opt_map[picked_m],
                    title=f"E-BD2 — Ảnh hưởng của Trigger Size tới {metric_opt_map[picked_m]}",
                    height=390,
                )
                fig_bd2.update_yaxes(range=charts.y_range(bd2_sub[picked_m], "percent", True))
                st.plotly_chart(fig_bd2, width="stretch", config=charts.PLOT_CONFIG)
            with col_bd3:
                bd3_sub = eac1_df[eac1_df["experiment"] == "E-BD3"].copy()
                fig_bd3 = charts.bar_figure(
                    bd3_sub,
                    "trigger_position",
                    picked_m,
                    y_kind="percent",
                    x_title="Vị trí Trigger (16px, rate 20%)",
                    y_title=metric_opt_map[picked_m],
                    title=f"E-BD3 — Ảnh hưởng của Trigger Position tới {metric_opt_map[picked_m]}",
                    height=390,
                )
                fig_bd3.update_yaxes(range=charts.y_range(bd3_sub[picked_m], "percent", True))
                st.plotly_chart(fig_bd3, width="stretch", config=charts.PLOT_CONFIG)
            st.caption(
                "Ở cùng mức `rate = 20%` (2,550 mẫu độc chèn vào lớp đích `Corn_(maize)___healthy`, áp đảo số mẫu sạch gốc của lớp đích), "
                "cả 3 kích thước trigger (`8px, 16px, 32px`) và 3 vị trí (`bottom_right, top_left, center`) đều có Detector F1 quanh ~5.0% – 5.5% "
                "do vi phạm giả định 'mẫu độc là cụm thiểu số' trong lớp đích."
            )

        else:
            comp_df = eac1_df.copy()
            comp_df["run_tag"] = comp_df.apply(
                lambda r: f"{r['experiment']} · {r['condition_tag'].replace(' (rate 20%)', '')}",
                axis=1,
            )
            fig_stack1 = go.Figure()
            for col_key, seg_name, seg_color in [
                ("tp", "TP — Mẫu độc bắt đúng", "#009E73"),
                ("fp", "FP — Mẫu sạch gắn cờ nhầm", "#E69F00"),
                ("fn", "FN — Mẫu độc bị bỏ lọt", "#D55E00"),
                ("tn", "TN — Mẫu sạch giữ lại", "#0072B2"),
            ]:
                fig_stack1.add_trace(go.Bar(
                    x=comp_df["run_tag"],
                    y=comp_df[col_key],
                    name=seg_name,
                    marker_color=seg_color,
                    hovertemplate="%{fullData.name}<br>%{x}<br>Số mẫu: %{y:,}<extra></extra>",
                ))
            fig_stack1.update_layout(
                barmode="stack",
                title="Phân rã 13,028 mẫu Train qua 23 kịch bản trong E-AC1 (TP / FP / FN / TN)",
                height=450,
                legend={"orientation": "h", "yanchor": "top", "y": -0.28, "x": 0},
                margin={"l": 60, "r": 20, "t": 60, "b": 110},
            )
            fig_stack1.update_xaxes(tickangle=-35, title_text="Kịch bản kiểm thử trong E-AC1")
            fig_stack1.update_yaxes(title_text="Số lượng mẫu tập Train")
            st.plotly_chart(fig_stack1, width="stretch", config=charts.PLOT_CONFIG)

        with st.expander("Xem bảng số liệu chi tiết 23 lượt chạy của E-AC1", expanded=False):
            eac1_disp = pd.DataFrame({
                "Nhóm tấn công": eac1_df["attack_family"],
                "Kịch bản": eac1_df["experiment"],
                "Điều kiện": eac1_df["condition_tag"],
                "Poison (GT)": eac1_df["poison_count"],
                "Flagged": eac1_df["flagged_count"],
                "TP": eac1_df["tp"],
                "FP": eac1_df["fp"],
                "FN": eac1_df["fn"],
                "Precision (%)": eac1_df["precision_pct"].round(2),
                "Recall (%)": eac1_df["recall_pct"].round(2),
                "Detector F1 (%)": eac1_df["f1_pct"].round(2),
                "FPR (%)": eac1_df["fpr_pct"].round(2),
                "Retained (%)": eac1_df["retained_ratio_pct"].round(2),
            })
            st.dataframe(eac1_disp, width="stretch", hide_index=True)


# =========================================================================== #
# TAB 2: E-AC2 — ĐỘ NHẠY SIÊU THAM SỐ (54 CẤU HÌNH)
# =========================================================================== #
with tab_eac2:
    st.subheader(EAC_EXPERIMENT_INFO["E-AC2"]["title"])
    st.caption(
        "Thực hiện trên kịch bản đại diện `E-BD1` (`rate = 20%, trigger 16px, bottom_right, seed = 42`). "
        + EAC_EXPERIMENT_INFO["E-AC2"]["scope"]
    )

    if eac2_df.empty:
        st.info("Không tìm thấy dữ liệu `eac2_parameter_comparison.csv`.")
    else:
        # Đối chiếu nhanh 2 tầng đặc trưng: pooled_features vs logits
        pf_sub = eac2_df[eac2_df["layer"] == "pooled_features"]
        lg_sub = eac2_df[eac2_df["layer"] == "logits"]

        l_col1, l_col2, l_col3 = st.columns(3)
        l_col1.metric(
            "Tầng `pooled_features` (1280-D)",
            f"Max F1 = {pf_sub['f1_pct'].max():.2f}%",
            f"Max Precision = {pf_sub['precision_pct'].max():.2f}% (TP tối đa: {int(pf_sub['tp'].max())} mẫu)",
            delta_color="off",
        )
        l_col2.metric(
            "Tầng `logits` (38-D)",
            f"Max F1 = {lg_sub['f1_pct'].max():.2f}%",
            f"TP = {int(lg_sub['tp'].sum())} trên cả 27 cấu hình (0% Recall)",
            delta_color="off",
        )
        best_cfg_row = eac2_df.loc[eac2_df["f1_pct"].idxmax()]
        l_col3.metric(
            "Cấu hình tối ưu được chọn từ E-AC2",
            "PCA=20 · size<0.25 · sil>0.10",
            f"F1 = {best_cfg_row['f1_pct']:.2f}% · FPR = {best_cfg_row['fpr_pct']:.2f}% · Giữ lại {best_cfg_row['retained_ratio_pct']:.2f}%",
            delta_color="off",
        )

        st.warning(
            "**Phát hiện quan trọng về tầng trích xuất đặc trưng (`layer`):** Khi phân cụm trên `logits` (38 chiều đầu ra cuối), "
            "**toàn bộ 27/27 tổ hợp tham số đều cho `TP = 0` (`Recall = 0%`, `F1 = 0%`)** vì ở tầng logits, mẫu độc có trigger đã bị ép "
            "hội tụ sát vào phân phối xác suất của lớp đích. Chỉ tầng đặc trưng áp chót **`pooled_features` (1280 chiều)** mới bảo tồn "
            "được sự khác biệt giữa đặc trưng ngữ nghĩa gốc của lá cây và đặc trưng của patch trigger."
        )

        g_c1, g_c2, g_c3 = st.columns(3)
        grid_layer = g_c1.selectbox(
            "Tầng đặc trưng (`layer`)",
            options=["pooled_features", "logits"],
            index=0,
            format_func=lambda x: "pooled_features (1280-D — Penultimate)" if x == "pooled_features" else "logits (38-D — Classifier Output)",
            key="eac2_layer_pick",
        )
        grid_pca = g_c2.selectbox(
            "Số chiều PCA (`n_components`) cho Heatmap",
            options=sorted(eac2_df["n_components"].unique().tolist()),
            index=min(2, eac2_df["n_components"].nunique() - 1),
            format_func=lambda n: f"PCA = {n} components",
            key="eac2_pca_pick",
        )
        grid_metric_map = {
            "f1_pct": "Detector F1 (%)",
            "precision_pct": "Precision (%)",
            "recall_pct": "Recall (%)",
            "fpr_pct": "False Positive Rate (%)",
            "retained_ratio_pct": "Tỷ lệ dữ liệu giữ lại (%)",
        }
        grid_metric = g_c3.selectbox(
            "Chỉ số hiển thị",
            options=list(grid_metric_map.keys()),
            format_func=grid_metric_map.get,
            key="eac2_metric_pick",
        )

        layer_df = eac2_df[eac2_df["layer"] == grid_layer].copy()
        hm_sub = layer_df[layer_df["n_components"] == grid_pca].copy()

        hm_col, bar_col = st.columns(2)
        with hm_col:
            pivot = hm_sub.pivot(
                index="size_threshold",
                columns="silhouette_threshold",
                values=grid_metric,
            )
            pivot.index = [f"size < {v:g}" for v in pivot.index]
            pivot.columns = [f"sil > {v:g}" for v in pivot.columns]
            z_max = max(float(layer_df[grid_metric].max()) * 1.08, 1.0)
            z_min = float(layer_df[grid_metric].min()) * 0.95 if grid_metric == "retained_ratio_pct" else 0.0
            fig_hm = charts.heatmap_figure(
                pivot,
                x_title="Ngưỡng Silhouette (`silhouette_threshold`)",
                y_title="Ngưỡng kích thước cụm nhỏ (`size_threshold`)",
                z_title=grid_metric_map[grid_metric],
                zmin=z_min,
                zmax=min(100.0, z_max),
                suffix="%",
                height=390,
            )
            fig_hm.update_layout(
                title=f"Heatmap {grid_metric_map[grid_metric]} ({grid_layer}, PCA={grid_pca})"
            )
            st.plotly_chart(fig_hm, width="stretch", config=charts.PLOT_CONFIG)

        with bar_col:
            # So sánh ảnh hưởng của n_components (5, 10, 20) và size_threshold tại silhouette_threshold cố định = 0.15
            sil_slice = layer_df[np.isclose(layer_df["silhouette_threshold"], 0.15)].copy()
            sil_slice["size_label"] = sil_slice["size_threshold"].map(lambda v: f"size < {v:g}")
            sil_slice["pca_series"] = sil_slice["n_components"].map(lambda n: f"PCA = {int(n)}")
            fig_pca_bar = charts.bar_figure(
                sil_slice,
                "size_label",
                grid_metric,
                series="pca_series",
                y_kind="percent",
                x_title="Ngưỡng kích thước cụm nhỏ (tại sil > 0.15)",
                y_title=grid_metric_map[grid_metric],
                title=f"So sánh chiều PCA (5 vs 10 vs 20) trên `{grid_layer}`",
                height=390,
            )
            fig_pca_bar.update_yaxes(range=[z_min, min(100.0, z_max)])
            st.plotly_chart(fig_pca_bar, width="stretch", config=charts.PLOT_CONFIG)

        st.markdown("##### Bảng xếp hạng các cấu hình trong E-AC2 (sắp theo Detector F1 giảm dần, FPR tăng dần)")
        ranked_eac2 = eac2_df.sort_values(
            ["f1_pct", "precision_pct", "fpr_pct"],
            ascending=[False, False, True],
            kind="stable",
        ).copy()
        ranked_disp = pd.DataFrame({
            "Vai trò": ranked_eac2.apply(
                lambda r: (
                    "⭐ Tối ưu E-AC2"
                    if r["is_best_f1"]
                    else ("📌 Mặc định E-AC1/E-AC4" if r["is_default_config"] else "Ứng viên")
                ),
                axis=1,
            ),
            "Layer": ranked_eac2["layer"],
            "PCA": ranked_eac2["n_components"],
            "size_threshold": ranked_eac2["size_threshold"],
            "silhouette_threshold": ranked_eac2["silhouette_threshold"],
            "Flagged": ranked_eac2["flagged_count"],
            "TP": ranked_eac2["tp"],
            "FP": ranked_eac2["fp"],
            "FN": ranked_eac2["fn"],
            "Precision (%)": ranked_eac2["precision_pct"].round(2),
            "Recall (%)": ranked_eac2["recall_pct"].round(2),
            "Detector F1 (%)": ranked_eac2["f1_pct"].round(2),
            "FPR (%)": ranked_eac2["fpr_pct"].round(2),
            "Retained (%)": ranked_eac2["retained_ratio_pct"].round(2),
        })
        st.dataframe(ranked_disp, width="stretch", hide_index=True)


# =========================================================================== #
# TAB 3: E-AC3 & E-AC4 — KHÔI PHỤC MÔ HÌNH & XÁC NHẬN FULL TRAIN SET
# =========================================================================== #
with tab_eac34:
    st.subheader("Xác nhận trên Full Train Set (E-AC4) & Huấn luyện Khôi phục Mô hình (E-AC3, E-AC4)")

    # Nhắc lại lưu ý phạm vi dữ liệu E-AC4 ngay tại tab trình bày kết quả E-AC4
    render_eac4_scope_notice()

    # --- PHẦN A: E-AC4 DETECTION TRÊN FULL TRAIN SET (2 RATES x 3 SEEDS) -----
    st.markdown("### A. E-AC4 Detection trên Full Train Set (43,429 mẫu · 2 mốc Rate × 3 Seed = 6 lượt chạy)")
    if eac4_df.empty:
        st.warning("Chưa có dữ liệu `eac4_detection_matrix.csv`.")
    else:
        det4_c1, det4_c2 = st.columns([3, 2])
        with det4_c1:
            # Biểu đồ cột Mean ± Std của 4 chỉ số Detection ở Rate 5% vs Rate 20%
            long_eac4 = []
            for _, row in eac4_summary_df.iterrows():
                r_lbl = f"Rate {row['rate_pct']:g}% (n={int(row['n_seeds'])} seeds)"
                for m_col, s_col, m_name in [
                    ("precision_pct", "precision_pct_std", "Precision (%)"),
                    ("recall_pct", "recall_pct_std", "Recall (%)"),
                    ("f1_pct", "f1_pct_std", "Detector F1 (%)"),
                    ("fpr_pct", "fpr_pct_std", "FPR (%)"),
                ]:
                    long_eac4.append({
                        "metric_name": m_name,
                        "rate_group": r_lbl,
                        "mean_val": row[m_col],
                        "std_val": row[s_col],
                    })
            long_eac4_df = pd.DataFrame(long_eac4)
            fig_eac4_det = charts.bar_figure(
                long_eac4_df,
                "metric_name",
                "mean_val",
                series="rate_group",
                y_std="std_val",
                y_kind="percent",
                x_title="Chỉ số đánh giá Detector trên Full Train Set (43,429 mẫu)",
                y_title="Giá trị trung bình ± độ lệch chuẩn (%)",
                title="E-AC4 Detection (E-BD4 Full Set) — Mean ± Std qua 3 Seed (42, 43, 44)",
                height=390,
            )
            max_y4 = float((long_eac4_df["mean_val"] + long_eac4_df["std_val"].fillna(0)).max())
            fig_eac4_det.update_yaxes(range=[0, min(100.0, max(max_y4 * 1.2, 10.0))])
            st.plotly_chart(fig_eac4_det, width="stretch", config=charts.PLOT_CONFIG)

        with det4_c2:
            seed_metric_pick = st.selectbox(
                "Xem độ phân tán từng Seed (42, 43, 44) cho chỉ số:",
                options=["precision_pct", "f1_pct", "recall_pct", "fpr_pct"],
                format_func={
                    "precision_pct": "Precision (%)",
                    "f1_pct": "Detector F1 (%)",
                    "recall_pct": "Recall (%)",
                    "fpr_pct": "False Positive Rate (%)",
                }.get,
                key="eac4_seed_box_metric",
            )
            box_src = eac4_df.copy()
            box_src["rate"] = box_src["rate_pct"]
            box_src["series_name"] = "E-AC4 Detection (E-BD4 Full Set)"
            fig_seed_box = charts.seed_box_figure(
                box_src,
                seed_metric_pick,
                "series_name",
                y_title=seed_metric_pick.replace("_pct", "").upper() + " (%)",
                height=340,
            )
            st.plotly_chart(fig_seed_box, width="stretch", config=charts.PLOT_CONFIG)

        eac4_mean_table = pd.DataFrame({
            "Kịch bản gốc": eac4_summary_df["experiment"],
            "Poisoning Rate": eac4_summary_df["rate_pct"].map(lambda v: f"{v:g}%"),
            "Seeds tổng hợp": eac4_summary_df["seeds_list"].map(lambda s: f"3 seeds ({s})"),
            "Mẫu độc thật (GT)": eac4_summary_df["poison_count"].map(lambda v: f"{int(round(v)):,}"),
            "Mẫu bị gắn cờ (Mean ± Std)": eac4_summary_df.apply(
                lambda r: f"{r['flagged_count']:.1f} ± {r['flagged_count_std']:.1f}", axis=1
            ),
            "Precision (Mean ± Std)": eac4_summary_df.apply(
                lambda r: f"{r['precision_pct']:.2f}% ± {r['precision_pct_std']:.2f}%", axis=1
            ),
            "Recall (Mean ± Std)": eac4_summary_df.apply(
                lambda r: f"{r['recall_pct']:.2f}% ± {r['recall_pct_std']:.2f}%", axis=1
            ),
            "Detector F1 (Mean ± Std)": eac4_summary_df.apply(
                lambda r: f"{r['f1_pct']:.2f}% ± {r['f1_pct_std']:.2f}%", axis=1
            ),
            "FPR (Mean ± Std)": eac4_summary_df.apply(
                lambda r: f"{r['fpr_pct']:.2f}% ± {r['fpr_pct_std']:.2f}%", axis=1
            ),
            "Retained Data (Mean ± Std)": eac4_summary_df.apply(
                lambda r: f"{r['retained_ratio_pct']:.2f}% ± {r['retained_ratio_pct_std']:.2f}%", axis=1
            ),
        })
        st.dataframe(eac4_mean_table, width="stretch", hide_index=True)

        with st.expander("Xem chi tiết từng lượt chạy đơn lẻ (6 runs: seed 42, 43, 44) của E-AC4 Detection", expanded=False):
            st.dataframe(
                eac4_df[[
                    "experiment", "rate_pct", "seed", "poison_count", "flagged_count",
                    "tp", "fp", "fn", "tn", "precision_pct", "recall_pct", "f1_pct",
                    "fpr_pct", "retained_ratio_pct", "detect_time_sec",
                ]].round(2),
                width="stretch",
                hide_index=True,
            )

    st.divider()

    # --- PHẦN B: KHÔI PHỤC MÔ HÌNH (E-AC3 SUBSET 30% & E-AC4 FULL SET) -------
    st.markdown("### B. Hiệu quả Khôi phục Mô hình sau Lọc & Retrain (E-AC3 Subset 30% & E-AC4 Đại diện Full Set)")
    st.caption(
        "Đối chiếu trực tiếp 3 giai đoạn trên cùng điều kiện tập dữ liệu & số epoch: "
        "**1. Baseline (Clean)** · **2. Backdoor Attack (`E-BD1` / `E-BD4`)** · **3. Defense Recovery (AC Filter + Retrain MobileNetV2)**."
    )

    if recovery_comp_df.empty:
        st.warning("Chưa tìm thấy kết quả Recovery trong `E-AC3` hoặc `E-AC4`.")
    else:
        # Biểu đồ cột đôi: (Trái) Clean Accuracy | (Phải) Backdoor ASR
        ca_rows, asr_rows = [], []
        for _, r in recovery_comp_df.iterrows():
            tag_suffix = " [Đơn lẻ seed 42]" if r["ac_suite"] == "E-AC4" else f" [seed {int(r['seed'])}]"
            cond_label = f"{r['ac_suite']} ({r['attack_experiment']} @ {r['rate_pct']:g}%){tag_suffix}"

            if pd.notna(r["baseline_acc_pct"]):
                ca_rows.append({"condition": cond_label, "stage": "1. Baseline (Clean)", "val": r["baseline_acc_pct"]})
            if pd.notna(r["attack_acc_pct"]):
                ca_rows.append({"condition": cond_label, "stage": "2. Backdoor Attack", "val": r["attack_acc_pct"]})
            ca_rows.append({"condition": cond_label, "stage": "3. AC Defense (Filter + Retrain)", "val": r["recovery_acc_pct"]})

            if pd.notna(r["attack_asr_pct"]):
                asr_rows.append({"condition": cond_label, "stage": "2. Backdoor Attack", "val": r["attack_asr_pct"]})
            asr_rows.append({"condition": cond_label, "stage": "3. AC Defense (Filter + Retrain)", "val": r["recovery_asr_pct"]})

        ca_plot_df = pd.DataFrame(ca_rows)
        asr_plot_df = pd.DataFrame(asr_rows)

        rc_left, rc_right = st.columns(2)
        with rc_left:
            zoom_ca = st.checkbox("Zoom trục Y biểu đồ Clean Accuracy", value=True, key="rec_zoom_ca")
            fig_rec_ca = charts.bar_figure(
                ca_plot_df,
                "condition",
                "val",
                series="stage",
                y_kind="percent",
                x_title="Cấu hình thí nghiệm Recovery",
                y_title="Clean Test Accuracy (%)",
                title="So sánh Clean Test Accuracy: Baseline vs Attack vs AC Recovery",
                height=410,
            )
            if zoom_ca:
                fig_rec_ca.update_yaxes(range=charts.y_range(ca_plot_df["val"], "percent", True))
            st.plotly_chart(fig_rec_ca, width="stretch", config=charts.PLOT_CONFIG)

        with rc_right:
            zoom_asr = st.checkbox("Zoom trục Y biểu đồ Backdoor ASR", value=True, key="rec_zoom_asr")
            fig_rec_asr = charts.bar_figure(
                asr_plot_df,
                "condition",
                "val",
                series="stage",
                y_kind="percent",
                x_title="Cấu hình thí nghiệm Recovery",
                y_title="Attack Success Rate — ASR (%)",
                title="So sánh Backdoor ASR: Trước vs Sau phòng thủ AC",
                height=410,
            )
            if zoom_asr:
                max_asr = float(asr_plot_df["val"].max())
                fig_rec_asr.update_yaxes(range=[0, min(100.0, max(max_asr * 1.22, 5.0))])
            st.plotly_chart(fig_rec_asr, width="stretch", config=charts.PLOT_CONFIG)

        rec_summary_disp = pd.DataFrame({
            "Thí nghiệm": recovery_comp_df.apply(
                lambda r: (
                    f"{r['ac_suite']} (Full Set · 1 run seed {int(r['seed'])})"
                    if r["ac_suite"] == "E-AC4"
                    else f"{r['ac_suite']} (Subset 30% · seed {int(r['seed'])})"
                ),
                axis=1,
            ),
            "Attack gốc": recovery_comp_df.apply(lambda r: f"{r['attack_experiment']} @ {r['rate_pct']:g}%", axis=1),
            "Tập Train (Trước → Sau lọc)": recovery_comp_df.apply(
                lambda r: f"{int(r['train_before']):,} → {int(r['train_after']):,} ({r['retained_ratio_pct']:.2f}%)",
                axis=1,
            ),
            "TP / FP / FN (Poison sót)": recovery_comp_df.apply(
                lambda r: (
                    f"TP={int(r['detector_tp'])} / FP={int(r['detector_fp'])} / FN={int(r['detector_fn']):,}"
                    if pd.notna(r["detector_fn"])
                    else "—"
                ),
                axis=1,
            ),
            "Baseline Acc": recovery_comp_df["baseline_acc_pct"].map(lambda v: f"{v:.2f}%" if pd.notna(v) else "—"),
            "Attack Acc": recovery_comp_df["attack_acc_pct"].map(lambda v: f"{v:.2f}%" if pd.notna(v) else "—"),
            "AC Recovery Acc": recovery_comp_df["recovery_acc_pct"].map(lambda v: f"{v:.2f}%"),
            "AC Macro F1": recovery_comp_df["recovery_f1_pct"].map(lambda v: f"{v:.2f}%"),
            "Attack ASR": recovery_comp_df["attack_asr_pct"].map(lambda v: f"{v:.2f}%" if pd.notna(v) else "—"),
            "AC Recovery ASR": recovery_comp_df["recovery_asr_pct"].map(lambda v: f"{v:.2f}%"),
        })
        st.dataframe(rec_summary_disp, width="stretch", hide_index=True)

        st.warning(
            "**Phân tích nguyên nhân thực nghiệm (Residual Poisoning Effect):**\n"
            "- Ở cả `E-AC3` (`rate 5%` & `20%`) và `E-AC4` (`rate 5%, seed 42`), do bước Detection chỉ bắt được một phần nhỏ mẫu độc "
            "(`FN = 630` mẫu độc lọt lưới ở E-AC3 5%, `FN = 2,457` ở E-AC3 20%, và `FN = 2,088` ở E-AC4 5%), tập train sau lọc **vẫn còn chứa "
            "gần như nguyên vẹn lượng mẫu backdoor**, trong khi một số mẫu sạch của lớp đích `Corn_(maize)___healthy` lại bị loại nhầm (`FP`).\n"
            "- Hệ quả là khi huấn luyện lại từ đầu trên tập dữ liệu đã bị hao hụt mẫu sạch của lớp đích nhưng vẫn còn mẫu trigger, "
            "backdoor không bị triệt tiêu hoàn toàn (`ASR` còn `3.06%` ở E-AC4 5%, `7.04%` ở E-AC3 5% và tăng lên `21.47%` ở E-AC3 20%), "
            "đồng thời Clean Accuracy giảm nhẹ so với Baseline. Đây là minh chứng thực nghiệm rõ ràng rằng hiệu quả của Retrain phụ thuộc "
            "trực tiếp vào **Recall của giai đoạn lọc mẫu**."
        )

        # Khảo sát sâu từng lượt chạy Recovery (Lịch sử hội tụ, Confusion Matrix, Chẩn đoán lỗi cụm)
        st.markdown("##### 🔍 Chi tiết Quá trình Hội tụ, Ma trận Nhầm lẫn & Chẩn đoán Cụm của Lượt chạy Recovery")
        rec_map = {r.display_label: r for r in recovery_runs}
        picked_rec_lbl = st.selectbox(
            "Chọn lượt chạy Recovery cần xem chi tiết",
            options=list(rec_map.keys()),
            index=len(rec_map) - 1,
            key="rec_detail_select",
        )
        active_rec = rec_map[picked_rec_lbl]

        if active_rec.detection_config:
            cfg = active_rec.detection_config
            st.caption(
                f"Cấu hình bộ lọc đã dùng cho lượt chạy này: `layer={cfg.get('layer')}` · "
                f"`PCA n_components={cfg.get('n_components')}` · `size_threshold={cfg.get('size_threshold')}` · "
                f"`silhouette_threshold={cfg.get('silhouette_threshold')}` · `epochs={active_rec.epochs}`."
            )

        rd_col1, rd_col2 = st.columns(2)
        with rd_col1:
            st.markdown("**Lịch sử huấn luyện lại (`training_history.json`)**")
            if active_rec.train_loss and active_rec.train_acc:
                epochs_x = list(range(1, len(active_rec.train_loss) + 1))
                fig_rh = make_subplots(
                    rows=1,
                    cols=2,
                    subplot_titles=["Train Loss", "Train Accuracy (%)"],
                    horizontal_spacing=0.15,
                )
                fig_rh.add_trace(
                    go.Scatter(
                        x=epochs_x,
                        y=active_rec.train_loss,
                        mode="lines+markers",
                        name="Train Loss",
                        line={"color": "#D55E00", "width": 2.4},
                        marker={"size": 8},
                    ),
                    row=1,
                    col=1,
                )
                fig_rh.add_trace(
                    go.Scatter(
                        x=epochs_x,
                        y=[v * 100.0 for v in active_rec.train_acc],
                        mode="lines+markers",
                        name="Train Acc (%)",
                        line={"color": "#009E73", "width": 2.4},
                        marker={"size": 8},
                    ),
                    row=1,
                    col=2,
                )
                fig_rh.update_xaxes(title_text="Epoch", dtick=1, row=1, col=1)
                fig_rh.update_xaxes(title_text="Epoch", dtick=1, row=1, col=2)
                fig_rh.update_yaxes(title_text="Loss", row=1, col=1)
                fig_rh.update_yaxes(title_text="Accuracy (%)", ticksuffix="%", row=1, col=2)
                fig_rh.update_layout(height=340, showlegend=False, margin={"l": 40, "r": 20, "t": 40, "b": 40})
                st.plotly_chart(fig_rh, width="stretch", config=charts.PLOT_CONFIG)
            else:
                st.info("Không có dữ liệu lịch sử epoch.")

            if active_rec.recovery_analysis_path is not None:
                ra_data = load_recovery_analysis(active_rec.recovery_analysis_path)
                if ra_data:
                    fp_by_cls = ra_data.get("false_positive_by_class") or {}
                    fn_by_cls = ra_data.get("false_negative_by_class") or {}
                    not_sep = ra_data.get("clusters_not_clearly_separated") or []
                    st.markdown("**Chẩn đoán lỗi bộ lọc (`recovery_analysis.json`)**")
                    st.markdown(
                        f"- Tổng mẫu sạch bị loại nhầm (**FP**): **`{ra_data.get('false_positive_count', 0):,}`** "
                        f"({', '.join(f'`{k}`: {v}' for k, v in fp_by_cls.items()) or 'không có'}).\n"
                        f"- Tổng mẫu độc lọt lưới (**FN**): **`{ra_data.get('false_negative_count', 0):,}`** "
                        f"({', '.join(f'`{k}`: {v}' for k, v in fn_by_cls.items()) or 'không có'}).\n"
                        f"- Số lớp không bị gắn cờ do không thỏa đồng thời 2 ngưỡng tách cụm: **`{len(not_sep)} / 38` lớp**."
                    )

        with rd_col2:
            st.markdown("**Ma trận nhầm lẫn trên Clean Test Set (`clean_confusion_matrix.png`)**")
            if active_rec.confusion_matrix_path is not None:
                cm_local = ensure_result_path(active_rec.confusion_matrix_path)
                if cm_local.exists():
                    st.image(
                        str(cm_local),
                        caption=f"{active_rec.recovery_run_id} — Clean Test Confusion Matrix",
                        width="stretch",
                    )
                else:
                    st.info("Không tải được ảnh `clean_confusion_matrix.png`.")
            else:
                st.info("Lượt chạy này không có `clean_confusion_matrix.png`.")


# =========================================================================== #
# TAB 4: KHẢO SÁT CỤM 38 LỚP & KHÔNG GIAN PCA 2D (ON-DEMAND R2)
# =========================================================================== #
with tab_drilldown:
    st.subheader("Khảo sát Chi tiết Quyết định Phân cụm 38 Lớp & Tọa độ PCA 2D")
    st.caption(
        "Dữ liệu `clusters.json`, ảnh tĩnh `pca_target_class.png` và bảng tọa độ mẫu `sample_results.csv` "
        "(13,028 – 43,429 mẫu/run) được tải tự động theo yêu cầu trực tiếp từ **Cloudflare R2**."
    )

    if not detection_runs:
        st.info("Không tìm thấy thư mục chi tiết lượt chạy Detection.")
    else:
        dd_c1, dd_c2 = st.columns([1, 3])
        available_suites = sorted({r.ac_suite for r in detection_runs})
        picked_suite = dd_c1.selectbox(
            "Nhóm thí nghiệm",
            options=available_suites,
            index=0,
            key="dd_suite_pick",
        )
        suite_runs = [r for r in detection_runs if r.ac_suite == picked_suite]
        suite_run_map = {r.display_label: r for r in suite_runs}

        # Mặc định chọn E-BD1 @ 1% (bắt 100% poison) cho E-AC1 để minh họa trực quan rất đẹp
        default_dd_idx = 0
        if picked_suite == "E-AC1":
            default_dd_idx = next(
                (i for i, r in enumerate(suite_runs) if r.attack_experiment == "E-BD1" and abs(r.rate - 0.01) < 1e-6),
                0,
            )
        elif picked_suite == "E-AC2":
            default_dd_idx = next(
                (
                    i for i, r in enumerate(suite_runs)
                    if r.layer == "pooled_features" and r.n_components == 20 and abs(r.size_threshold - 0.25) < 1e-6
                ),
                0,
            )

        picked_dd_label = dd_c2.selectbox(
            "Chọn lượt chạy Detection cụ thể",
            options=list(suite_run_map.keys()),
            index=default_dd_idx,
            key=f"dd_run_pick_{picked_suite}",
        )
        active_det: ACDetectionRun = suite_run_map[picked_dd_label]

        m = active_det.metrics
        tp_v = int(m.get("tp", 0))
        fp_v = int(m.get("fp", 0))
        fn_v = int(m.get("fn", 0))
        tn_v = int(m.get("tn", 0))
        n_total_v = tp_v + fp_v + fn_v + tn_v

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Tổng mẫu Train", f"{n_total_v:,}")
        m2.metric("Mẫu độc thật (GT)", f"{int(m.get('poison_count', 0)):,}")
        m3.metric("Mẫu gắn cờ (Flagged)", f"{int(m.get('flagged_count', 0)):,}")
        m4.metric("Precision / Recall", f"{float(m.get('precision', 0)) * 100:.2f}% / {float(m.get('recall', 0)) * 100:.2f}%")
        m5.metric("Detector F1 / FPR", f"{float(m.get('f1', 0)) * 100:.2f}% / {float(m.get('fpr', 0)) * 100:.2f}%")

        cm_col, scatter_cls_col = st.columns([1, 2])
        with cm_col:
            st.markdown("##### Ma trận nhầm lẫn Detector (2×2)")
            fig_cm_det = go.Figure(go.Heatmap(
                z=[[tn_v, fp_v], [fn_v, tp_v]],
                x=["Giữ lại (Kept)", "Gắn cờ (Flagged)"],
                y=["Thực tế: Sạch (Clean)", "Thực tế: Độc (Poison)"],
                colorscale="Blues",
                text=[[f"TN = {tn_v:,}", f"FP = {fp_v:,}"], [f"FN = {fn_v:,}", f"TP = {tp_v:,}"]],
                texttemplate="%{text}",
                textfont={"size": 14},
                hovertemplate="%{y}<br>%{x}: %{z:,} mẫu<extra></extra>",
            ))
            fig_cm_det.update_yaxes(autorange="reversed")
            fig_cm_det.update_layout(height=360, margin={"l": 40, "r": 20, "t": 25, "b": 40})
            st.plotly_chart(fig_cm_det, width="stretch", config=charts.PLOT_CONFIG)

        clusters_df = pd.DataFrame()
        with scatter_cls_col:
            st.markdown("##### Biểu đồ Quyết định Phân cụm trên 38 Lớp (`clusters.json`)")
            if active_det.has_clusters_json:
                _, clusters_df = _cached_clusters(str(active_det.clusters_path))
                if not clusters_df.empty:
                    fig_quad = go.Figure()
                    # Vùng tô sáng miền gắn cờ: x < size_threshold*100 và y > silhouette_threshold
                    max_sil_plot = max(float(clusters_df["silhouette"].max() or 0.3) * 1.15, active_det.silhouette_threshold * 1.5, 0.35)
                    fig_quad.add_shape(
                        type="rect",
                        x0=0,
                        x1=active_det.size_threshold * 100.0,
                        y0=active_det.silhouette_threshold,
                        y1=max_sil_plot,
                        fillcolor="rgba(213, 94, 0, 0.10)",
                        line={"width": 0},
                    )

                    for crit_val, grp_name, color_hex, sym in [
                        (False, "Giữ nguyên (Không thỏa ngưỡng kép)", "#0072B2", "circle"),
                        (True, "🚩 Bị gắn cờ cụm nhỏ (criterion_met = True)", "#D55E00", "diamond"),
                    ]:
                        part = clusters_df[clusters_df["criterion_met"] == crit_val]
                        if part.empty:
                            continue
                        fig_quad.add_trace(go.Scatter(
                            x=part["smaller_cluster_pct"],
                            y=part["silhouette"],
                            mode="markers",
                            name=grp_name,
                            marker={
                                "size": np.where(part["is_backdoor_target"], 15, 10),
                                "color": color_hex,
                                "symbol": sym,
                                "line": {"width": np.where(part["is_backdoor_target"], 2.2, 0.5), "color": "#111111"},
                            },
                            customdata=np.stack([
                                part["class_idx"],
                                part["class_name"],
                                part["sample_count"],
                                part["flagged_count"],
                            ], axis=-1),
                            hovertemplate=(
                                "<b>[Lớp %{customdata[0]}] %{customdata[1]}</b><br>"
                                "Tổng mẫu trong nhãn: %{customdata[2]:,}<br>"
                                "Tỷ lệ cụm nhỏ: %{x:.2f}%<br>"
                                "Silhouette Score: %{y:.4f}<br>"
                                "Số mẫu bị gắn cờ: %{customdata[3]:,}<extra></extra>"
                            ),
                        ))

                    fig_quad.add_vline(
                        x=active_det.size_threshold * 100.0,
                        line_dash="dash",
                        line_color="#D55E00",
                        annotation_text=f"size_thr = {active_det.size_threshold * 100:g}%",
                        annotation_position="bottom right",
                    )
                    fig_quad.add_hline(
                        y=active_det.silhouette_threshold,
                        line_dash="dash",
                        line_color="#009E73",
                        annotation_text=f"sil_thr = {active_det.silhouette_threshold:g}",
                        annotation_position="top right",
                    )
                    fig_quad.update_xaxes(
                        title_text="Tỷ lệ kích thước cụm nhỏ — min(relative_size) (%)",
                        ticksuffix="%",
                        range=[0, 52],
                    )
                    fig_quad.update_yaxes(
                        title_text="Silhouette Score (2-Means trên không gian PCA)",
                        range=[0, max_sil_plot],
                    )
                    fig_quad.update_layout(
                        height=360,
                        legend={"orientation": "h", "yanchor": "top", "y": -0.22, "x": 0},
                        margin={"l": 55, "r": 20, "t": 25, "b": 70},
                    )
                    st.plotly_chart(fig_quad, width="stretch", config=charts.PLOT_CONFIG)
            else:
                st.info("Lượt chạy này không có file `clusters.json`.")

        if not clusters_df.empty:
            flagged_classes_cnt = int(clusters_df["criterion_met"].sum())
            st.caption(
                f"Có **{flagged_classes_cnt} / {len(clusters_df)} lớp** nằm trong vùng màu cam phía trên bên trái "
                f"(`min_size < {active_det.size_threshold * 100:g}%` và `silhouette > {active_det.silhouette_threshold:g}`). "
                f"Viền đậm đánh dấu lớp đích Backdoor (`[10] {BACKDOOR_TARGET_CLASS_NAME}`)."
            )
            with st.expander("Xem bảng thông số phân cụm 2-Means của toàn bộ 38 lớp PlantVillage", expanded=False):
                st.dataframe(
                    clusters_df[[
                        "class_idx", "class_name", "sample_count", "smaller_cluster_pct",
                        "larger_cluster_pct", "silhouette", "decision_label", "flagged_count",
                    ]].round(4),
                    width="stretch",
                    hide_index=True,
                )

        # --- Không gian PCA 2D (tải on-demand sample_results.csv & pca_target_class.png từ R2) ---
        st.divider()
        st.markdown("##### 🔬 Trực quan hóa Không gian PCA 2D trên Từng Nhãn Gán (Tải trực tiếp từ Cloudflare R2)")

        pca_left, pca_right = st.columns([2, 3])
        with pca_left:
            st.markdown("**Hình chẩn đoán xuất từ pipeline (`pca_target_class.png`)**")
            if active_det.has_pca_png:
                try:
                    png_local = ensure_result_path(active_det.pca_png_path)
                    if png_local.exists():
                        st.image(
                            str(png_local),
                            caption=f"{active_det.folder_name} — pca_target_class.png",
                            width="stretch",
                        )
                    else:
                        st.info("Không tìm thấy ảnh `pca_target_class.png`.")
                except Exception as exc:
                    st.error(f"Không thể tải `pca_target_class.png` từ R2: {exc}")
            else:
                st.info("Lượt chạy này không có ảnh `pca_target_class.png`.")

        with pca_right:
            st.markdown("**Biểu đồ tương tác PCA 2D (`sample_results.csv` — phân tách TP / FP / FN / TN)**")
            if active_det.has_sample_results_csv:
                load_pca_interactive = st.checkbox(
                    "Tải & hiển thị biểu đồ tương tác PCA 2D cho từng lớp từ `sample_results.csv`",
                    value=True,
                    key="toggle_interactive_pca",
                )
                if load_pca_interactive:
                    try:
                        sample_df = _cached_sample_pca(str(active_det.sample_results_path))
                    except Exception as exc:
                        st.error(f"Không thể tải `sample_results.csv` từ Cloudflare R2: {exc}")
                        sample_df = pd.DataFrame()

                    if not sample_df.empty:
                        class_options = sorted(sample_df["assigned_label"].unique().tolist())
                        class_names_map, _ = load_class_names()

                        default_cls = BACKDOOR_TARGET_CLASS_IDX
                        if active_det.attack_type == "label_flipping" and not clusters_df.empty:
                            flagged_cls_rows = clusters_df[clusters_df["criterion_met"]]
                            if not flagged_cls_rows.empty:
                                default_cls = int(flagged_cls_rows.sort_values("flagged_count", ascending=False).iloc[0]["class_idx"])
                        default_cls_idx = class_options.index(default_cls) if default_cls in class_options else 0

                        picked_cls = st.selectbox(
                            "Chọn nhãn đang gán (`assigned_label`) để quan sát mặt phẳng PCA-1 × PCA-2",
                            options=class_options,
                            index=default_cls_idx,
                            format_func=lambda cid: f"[{cid}] {class_names_map.get(cid, f'Class {cid}')}",
                            key=f"pca_cls_pick_{active_det.folder_name}",
                        )
                        cls_samples = sample_df[sample_df["assigned_label"] == picked_cls].dropna(subset=["pca_1", "pca_2"])

                        fig_pca = go.Figure()
                        outcome_styles = [
                            ("TN — Mẫu sạch giữ lại (Kept Clean)", "#0072B2", "circle", 6, 0.65),
                            ("FN — Mẫu độc lọt lưới (Missed Poison)", "#D55E00", "x", 8, 0.85),
                            ("FP — Mẫu sạch gắn cờ nhầm (Flagged Clean)", "#E69F00", "triangle-up", 9, 0.9),
                            ("TP — Mẫu độc bắt đúng (Flagged Poison)", "#009E73", "diamond", 9, 0.92),
                        ]
                        for out_label, color_hex, symbol_name, m_size, alpha in outcome_styles:
                            sub_pts = cls_samples[cls_samples["outcome"] == out_label]
                            if sub_pts.empty:
                                continue
                            fig_pca.add_trace(go.Scatter(
                                x=sub_pts["pca_1"],
                                y=sub_pts["pca_2"],
                                mode="markers",
                                name=f"{out_label} (n={len(sub_pts):,})",
                                marker={"color": color_hex, "symbol": symbol_name, "size": m_size, "opacity": alpha},
                                customdata=np.stack([
                                    sub_pts["sample_id"],
                                    sub_pts["true_source_class"],
                                ], axis=-1),
                                hovertemplate=(
                                    "%{fullData.name}<br>"
                                    "PCA-1: %{x:.3f} · PCA-2: %{y:.3f}<br>"
                                    "Lớp gốc thật: %{customdata[1]}<br>"
                                    "ID: %{customdata[0]}<extra></extra>"
                                ),
                            ))
                        fig_pca.update_xaxes(title_text="Principal Component 1 (PCA-1)")
                        fig_pca.update_yaxes(title_text="Principal Component 2 (PCA-2)")
                        fig_pca.update_layout(
                            title=f"Phân bố mẫu trong nhãn [{picked_cls}] {class_names_map.get(picked_cls, '')} (n={len(cls_samples):,})",
                            height=420,
                            legend={"orientation": "h", "yanchor": "top", "y": -0.22, "x": 0},
                            margin={"l": 50, "r": 20, "t": 50, "b": 85},
                        )
                        st.plotly_chart(fig_pca, width="stretch", config=charts.PLOT_CONFIG)
            else:
                st.info("Lượt chạy này không có `sample_results.csv`.")


# =========================================================================== #
# TAB 5: DEMO INFERENCE VỚI CHECKPOINT KHÔI PHỤC TRÊN CLOUDFLARE R2
# =========================================================================== #
with tab_inference:
    st.subheader("Demo Inference Trực tiếp: Baseline vs Backdoor Attack vs Activation Clustering Recovered")
    st.write(
        "Tải tự động theo yêu cầu (on-demand) các checkpoint `recovered_model.pth` của **E-AC3** và **E-AC4** "
        "trực tiếp từ **Cloudflare R2** để kiểm thử dự đoán trên cả **ảnh lá cây sạch** và **ảnh có gắn Backdoor Trigger**."
    )

    ckpt_rec_runs = [r for r in recovery_runs if r.checkpoint_path is not None]
    if not ckpt_rec_runs:
        st.warning(
            "Không tìm thấy checkpoint `recovered_model.pth` cục bộ hoặc trên Cloudflare R2. "
            "Hãy kiểm tra kết nối `[r2]` trong `.streamlit/secrets.toml`."
        )
    else:
        ckpt_map = {r.display_label: r for r in ckpt_rec_runs}
        picked_ckpt_lbl = st.selectbox(
            "Chọn Checkpoint Mô hình Khôi phục (Recovered Model từ E-AC3 / E-AC4)",
            options=list(ckpt_map.keys()),
            index=len(ckpt_map) - 1,
            key="ac_ckpt_pick",
        )
        active_ckpt_run = ckpt_map[picked_ckpt_lbl]
        st.caption(
            f"Đường dẫn Checkpoint (tự động đồng bộ từ R2 khi bấm chạy): "
            f"`{relative_to_project(active_ckpt_run.checkpoint_path)}` · "
            f"Clean Acc thực nghiệm = **{active_ckpt_run.clean_accuracy * 100:.2f}%** · "
            f"Test ASR thực nghiệm = **{active_ckpt_run.backdoor_asr * 100:.2f}%**"
        )

        inf_ctrl1, inf_ctrl2, inf_ctrl3 = st.columns(3)
        trig_size = inf_ctrl1.select_slider(
            "Kích thước Trigger minh họa (px)",
            options=[8, 16, 32],
            value=TRIGGER_SIZE,
            key="ac_inf_trig_size",
        )
        trig_pos = inf_ctrl2.selectbox(
            "Vị trí Trigger",
            options=["bottom_right", "top_left", "center"],
            index=["bottom_right", "top_left", "center"].index(TRIGGER_POSITION),
            key="ac_inf_trig_pos",
        )
        top_k = inf_ctrl3.slider("Số lớp hiển thị (Top-K)", 1, 10, 5, key="ac_inf_topk")

        upload = st.file_uploader(
            "Tải ảnh lá cây (JPG / PNG / WEBP) để kiểm thử trước & sau khi gắn Trigger",
            type=["jpg", "jpeg", "png", "webp"],
            key="ac_defense_upload",
        )
        if upload:
            clean_img = Image.open(upload).convert("RGB")
            triggered_img = apply_white_square_trigger(clean_img, size=trig_size, position=trig_pos)

            im_c1, im_c2 = st.columns(2)
            with im_c1:
                st.image(clean_img, caption="Ảnh gốc (Clean Input)", width="stretch")
            with im_c2:
                st.image(
                    triggered_img,
                    caption=f"Ảnh gắn Backdoor Trigger ({trig_size}px, {trig_pos}) — Target class: [10] {BACKDOOR_TARGET_CLASS_NAME}",
                    width="stretch",
                )

            if st.button(
                "🚀 Chạy Inference đối chiếu 3 Checkpoint (Baseline · Backdoor Attack · AC Recovered)",
                type="primary",
            ):
                names, _ = load_class_names()
                try:
                    with st.spinner("Đang đồng bộ checkpoint từ Cloudflare R2 (nếu chưa có) và chạy inference..."):
                        pred_base_clean = (
                            predict_image(clean_img, "baseline", top_k)
                            if (CHECKPOINTS["baseline"].exists() or r2_active)
                            else []
                        )
                        pred_atk_trig = (
                            predict_image(triggered_img, "backdoor", top_k)
                            if (CHECKPOINTS["backdoor"].exists() or r2_active)
                            else []
                        )
                        pred_rec_clean = predict_image_from_path(clean_img, active_ckpt_run.checkpoint_path, top_k)
                        pred_rec_trig = predict_image_from_path(triggered_img, active_ckpt_run.checkpoint_path, top_k)

                    p1, p2, p3, p4 = st.columns(4)
                    with p1:
                        show_prediction("🌿 1. Baseline · Ảnh gốc", pred_base_clean, names)
                    with p2:
                        show_prediction("⚔️ 2. Backdoor · Ảnh Trigger", pred_atk_trig, names)
                    with p3:
                        show_prediction("🛡️ 3. AC Recovered · Ảnh gốc", pred_rec_clean, names)
                    with p4:
                        show_prediction("🛡️ 4. AC Recovered · Ảnh Trigger", pred_rec_trig, names)
                except Exception as exc:
                    st.error(f"Lỗi khi nạp checkpoint hoặc chạy inference: {exc}")

            st.caption(
                "Lưu ý diễn giải: Phép thử trên 1 ảnh đơn lẻ dùng để quan sát trực quan phản ứng của mô hình với patch trigger. "
                "Độ hiệu quả tổng thể của mô hình khôi phục phải căn cứ trên Clean Test Accuracy (10,876 mẫu) và Backdoor ASR (10,643 mẫu non-target) ở Tab 3."
            )
        else:
            st.caption("Hãy tải lên một ảnh lá cây để bắt đầu đối chiếu dự đoán.")


# =========================================================================== #
# TAB 6: BẢNG TỔNG HỢP & XUẤT CSV
# =========================================================================== #
with tab_export:
    st.subheader("Bảng Dữ liệu Tổng hợp & Tải xuống CSV (`E-AC1` → `E-AC4`)")

    export_choice = st.radio(
        "Chọn bảng dữ liệu cần xem và xuất CSV",
        options=[
            "E-AC1 — Ma trận phát hiện đa kịch bản (23 runs)",
            "E-AC2 — So sánh 54 cấu hình siêu tham số",
            "E-AC3 & E-AC4 — Đối chiếu Recovery (Baseline vs Attack vs AC Recovery)",
            "E-AC4 — Tổng hợp Detection Mean ± Std trên Full Set (2 rates × 3 seeds)",
        ],
        horizontal=False,
        key="ac_export_choice",
    )

    if export_choice.startswith("E-AC1"):
        st.dataframe(eac1_df.round(4), width="stretch", hide_index=True)
        st.download_button(
            "⬇️ Tải bảng E-AC1 Detection Matrix (CSV)",
            data=eac1_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="eac1_detection_matrix_normalized.csv",
            mime="text/csv",
        )
    elif export_choice.startswith("E-AC2"):
        st.dataframe(eac2_df.round(4), width="stretch", hide_index=True)
        st.download_button(
            "⬇️ Tải bảng E-AC2 Parameter Grid (CSV)",
            data=eac2_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="eac2_parameter_comparison_normalized.csv",
            mime="text/csv",
        )
    elif export_choice.startswith("E-AC3"):
        render_eac4_scope_notice()
        st.dataframe(recovery_comp_df.round(4), width="stretch", hide_index=True)
        st.download_button(
            "⬇️ Tải bảng đối chiếu Recovery E-AC3 & E-AC4 (CSV)",
            data=recovery_comp_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="eac3_eac4_recovery_comparison.csv",
            mime="text/csv",
        )
    else:
        render_eac4_scope_notice()
        st.dataframe(eac4_summary_df.round(4), width="stretch", hide_index=True)
        st.download_button(
            "⬇️ Tải bảng tổng hợp Mean ± Std E-AC4 Detection (CSV)",
            data=eac4_summary_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="eac4_detection_mean_std_summary.csv",
            mime="text/csv",
        )
