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
from demo.analysis.loss_based_filtering import (
    ELF_SCENARIO_INFO,
    LBFRunRecord,
    binary_pr_curve_and_ap,
    binary_roc_curve_and_auc,
    build_summary_dataframe,
    compute_per_class_detection,
    discover_lbf_runs,
    discover_static_summary_figures,
    downsample_curve,
    find_lbf_roots,
    format_defense_exp_label,
    get_elf_scenario_info,
    load_detection_scores,
    relative_to_project,
    simulate_threshold_metrics,
)
from demo.components import (
    render_elf_naming_notice,
    render_run_context_badges,
    show_prediction,
)
from demo.config import CHECKPOINTS, PROJECT_ROOT
from demo.core.cloud_storage import ensure_cloud_data_or_stop, is_r2_configured
from demo.core.inference import predict_image, predict_image_from_path
from demo.core.labels import load_class_names

ensure_cloud_data_or_stop()


st.title("🛡️ Defense — Loss-based Filtering Pipeline")
st.write(
    "Giao diện demo & phân tích kết quả phòng thủ **Loss-based Filtering** (gồm **Giai đoạn 2.1: Phát hiện mẫu nghi nhiễm độc** "
    "trên tập train và **Giai đoạn 2.2: Loại bỏ mẫu gắn cờ & Huấn luyện khôi phục mô hình mới**) "
    "từ thư mục `results/defenses/loss-based_filtering`."
)

# --------------------------------------------------------------------------- #
# Khối cảnh báo & bảng đối chiếu quy ước tên E-LF* (Attack vs Defense)
# --------------------------------------------------------------------------- #
render_elf_naming_notice(context="defense", expanded=True)

with st.expander("Phương pháp luận của pipeline trong thư mục `loss-based_filtering`", expanded=False):
    st.markdown(
        "- **Giai đoạn 2.1 — Detection (không cần tập test, không huấn luyện lại ở bước chấm điểm):** "
        "Nạp checkpoint mô hình đã bị tấn công Label Flipping (`E-LF1 / E-LF2 / E-LF3`) để trích xuất "
        "vector đặc trưng tầng áp chót (penultimate features) và phân phối xác suất dự đoán trên tập train.\n"
        "- **Hai điểm số bất thường được lưu song song trong `detection_scores.csv`:**\n"
        "  1. **`score_loss`** $= 1 - p(y_{\\text{obs}} \\mid x)$: điểm bất thường dựa trên độ tự tin / hàm mất mát đối với nhãn đang gán.\n"
        "  2. **`score_knn`**: tỷ lệ bất đồng nhãn trong $k=10$ láng giềng gần nhất theo cosine similarity trên không gian đặc trưng "
        "(được cấu hình làm `method = 'knn'` chính với ngưỡng gắn cờ `score > 0.5` để xuất `flagged_ids.json`).\n"
        "- **Giai đoạn 2.2 — Recovery:** Loại toàn bộ `flagged_ids.json` khỏi tập train, khởi tạo **MobileNetV2 mới** "
        "với cùng siêu tham số và đánh giá lại trên **Clean Test Set (10,876 mẫu)** đối chiếu cùng **Baseline**, **Attack** và **Oracle**."
    )


# --------------------------------------------------------------------------- #
# Nạp dữ liệu có cache
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def _cached_scores(path_str: str, mtime: float) -> pd.DataFrame:
    return load_detection_scores(Path(path_str))


@st.cache_data(show_spinner=False)
def _cached_csv(path_str: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(Path(path_str))


lbf_roots = find_lbf_roots()
runs: list[LBFRunRecord] = discover_lbf_runs()

if not runs:
    st.warning(
        "Chưa tìm thấy kết quả trong `results/defenses/loss-based_filtering`. "
        "Hãy kiểm tra `LOSS_BASED_FILTERING_DIR` hoặc `RESULTS_ROOTS` trong `demo/config.py`."
    )
    st.stop()

st.caption(
    "Nguồn dữ liệu đang nạp: "
    + ", ".join(f"`{relative_to_project(r)}`" for r in lbf_roots)
)

# --------------------------------------------------------------------------- #
# Bộ lọc kịch bản & chế độ đối chiếu số liệu
# --------------------------------------------------------------------------- #
has_any_swap = any(r.has_summary_csv_control_swap for r in runs)
ctrl_col1, ctrl_col2 = st.columns([3, 2])

available_exps = sorted({r.exp for r in runs})
selected_exps = ctrl_col1.multiselect(
    "Lọc theo kịch bản phòng thủ (nhãn đã khử nhập nhằng E-LF*)",
    options=available_exps,
    default=available_exps,
    format_func=lambda code: f"{format_defense_exp_label(code, 'short')}  [mã thư mục gốc: {code}]",
)

use_verified_baseline = True
if has_any_swap:
    use_verified_baseline = ctrl_col2.checkbox(
        "Chuẩn hóa Baseline/Attack của E-LF1 từ recovery_summary.csv",
        value=True,
        help=(
            "Trong file tổng hợp summary_all.csv, dòng E-LF1 gán nhầm cột kiểm chứng KC-A (88.77% - train nhãn bị lật) "
            "vào baseline_acc và KC-B (93.12% - train nhãn gốc) vào attack_acc. Bật tùy chọn này để dùng đúng "
            "Baseline (93.09%) và Attack (88.82%) từ E-LF1/rate_0.10/seed_42/recovery_summary.csv."
        ),
    )

if not selected_exps:
    st.info("Hãy chọn ít nhất một kịch bản ở bộ lọc phía trên để xem kết quả.")
    st.stop()

filtered_runs = [r for r in runs if r.exp in selected_exps]
summary_df = build_summary_dataframe(
    filtered_runs,
    use_verified_recovery_summary=use_verified_baseline,
)

# --------------------------------------------------------------------------- #
# Thẻ chỉ số tổng quan (KPIs)
# --------------------------------------------------------------------------- #
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric(
    "Số lượt chạy phòng thủ",
    f"{len(summary_df)} runs",
    f"{len(selected_exps)} nhóm kịch bản E-LF*",
    delta_color="off",
)

if summary_df["recall"].notna().any():
    best_rec_row = summary_df.loc[summary_df["recall"].idxmax()]
    kpi2.metric(
        "Detector Recall cao nhất",
        f"{best_rec_row['recall'] * 100:.2f}%",
        f"{best_rec_row['exp_raw']} @ rate {best_rec_row['rate_pct']:g}%",
        delta_color="off",
    )

if summary_df["roc_auc"].notna().any():
    best_auc_row = summary_df.loc[summary_df["roc_auc"].idxmax()]
    kpi3.metric(
        "ROC-AUC cao nhất",
        f"{best_auc_row['roc_auc'] * 100:.2f}%",
        f"{best_auc_row['exp_raw']} @ rate {best_auc_row['rate_pct']:g}%",
        delta_color="off",
    )

valid_gains = summary_df.dropna(subset=["acc_gain_vs_attack"])
if not valid_gains.empty:
    best_gain_row = valid_gains.loc[valid_gains["acc_gain_vs_attack"].idxmax()]
    gain_pp = best_gain_row["acc_gain_vs_attack"] * 100
    kpi4.metric(
        "Mức phục hồi Clean Acc tốt nhất",
        f"{best_gain_row['defense_acc'] * 100:.2f}%",
        f"{gain_pp:+.2f} điểm % so với Attack ({best_gain_row['exp_raw']} @ {best_gain_row['rate_pct']:g}%)",
    )

st.divider()

# --------------------------------------------------------------------------- #
# 5 Tab chức năng chính
# --------------------------------------------------------------------------- #
tab_recovery, tab_detection, tab_drilldown, tab_inference, tab_data = st.tabs([
    "1. Khôi phục Mô hình (Baseline vs Attack vs Defense)",
    "2. Hiệu năng Phát hiện Mẫu độc (Detection 2.1)",
    "3. Phân tích Chi tiết Lượt chạy & Mô phỏng Ngưỡng",
    "4. Demo Inference Checkpoint Khôi phục",
    "5. Bảng Tổng hợp, Hình vẽ & Xuất CSV",
])


# =========================================================================== #
# TAB 1: KHÔI PHỤC MÔ HÌNH (RECOVERY 2.2)
# =========================================================================== #
with tab_recovery:
    st.subheader("So sánh hiệu năng trên Clean Test Set sau lọc & huấn luyện lại")
    st.caption(
        "Mỗi nhóm so sánh mô hình **Baseline** (dữ liệu sạch), **Attack** (bị tấn công Label Flipping `E-LF*`), "
        "**Defense** (Loss-based Filtering loại `flagged_ids` + retrain MobileNetV2 mới) và **Oracle** "
        "(mức trần lý thuyết khi loại bỏ chính xác 100% mẫu độc thật, nếu có)."
    )

    rec_ctrl1, rec_ctrl2, rec_ctrl3 = st.columns([2, 2, 2])
    rec_exp_pick = rec_ctrl1.selectbox(
        "Chọn kịch bản phòng thủ để so sánh theo Poisoning Rate",
        options=selected_exps,
        index=len(selected_exps) - 1,
        format_func=lambda code: f"{format_defense_exp_label(code, 'short')} [mã gốc: {code}]",
        key="tab1_exp_pick",
    )
    rec_metric_choice = rec_ctrl2.radio(
        "Chỉ số đánh giá trên tập Test",
        options=["accuracy", "f1"],
        format_func=lambda m: "Clean Test Accuracy (%)" if m == "accuracy" else "Clean Test Macro F1 (%)",
        horizontal=True,
        key="tab1_metric_pick",
    )
    zoom_rec_y = rec_ctrl3.checkbox(
        "Zoom trục Y để quan sát rõ mức chênh lệch",
        value=True,
        help="Bỏ chọn để hiển thị toàn thang 0–100%.",
        key="tab1_zoom_y",
    )

    exp_sub = summary_df[summary_df["exp_raw"] == rec_exp_pick].sort_values("rate", kind="stable").copy()
    exp_info = get_elf_scenario_info(rec_exp_pick)

    st.info(
        f"**Ngữ cảnh nhãn `{rec_exp_pick}`:** Đang xem kết quả **🛡️ Defense: Loss-based Filtering** áp dụng lên kịch bản "
        f"**{exp_info['attack_badge']}** ({exp_info['scope_note']})."
    )

    if rec_metric_choice == "accuracy":
        stage_cols = [
            ("baseline_acc", "1. Baseline (Clean Train)"),
            ("attack_acc", f"2. Attack ({rec_exp_pick} — Label Flipping)"),
            ("defense_acc", f"3. Defense (LBF lọc + Retrain trên {rec_exp_pick})"),
            ("oracle_acc", "4. Oracle (Bỏ đúng 100% poison thật)"),
        ]
        y_axis_title = "Clean Test Accuracy (%)"
    else:
        stage_cols = [
            ("baseline_f1", "1. Baseline (Clean Train)"),
            ("attack_f1", f"2. Attack ({rec_exp_pick} — Label Flipping)"),
            ("defense_f1", f"3. Defense (LBF lọc + Retrain trên {rec_exp_pick})"),
            ("oracle_f1", "4. Oracle (Bỏ đúng 100% poison thật)"),
        ]
        y_axis_title = "Clean Test Macro F1 (%)"

    long_rows = []
    for _, r in exp_sub.iterrows():
        for col_name, stage_label in stage_cols:
            val = r.get(col_name)
            if val is not None and pd.notna(val):
                long_rows.append({
                    "rate_pct": r["rate_pct"],
                    "rate_label": f"Rate {r['rate_pct']:g}%",
                    "stage": stage_label,
                    "value_pct": float(val) * 100.0,
                })
    long_df = pd.DataFrame(long_rows)

    if not long_df.empty:
        if exp_sub["rate_pct"].nunique() > 1:
            fig_rec = charts.line_figure(
                long_df,
                "rate_pct",
                "value_pct",
                series="stage",
                x_kind="percent",
                y_kind="percent",
                x_title="Poisoning rate của kịch bản tấn công gốc (%)",
                y_title=y_axis_title,
                zoom_y=zoom_rec_y,
                title=f"{exp_info['defense_short']} — {y_axis_title} theo mức độ nhiễm độc",
            )
        else:
            fig_rec = charts.bar_figure(
                long_df,
                "stage",
                "value_pct",
                y_kind="percent",
                x_title="Mô hình đối chiếu",
                y_title=y_axis_title,
                title=f"{exp_info['defense_short']} (Rate {exp_sub['rate_pct'].iloc[0]:g}%) — {y_axis_title}",
            )
            if zoom_rec_y:
                fig_rec.update_yaxes(range=charts.y_range(long_df["value_pct"], "percent", True))
        st.plotly_chart(fig_rec, width="stretch", config=charts.PLOT_CONFIG)
        if zoom_rec_y:
            st.caption("Trục Y đang được zoom vào miền giá trị thực tế để thấy rõ biên độ suy giảm do Attack và mức phục hồi của Defense.")

    # Bảng tóm tắt chênh lệch điểm phần trăm & tỷ lệ phục hồi
    rec_table = pd.DataFrame({
        "Nhãn phòng thủ chuẩn hóa": exp_sub["short_badge"],
        "Mã gốc (exp)": exp_sub["exp_raw"],
        "Poisoning Rate": exp_sub["rate_pct"].map(lambda v: f"{v:g}%"),
        "Baseline Acc": exp_sub["baseline_acc"].map(lambda v: f"{v * 100:.2f}%" if pd.notna(v) else "—"),
        "Attack Acc": exp_sub["attack_acc"].map(lambda v: f"{v * 100:.2f}%" if pd.notna(v) else "—"),
        "Defense Acc (LBF)": exp_sub["defense_acc"].map(lambda v: f"{v * 100:.2f}%" if pd.notna(v) else "—"),
        "Oracle Acc": exp_sub["oracle_acc"].map(lambda v: f"{v * 100:.2f}%" if pd.notna(v) else "—"),
        "Δ Defense vs Attack": exp_sub["acc_gain_vs_attack"].map(
            lambda v: f"{v * 100:+.2f} pp" if pd.notna(v) else "—"
        ),
        "Δ Defense vs Baseline": exp_sub["acc_gap_vs_baseline"].map(
            lambda v: f"{v * 100:+.2f} pp" if pd.notna(v) else "—"
        ),
        "Recovery Ratio": exp_sub["recovery_ratio"].map(
            lambda v: f"{v * 100:.1f}%" if pd.notna(v) else "—"
        ),
    })
    st.dataframe(rec_table, width="stretch", hide_index=True)
    st.caption(
        "Công thức `Recovery Ratio = (Defense Acc - Attack Acc) / (Baseline Acc - Attack Acc)`. "
        "Khi Attack chỉ làm giảm rất nhẹ Clean Accuracy chung (như Targeted Flipping `E-LF2`, nơi chỉ lật 12–47 mẫu của 1 lớp nguồn), "
        "mẫu số `(Baseline Acc - Attack Acc)` gần bằng 0 nên `Recovery Ratio` trên toàn tập test không phản ánh hết tác động cục bộ — "
        "cần xem thêm chỉ số lớp nguồn của `E-LF2` bên dưới."
    )

    # Hiển thị chỉ số chuyên biệt cho Targeted Flipping (E-LF2) nếu đang chọn E-LF2
    if rec_exp_pick == "E-LF2" and exp_sub["defense_source_recall"].notna().any():
        st.markdown("##### 🎯 Chỉ số chuyên biệt trên lớp nguồn bị nhắm mục tiêu (`E-LF2: Northern Leaf Blight → Cercospora`)")
        e2_df = pd.DataFrame({
            "Poisoning Rate (trên lớp nguồn)": exp_sub["rate_pct"].map(lambda v: f"{v:g}%"),
            "Số mẫu độc thật / Tổng mẫu train": [
                f"{int(r['n_poison'])} / {int(r['n_train'])} ({r['n_poison'] / r['n_train'] * 100:.2f}%)"
                for _, r in exp_sub.iterrows()
            ],
            "Attack — Tỷ lệ khớp nhãn lật (Adoption Rate)": exp_sub["attack_adoption_rate"].map(
                lambda v: f"{v * 100:.2f}%" if pd.notna(v) else "—"
            ),
            "Sau Defense — Recall lớp nguồn": exp_sub["defense_source_recall"].map(
                lambda v: f"{v * 100:.2f}%" if pd.notna(v) else "—"
            ),
            "Sau Defense — Tỷ lệ lớp nguồn bị đoán nhầm sang lớp đích": exp_sub["defense_src_to_tgt_rate"].map(
                lambda v: f"{v * 100:.2f}%" if pd.notna(v) else "—"
            ),
        })
        st.dataframe(e2_df, width="stretch", hide_index=True)

    # Hiển thị bảng kiểm chứng đầy đủ KC-A / KC-B / KC-C cho E-LF1 nếu có recovery_summary.csv
    elf1_runs = [r for r in filtered_runs if r.exp == rec_exp_pick and r.recovery_summary_path is not None]
    for r1 in elf1_runs:
        with st.expander(
            f"Bảng kiểm chứng công bằng KC-A / KC-B / KC-C (`{relative_to_project(r1.recovery_summary_path)}`)",
            expanded=(rec_exp_pick == "E-LF1"),
        ):
            raw_rec_sum = _cached_csv(str(r1.recovery_summary_path), r1.recovery_summary_path.stat().st_mtime).copy()
            raw_rec_sum = raw_rec_sum.rename(columns={raw_rec_sum.columns[0]: "Cấu hình mô hình / Kiểm chứng"})
            st.dataframe(raw_rec_sum, width="stretch", hide_index=True)
            if r1.has_summary_csv_control_swap:
                st.warning(
                    "Lưu ý kỹ thuật dữ liệu: Trong `summary_all.csv`, dòng `E-LF1` đã lấy nhầm `[KC-A] train lai, nhan bi lat` (88.77%) "
                    "làm `baseline_acc` và `[KC-B] train lai, nhan goc` (93.12%) làm `attack_acc`. Bảng `recovery_summary.csv` ở trên "
                    "xác nhận giá trị đúng là **Baseline = 93.09%**, **Attack = 88.82%**, **Defense = 91.53%** (+2.71 điểm % phục hồi) và **Oracle = 93.86%**."
                )


# =========================================================================== #
# TAB 2: HIỆU NĂNG PHÁT HIỆN MẪU ĐỘC (DETECTION 2.1)
# =========================================================================== #
with tab_detection:
    st.subheader("Đánh giá Bộ phát hiện mẫu độc (Stage 2.1 Detection Metrics)")
    st.caption(
        "Đánh giá khả năng tách mẫu bị lật nhãn (`is_poison = True`) khỏi mẫu sạch (`is_poison = False`) trên tập train "
        "13,028 mẫu mà không sử dụng tập test."
    )

    det_c1, det_c2 = st.columns([2, 2])
    det_panel_mode = det_c1.selectbox(
        "Nhóm biểu đồ Detection",
        options=[
            "Precision · Recall · Detector F1 · FPR theo Rate",
            "Đối chiếu ROC-AUC & PR-AUC: kNN Score vs Loss-based Score",
            "Cơ cấu mẫu giữ lại & mẫu bị loại (TP / FP / FN / TN)",
        ],
    )
    cat_x_det = det_c2.checkbox(
        "Trục X cách đều theo mức Rate",
        value=True,
        key="tab2_cat_x",
    )

    if det_panel_mode == "Precision · Recall · Detector F1 · FPR theo Rate":
        plot_df = summary_df.copy()
        for col in ("precision", "recall", "detector_f1", "fpr"):
            plot_df[col] = plot_df[col] * 100.0
        plot_df["rate"] = plot_df["rate_pct"]
        panels = [
            {"y": "recall", "std": None, "title": "Recall — Bắt trúng poison (%)", "zoom": False},
            {"y": "precision", "std": None, "title": "Precision — Tỷ lệ cờ đúng (%)", "zoom": False},
            {"y": "detector_f1", "std": None, "title": "Detector F1 (%)", "zoom": False},
            {"y": "fpr", "std": None, "title": "False Positive Rate (%)", "zoom": False},
        ]
        fig_det = charts.rate_panels(
            plot_df,
            "display_group",
            panels[:2],
            category_x=cat_x_det,
            show_error=False,
            height=410,
        )
        fig_det2 = charts.rate_panels(
            plot_df,
            "display_group",
            panels[2:],
            category_x=cat_x_det,
            show_error=False,
            height=410,
        )
        st.plotly_chart(fig_det, width="stretch", config=charts.PLOT_CONFIG)
        st.plotly_chart(fig_det2, width="stretch", config=charts.PLOT_CONFIG)
        st.info(
            "**Nhận xét nổi bật từ kết quả thực nghiệm:**\n"
            "- Trên kịch bản **Random Label Flipping (`LBF ← Attack E-LF1` và `LBF ← Attack E-LF3`)**, bộ lọc đạt **Recall xấp xỉ 99.84% – 100%** "
            "(chỉ bỏ lọt 0–2 mẫu độc trên hơn 600–2,588 mẫu độc!) với FPR ổn định quanh ~9–13%.\n"
            "- Trên kịch bản **Targeted Label Flipping (`LBF ← Attack E-LF2`)**, vì tổng số mẫu độc chỉ có **12 – 47 mẫu** trên toàn bộ 13,028 mẫu train "
            "(< 0.36% tập dữ liệu), mức FPR nền ~8.3% trên các lớp sạch (~1,080 mẫu FP) khiến **Precision** và **PR-AUC** thấp dù **ROC-AUC vẫn đạt 92.8% – 95.0%**."
        )

    elif det_panel_mode == "Đối chiếu ROC-AUC & PR-AUC: kNN Score vs Loss-based Score":
        # Bổ sung roc_auc_loss / pr_auc_loss cho E-LF1 từ detection_scores.csv nếu JSON gốc chưa ghi sẵn
        auc_rows = []
        for run in filtered_runs:
            info = get_elf_scenario_info(run.exp)
            r_knn = run.detection.get("roc_auc_knn", run.detection.get("roc_auc"))
            p_knn = run.detection.get("pr_auc_knn", run.detection.get("pr_auc"))
            r_loss = run.detection.get("roc_auc_loss")
            p_loss = run.detection.get("pr_auc_loss")
            if (r_loss is None or p_loss is None) and run.detection_scores_path is not None:
                sdf = _cached_scores(str(run.detection_scores_path), run.detection_scores_path.stat().st_mtime)
                _, _, r_loss = binary_roc_curve_and_auc(sdf["is_poison"].to_numpy(), sdf["score_loss"].to_numpy())
                _, _, p_loss = binary_pr_curve_and_ap(sdf["is_poison"].to_numpy(), sdf["score_loss"].to_numpy())
            run_label = f"{run.exp} ({run.rate_pct:g}%)"
            if r_knn is not None:
                auc_rows.append({
                    "run_label": run_label,
                    "disambiguated_run": f"{info['defense_short']} @ {run.rate_pct:g}%",
                    "score_type": "kNN Disagreement Score (k=10) [Bộ lọc chính]",
                    "roc_auc_pct": float(r_knn) * 100.0,
                    "pr_auc_pct": float(p_knn) * 100.0 if p_knn is not None else np.nan,
                })
            if r_loss is not None:
                auc_rows.append({
                    "run_label": run_label,
                    "disambiguated_run": f"{info['defense_short']} @ {run.rate_pct:g}%",
                    "score_type": "Loss-based Score: 1 - p(y_obs | x)",
                    "roc_auc_pct": float(r_loss) * 100.0,
                    "pr_auc_pct": float(p_loss) * 100.0 if p_loss is not None else np.nan,
                })
        auc_df = pd.DataFrame(auc_rows)
        if not auc_df.empty:
            c_roc, c_pr = st.columns(2)
            with c_roc:
                fig_roc_bar = charts.bar_figure(
                    auc_df,
                    "run_label",
                    "roc_auc_pct",
                    series="score_type",
                    y_kind="percent",
                    x_title="Lượt chạy phòng thủ (trên kịch bản Attack E-LF*)",
                    y_title="ROC-AUC (%)",
                    title="So sánh ROC-AUC: kNN Score vs Loss-based Score",
                )
                st.plotly_chart(fig_roc_bar, width="stretch", config=charts.PLOT_CONFIG)
            with c_pr:
                fig_pr_bar = charts.bar_figure(
                    auc_df,
                    "run_label",
                    "pr_auc_pct",
                    series="score_type",
                    y_kind="percent",
                    x_title="Lượt chạy phòng thủ (trên kịch bản Attack E-LF*)",
                    y_title="PR-AUC (%)",
                    title="So sánh PR-AUC: kNN Score vs Loss-based Score",
                )
                st.plotly_chart(fig_pr_bar, width="stretch", config=charts.PLOT_CONFIG)
            st.dataframe(
                auc_df.rename(columns={
                    "disambiguated_run": "Nhãn phòng thủ chuẩn hóa",
                    "run_label": "Mã gốc (Rate)",
                    "score_type": "Phương pháp chấm điểm bất thường",
                    "roc_auc_pct": "ROC-AUC (%)",
                    "pr_auc_pct": "PR-AUC (%)",
                }).round(2),
                width="stretch",
                hide_index=True,
            )

    else:
        comp_df = summary_df.dropna(subset=["tp", "fp", "fn", "tn"]).copy()
        comp_df["run_tag"] = comp_df.apply(lambda r: f"{r['exp_raw']} ({r['rate_pct']:g}%)", axis=1)
        fig_stack = go.Figure()
        segments = [
            ("tp", "TP — Mẫu độc đã bắt & loại bỏ", "#009E73"),
            ("fp", "FP — Mẫu sạch bị loại nhầm", "#E69F00"),
            ("fn", "FN — Mẫu độc bị bỏ lọt (còn trong tập train)", "#D55E00"),
            ("tn", "TN — Mẫu sạch được giữ lại", "#0072B2"),
        ]
        for col_key, seg_name, seg_color in segments:
            fig_stack.add_trace(go.Bar(
                x=comp_df["run_tag"],
                y=comp_df[col_key],
                name=seg_name,
                marker_color=seg_color,
                hovertemplate="%{fullData.name}<br>Lượt chạy: %{x}<br>Số mẫu: %{y:,}<extra></extra>",
            ))
        fig_stack.update_layout(
            barmode="stack",
            title="Phân rã 13,028 mẫu tập Train sau bước lọc (TP / FP / FN / TN)",
            height=440,
            legend={"orientation": "h", "yanchor": "top", "y": -0.2, "x": 0},
            margin={"l": 60, "r": 20, "t": 60, "b": 80},
        )
        fig_stack.update_xaxes(title_text="Lượt chạy phòng thủ Loss-based Filtering (trên kịch bản Attack E-LF*)")
        fig_stack.update_yaxes(title_text="Số lượng mẫu train")
        st.plotly_chart(fig_stack, width="stretch", config=charts.PLOT_CONFIG)


# =========================================================================== #
# TAB 3: PHÂN TÍCH CHI TIẾT TỪNG LƯỢT CHẠY & MÔ PHỎNG NGƯỠNG LỌC
# =========================================================================== #
with tab_drilldown:
    st.subheader("Phân tích sâu từng lượt chạy (`detection_scores.csv` & `recovery_history.csv`)")

    run_map = {r.disambiguated_title: r for r in filtered_runs}
    chosen_run_label = st.selectbox(
        "Chọn lượt chạy phòng thủ cần khảo sát chi tiết",
        options=list(run_map.keys()),
        key="tab3_run_select",
    )
    active_run = run_map[chosen_run_label]
    render_run_context_badges(
        active_run.exp,
        active_run.rate_pct,
        active_run.seed,
        str(active_run.detection.get("method", "knn")).upper(),
    )

    det_info = active_run.detection
    d1, d2, d3, d4, d5 = st.columns(5)
    d1.metric("Tổng mẫu Train", f"{int(det_info.get('n_train', 0)):,}")
    d2.metric("Mẫu độc thật (Ground Truth)", f"{int(det_info.get('n_poison', 0)):,}")
    d3.metric("Mẫu bị gắn cờ (Flagged)", f"{int(det_info.get('n_flagged', 0)):,}")
    d4.metric(
        "Tỷ lệ dữ liệu giữ lại",
        f"{float(det_info.get('retained_data_ratio', 0.0)) * 100:.2f}%",
    )
    fn_count = int(det_info.get("fn", 0))
    d5.metric("Mẫu độc lọt lưới (FN)", f"{fn_count:,} mẫu")

    # --- Ma trận nhầm lẫn 2x2 + Quá trình hội tụ Recovery -------------------
    left_cm, right_hist = st.columns(2)
    with left_cm:
        st.markdown("##### Ma trận nhầm lẫn của Detector (Ngưỡng lưu trong thí nghiệm)")
        tn = int(det_info.get("tn", 0))
        fp = int(det_info.get("fp", 0))
        fn = int(det_info.get("fn", 0))
        tp = int(det_info.get("tp", 0))
        cm_df = pd.DataFrame(
            [[tn, fp], [fn, tp]],
            index=["Thực tế: Mẫu Sạch (Clean)", "Thực tế: Mẫu Độc (Poison)"],
            columns=["Giữ lại (Kept)", "Gắn cờ loại bỏ (Flagged)"],
        )
        fig_cm = go.Figure(go.Heatmap(
            z=cm_df.values,
            x=list(cm_df.columns),
            y=list(cm_df.index),
            colorscale="Blues",
            text=[[f"TN = {tn:,}", f"FP = {fp:,}"], [f"FN = {fn:,}", f"TP = {tp:,}"]],
            texttemplate="%{text}",
            textfont={"size": 15},
            hovertemplate="%{y}<br>%{x}: %{z:,} mẫu<extra></extra>",
        ))
        fig_cm.update_yaxes(autorange="reversed")
        fig_cm.update_layout(height=340, margin={"l": 40, "r": 20, "t": 20, "b": 40})
        st.plotly_chart(fig_cm, width="stretch", config=charts.PLOT_CONFIG)

    with right_hist:
        st.markdown("##### Lịch sử huấn luyện khôi phục (`recovery_history.csv`)")
        if active_run.recovery_history_path is not None:
            hist_df = _cached_csv(
                str(active_run.recovery_history_path),
                active_run.recovery_history_path.stat().st_mtime,
            ).copy()
            hist_df["train_acc_pct"] = hist_df["train_acc"] * 100.0
            fig_hist = make_subplots(
                rows=1,
                cols=2,
                subplot_titles=["Train Loss qua các Epoch", "Train Accuracy (%)"],
                horizontal_spacing=0.14,
            )
            fig_hist.add_trace(
                go.Scatter(
                    x=hist_df["epoch"],
                    y=hist_df["train_loss"],
                    mode="lines+markers",
                    name="Train Loss",
                    line={"color": "#D55E00", "width": 2.4},
                    marker={"size": 8},
                ),
                row=1,
                col=1,
            )
            fig_hist.add_trace(
                go.Scatter(
                    x=hist_df["epoch"],
                    y=hist_df["train_acc_pct"],
                    mode="lines+markers",
                    name="Train Acc (%)",
                    line={"color": "#009E73", "width": 2.4},
                    marker={"size": 8},
                ),
                row=1,
                col=2,
            )
            fig_hist.update_xaxes(title_text="Epoch", dtick=1, row=1, col=1)
            fig_hist.update_xaxes(title_text="Epoch", dtick=1, row=1, col=2)
            fig_hist.update_yaxes(title_text="Cross-Entropy Loss", row=1, col=1)
            fig_hist.update_yaxes(title_text="Accuracy (%)", ticksuffix="%", row=1, col=2)
            fig_hist.update_layout(height=340, showlegend=False, margin={"l": 40, "r": 20, "t": 40, "b": 40})
            st.plotly_chart(fig_hist, width="stretch", config=charts.PLOT_CONFIG)
        else:
            st.info("Lượt chạy này không có file `recovery_history.csv`.")

    # --- Phân phối điểm bất thường, đường cong ROC/PR & mô phỏng ngưỡng ------
    if active_run.detection_scores_path is not None:
        st.divider()
        st.markdown("##### 🎛️ Khảo sát Phân phối Điểm Bất thường & Mô phỏng Ngưỡng Lọc (13,028 mẫu)")
        scores_df = _cached_scores(
            str(active_run.detection_scores_path),
            active_run.detection_scores_path.stat().st_mtime,
        )

        sim_c1, sim_c2 = st.columns([2, 3])
        score_col_pick = sim_c1.radio(
            "Chọn đại lượng chấm điểm để khảo sát",
            options=["score_knn", "score_loss"],
            format_func=lambda c: (
                "score_knn — Tỷ lệ láng giềng kNN khác nhãn (Bộ lọc chính)"
                if c == "score_knn"
                else "score_loss — Độ bất thường theo Loss: 1 - p(y_obs | x)"
            ),
        )
        default_cutoff = float(1.0 - float(det_info.get("threshold", 0.5)))
        cutoff_val = sim_c2.slider(
            "Ngưỡng gắn cờ mô phỏng (mẫu bị gắn cờ loại bỏ khi Score > Ngưỡng)",
            min_value=0.0,
            max_value=0.99,
            value=round(default_cutoff, 2),
            step=0.05,
            key=f"sim_slider_{active_run.run_id}_{score_col_pick}",
        )

        sim = simulate_threshold_metrics(scores_df, score_col_pick, cutoff_val)
        s1, s2, s3, s4, s5, s6 = st.columns(6)
        s1.metric("Simulated Recall", f"{sim['recall'] * 100:.2f}%")
        s2.metric("Simulated Precision", f"{sim['precision'] * 100:.2f}%")
        s3.metric("Simulated F1", f"{sim['f1'] * 100:.2f}%")
        s4.metric("Simulated FPR", f"{sim['fpr'] * 100:.2f}%")
        s5.metric("Dữ liệu giữ lại", f"{sim['retained_data_ratio'] * 100:.2f}%", f"{sim['n_kept']:,} mẫu", delta_color="off")
        s6.metric("Poison còn sót (FN)", f"{sim['fn']:,} mẫu", f"{sim['poison_remaining_ratio'] * 100:.3f}% tập lọc", delta_color="off")

        hist_col, curve_col = st.columns(2)
        with hist_col:
            clean_scores = scores_df.loc[~scores_df["is_poison"], score_col_pick].dropna()
            poison_scores = scores_df.loc[scores_df["is_poison"], score_col_pick].dropna()
            fig_dist = go.Figure()
            fig_dist.add_trace(go.Histogram(
                x=clean_scores,
                nbinsx=25,
                name=f"Mẫu Sạch (n={len(clean_scores):,})",
                marker_color="#0072B2",
                opacity=0.72,
            ))
            fig_dist.add_trace(go.Histogram(
                x=poison_scores,
                nbinsx=25,
                name=f"Mẫu Độc — Flipped (n={len(poison_scores):,})",
                marker_color="#D55E00",
                opacity=0.82,
            ))
            fig_dist.add_vline(
                x=cutoff_val,
                line_width=2.5,
                line_dash="dash",
                line_color="#009E73",
                annotation_text=f"Ngưỡng lọc > {cutoff_val:.2f}",
                annotation_position="top left",
            )
            log_y = st.checkbox(
                "Thang logarit cho trục Y của Histogram (dễ quan sát khi số mẫu độc ít như E-LF2)",
                value=(active_run.exp == "E-LF2"),
                key=f"logy_{active_run.run_id}",
            )
            fig_dist.update_layout(
                barmode="overlay",
                title=f"Phân phối {score_col_pick}: Mẫu Sạch vs Mẫu Độc",
                height=390,
                legend={"orientation": "h", "yanchor": "top", "y": -0.2, "x": 0},
                margin={"l": 50, "r": 20, "t": 50, "b": 70},
            )
            fig_dist.update_xaxes(title_text=score_col_pick, range=[-0.02, 1.02])
            fig_dist.update_yaxes(title_text="Số lượng mẫu", type="log" if log_y else "linear")
            st.plotly_chart(fig_dist, width="stretch", config=charts.PLOT_CONFIG)

        with curve_col:
            y_gt = scores_df["is_poison"].to_numpy(dtype=int)
            fpr_k, tpr_k, auc_k = binary_roc_curve_and_auc(y_gt, scores_df["score_knn"].to_numpy())
            fpr_l, tpr_l, auc_l = binary_roc_curve_and_auc(y_gt, scores_df["score_loss"].to_numpy())
            rec_k, pre_k, ap_k = binary_pr_curve_and_ap(y_gt, scores_df["score_knn"].to_numpy())
            rec_l, pre_l, ap_l = binary_pr_curve_and_ap(y_gt, scores_df["score_loss"].to_numpy())

            curve_type = st.radio(
                "Đường cong đánh giá Detector",
                options=["ROC Curve", "Precision-Recall Curve"],
                horizontal=True,
                key=f"curve_pick_{active_run.run_id}",
            )
            fig_curve = go.Figure()
            if curve_type == "ROC Curve":
                xk, yk = downsample_curve(fpr_k * 100, tpr_k * 100)
                xl, yl = downsample_curve(fpr_l * 100, tpr_l * 100)
                fig_curve.add_trace(go.Scatter(
                    x=xk, y=yk, mode="lines",
                    name=f"kNN Score (AUC = {auc_k * 100:.2f}%)",
                    line={"color": "#0072B2", "width": 2.6},
                ))
                fig_curve.add_trace(go.Scatter(
                    x=xl, y=yl, mode="lines",
                    name=f"Loss Score (AUC = {auc_l * 100:.2f}%)",
                    line={"color": "#D55E00", "width": 2.6, "dash": "dash"},
                ))
                fig_curve.add_trace(go.Scatter(
                    x=[0, 100], y=[0, 100], mode="lines",
                    name="Ngẫu nhiên (50%)",
                    line={"color": "#888888", "width": 1.2, "dash": "dot"},
                ))
                fig_curve.update_xaxes(title_text="False Positive Rate (%)", ticksuffix="%", range=[0, 100])
                fig_curve.update_yaxes(title_text="True Positive Rate / Recall (%)", ticksuffix="%", range=[0, 102])
                fig_curve.update_layout(title="Đường cong ROC: kNN Score vs Loss Score")
            else:
                xk, yk = downsample_curve(rec_k * 100, pre_k * 100)
                xl, yl = downsample_curve(rec_l * 100, pre_l * 100)
                fig_curve.add_trace(go.Scatter(
                    x=xk, y=yk, mode="lines",
                    name=f"kNN Score (PR-AUC = {ap_k * 100:.2f}%)",
                    line={"color": "#0072B2", "width": 2.6},
                ))
                fig_curve.add_trace(go.Scatter(
                    x=xl, y=yl, mode="lines",
                    name=f"Loss Score (PR-AUC = {ap_l * 100:.2f}%)",
                    line={"color": "#D55E00", "width": 2.6, "dash": "dash"},
                ))
                fig_curve.update_xaxes(title_text="Recall (%)", ticksuffix="%", range=[0, 100])
                fig_curve.update_yaxes(title_text="Precision (%)", ticksuffix="%", range=[0, 102])
                fig_curve.update_layout(title="Đường cong Precision–Recall: kNN Score vs Loss Score")

            fig_curve.update_layout(
                height=390,
                legend={"orientation": "h", "yanchor": "top", "y": -0.2, "x": 0},
                margin={"l": 50, "r": 20, "t": 50, "b": 70},
            )
            st.plotly_chart(fig_curve, width="stretch", config=charts.PLOT_CONFIG)

        # --- Phân tích theo 38 lớp PlantVillage -------------------------------
        st.markdown("##### 🌿 Thống kê kết quả lọc theo từng lớp bệnh PlantVillage (38 lớp)")
        use_sim_mask = st.checkbox(
            f"Áp dụng ngưỡng mô phỏng đang chọn ({score_col_pick} > {cutoff_val:.2f}) cho bảng theo lớp",
            value=False,
            key=f"per_cls_sim_{active_run.run_id}",
        )
        mask_series = (scores_df[score_col_pick] > cutoff_val) if use_sim_mask else None
        per_class_df = compute_per_class_detection(scores_df, flagged_mask=mask_series)
        if not per_class_df.empty:
            pc1, pc2 = st.columns([2, 1])
            cls_metric_map = {
                "tp": "Số mẫu độc bắt đúng (TP)",
                "fp": "Số mẫu sạch bị gắn cờ nhầm (FP)",
                "n_poison": "Số mẫu độc thật trong lớp",
                "class_fpr": "Tỷ lệ báo động giả của lớp — Class FPR",
            }
            cls_metric = pc1.selectbox(
                "Chỉ số hiển thị theo lớp",
                options=list(cls_metric_map.keys()),
                format_func=cls_metric_map.get,
                key=f"cls_metric_{active_run.run_id}",
            )
            top_n_cls = pc2.selectbox(
                "Số lớp hiển thị trên biểu đồ",
                options=[10, 20, 38],
                index=0,
                format_func=lambda n: f"Top {n} lớp cao nhất" if n < 38 else "Tất cả 38 lớp",
                key=f"cls_topn_{active_run.run_id}",
            )
            top_cls_df = per_class_df.sort_values(cls_metric, ascending=False, kind="stable").head(top_n_cls)
            val_kind = "fraction" if cls_metric == "class_fpr" else "raw"
            fig_cls = charts.hbar_figure(
                top_cls_df,
                "class_name",
                cls_metric,
                value_kind=val_kind,
                ascending=False,
                value_title=cls_metric_map[cls_metric],
                title=f"{cls_metric_map[cls_metric]} ({active_run.exp} @ {active_run.rate_pct:g}%)",
            )
            st.plotly_chart(fig_cls, width="stretch", config=charts.PLOT_CONFIG)
            with st.expander("Xem bảng chi tiết 38 lớp PlantVillage", expanded=False):
                st.dataframe(per_class_df, width="stretch", hide_index=True)


# =========================================================================== #
# TAB 4: DEMO INFERENCE VỚI RECOVERED CHECKPOINT
# =========================================================================== #
with tab_inference:
    st.subheader("So sánh dự đoán: Baseline vs Label Flipping Attack vs Loss-based Filtering Recovered")
    st.write(
        "Sử dụng trực tiếp các checkpoint `recovered_model.pth` trong "
        "`results/defenses/loss-based_filtering/demo_checkpoint/` để đối chiếu dự đoán trên ảnh lá cây."
    )

    ckpt_runs = [r for r in runs if r.checkpoint_path is not None]
    if not ckpt_runs:
        st.warning("Không tìm thấy file `recovered_model.pth` nào trong `demo_checkpoint/`.")
    else:
        ckpt_options = {r.disambiguated_title: r for r in ckpt_runs}
        default_ckpt_idx = next(
            (i for i, r in enumerate(ckpt_runs) if r.exp == "E-LF3" and abs(r.rate - 0.20) < 1e-6),
            0,
        )
        picked_ckpt_label = st.selectbox(
            "Chọn checkpoint mô hình sau phòng thủ (Recovered Model)",
            options=list(ckpt_options.keys()),
            index=default_ckpt_idx,
        )
        ckpt_run = ckpt_options[picked_ckpt_label]
        render_run_context_badges(
            ckpt_run.exp,
            ckpt_run.rate_pct,
            ckpt_run.seed,
            str(ckpt_run.detection.get("method", "knn")).upper(),
        )
        st.caption(f"Checkpoint phòng thủ: `{relative_to_project(ckpt_run.checkpoint_path)}`")

        upload = st.file_uploader(
            "Tải ảnh lá cây để chạy đối chiếu 3 mô hình",
            type=["jpg", "jpeg", "png", "webp"],
            key="lbf_defense_upload",
        )
        if upload:
            image = Image.open(upload).convert("RGB")
            img_col, cfg_col = st.columns([1, 2])
            with img_col:
                st.image(image, caption="Ảnh lá cây đầu vào", width="stretch")
            with cfg_col:
                top_k = st.slider("Số lớp dự đoán (Top-K)", 1, 10, 5, key="lbf_topk")
                run_btn = st.button(
                    "Chạy Inference đối chiếu 3 mô hình (Baseline · Attack · Defense)",
                    type="primary",
                )
                st.info(
                    "**Lưu ý diễn giải:**\n"
                    "- **Baseline**: `baseline_seed_42.pth` (huấn luyện trên tập sạch).\n"
                    "- **Attack (Label Flipping)**: `label_flipping_20_seed_42.pth` (mô hình bị nhiễm độc lật nhãn).\n"
                    f"- **Defense (Loss-based Filtering)**: `recovered_model.pth` sau khi lọc mẫu nghi độc và train lại trên `{ckpt_run.exp}` (rate {ckpt_run.rate_pct:g}%)."
                )
            if run_btn:
                names, _ = load_class_names()
                try:
                    with st.spinner("Đang nạp checkpoint và chạy inference trên 3 mô hình..."):
                        r2_ready = is_r2_configured()
                        pred_base = (
                            predict_image(image, "baseline", top_k)
                            if (CHECKPOINTS["baseline"].exists() or r2_ready)
                            else []
                        )
                        pred_atk = (
                            predict_image(image, "label_flipping", top_k)
                            if (CHECKPOINTS["label_flipping"].exists() or r2_ready)
                            else []
                        )
                        pred_def = predict_image_from_path(image, ckpt_run.checkpoint_path, top_k)
                    c_base, c_atk, c_def = st.columns(3)
                    with c_base:
                        show_prediction("🌿 1. Baseline (Clean)", pred_base, names)
                    with c_atk:
                        show_prediction("⚔️ 2. Attack (Label Flipping)", pred_atk, names)
                    with c_def:
                        show_prediction(f"🛡️ 3. Defense (LBF @ {ckpt_run.exp} {ckpt_run.rate_pct:g}%)", pred_def, names)
                except Exception as exc:
                    st.error(f"Lỗi khi chạy inference: {exc}")
        else:
            st.caption("Tải lên một ảnh lá cây (JPG/PNG/WEBP) để quan sát phân phối xác suất dự đoán của mô hình sau phòng thủ.")


# =========================================================================== #
# TAB 5: BẢNG DỮ LIỆU CHUẨN HÓA, HÌNH TỔNG HỢP & XUẤT CSV
# =========================================================================== #
with tab_data:
    st.subheader("Bảng tổng hợp kết quả kèm nhãn phân biệt `E-LF*`")
    export_df = summary_df[[
        "defense_pipeline",
        "exp_raw",
        "target_attack_scenario",
        "rate_pct",
        "seed",
        "detector_method",
        "precision",
        "recall",
        "detector_f1",
        "fpr",
        "retained_data_ratio",
        "roc_auc",
        "pr_auc",
        "baseline_acc",
        "attack_acc",
        "defense_acc",
        "oracle_acc",
        "acc_gain_vs_attack",
        "recovery_ratio",
        "n_train",
        "n_poison",
        "n_flagged",
        "tp",
        "fp",
        "fn",
        "tn",
    ]].copy()

    st.dataframe(export_df.round(4), width="stretch", hide_index=True)
    st.download_button(
        "⬇️ Tải bảng tổng hợp Loss-based Filtering đã gắn nhãn chuẩn hóa (CSV)",
        data=export_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="loss_based_filtering_disambiguated_summary.csv",
        mime="text/csv",
    )

    # Hiển thị các hình vẽ tĩnh xuất từ notebook (summary_E-LF1.png, summary_E-LF2.png, summary_E-LF3.png)
    static_figs = [
        (exp_code, p)
        for exp_code, p in discover_static_summary_figures()
        if exp_code in selected_exps
    ]
    if static_figs:
        st.divider()
        st.subheader("Hình biểu đồ tổng hợp xuất từ Notebook thí nghiệm (`summary_E-LF*.png`)")
        st.caption(
            "Lưu ý đọc tiêu đề hình gốc: chữ `E-LF1 / E-LF2 / E-LF3` trong tiêu đề ảnh PNG gốc chỉ kịch bản tấn công "
            "Label Flipping được đưa vào pipeline phòng thủ **Loss-based Filtering**."
        )
        for exp_code, png_path in static_figs:
            info = get_elf_scenario_info(exp_code)
            st.markdown(f"**{info['defense_badge']}** — `{relative_to_project(png_path)}`")
            st.image(str(png_path), width="stretch")

    # Đối chiếu file summary_all.csv nguyên bản trên đĩa
    for root in lbf_roots:
        raw_sum_csv = root / "summary_all.csv"
        if raw_sum_csv.exists():
            with st.expander(f"Xem file `summary_all.csv` nguyên gốc (`{relative_to_project(raw_sum_csv)}`)", expanded=False):
                st.dataframe(_cached_csv(str(raw_sum_csv), raw_sum_csv.stat().st_mtime), width="stretch", hide_index=True)
