import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from demo import charts
from demo.analysis.backdoor import (
    METRIC_TITLES,
    ROLE_LABELS,
    add_series_label,
    detect_roles,
    is_excluded_path,
    looks_like_backdoor_path,
    maybe_pivot_long,
    minimal_rate_for_asr,
    standardize,
    summarize,
    summarize_per_class,
)
from demo.analysis.common import natural_sort, scale_kind
from demo.config import PROJECT_ROOT
from demo.core.cloud_storage import ensure_cloud_data_or_stop
from demo.core.results_loader import discover_result_files, read_result

ensure_cloud_data_or_stop()

st.title("Backdoor — Analysis")
st.write(
    "Phân tích kết quả tấn công Backdoor: **ASR** và **Clean Accuracy** theo poisoning rate, "
    "trigger size/position và seed. Seed chỉ được gộp (mean ± std) trong cùng một điều kiện thí nghiệm."
)
st.caption(
    "ASR phải được tính trên test samples thuộc source scope, loại trừ target class. "
    "Trang này hiển thị đúng số liệu trong file CSV, không tự tính lại ASR."
)

NONE_OPTION = "(không có)"


# --------------------------------------------------------------------------- #
# Tìm file kết quả
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def _read_csv(path_str: str, mtime: float) -> pd.DataFrame:
    return maybe_pivot_long(read_result(Path(path_str)))


def discover_tables():
    found, skipped, errors = [], [], []
    for path in discover_result_files():
        if path.suffix.lower() != ".csv" or is_excluded_path(path):
            continue
        try:
            frame = _read_csv(str(path), path.stat().st_mtime)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{path}: {exc}")
            continue
        roles = detect_roles(frame)
        has_metric = any(roles[m] for m in ("asr", "ca", "f1")) or roles["class"]
        if not (looks_like_backdoor_path(path) or roles["asr"]):
            continue
        if frame.empty or not has_metric:
            skipped.append(f"{path}: không có cột metric (ASR / accuracy / F1)")
            continue
        found.append((path, frame))
    return found, skipped, errors


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


tables, skipped, errors = discover_tables()
for title, items in (("CSV không đọc được", errors), ("CSV bị bỏ qua", skipped)):
    if items:
        with st.expander(title):
            for item in items:
                st.caption(item)

if not tables:
    st.warning(
        "Chưa tìm thấy CSV kết quả Backdoor. Kiểm tra `RESULTS_ROOTS` trong demo/config.py "
        "(mặc định đọc `results/backdoor`). File được nhận diện nếu tên/đường dẫn chứa "
        "`backdoor`, `E-BD<n>`, `bd`, `asr` hoặc có cột ASR."
    )
    st.stop()

options = {rel(p): (p, f) for p, f in tables}
selected = st.selectbox("File kết quả", list(options))
path, raw = options[selected]

# --------------------------------------------------------------------------- #
# Ánh xạ cột (tự đoán, có thể sửa)
# --------------------------------------------------------------------------- #
detected = detect_roles(raw)
with st.expander("Ánh xạ cột và thang đo (mở nếu biểu đồ trông sai)", expanded=False):
    columns = [NONE_OPTION] + list(raw.columns)
    roles = dict(detected)
    grid = st.columns(3)
    editable = ["rate", "seed", "asr", "ca", "f1", "class"]
    labels = {**ROLE_LABELS, "class": "Class (per-class)"}
    for i, role in enumerate(editable):
        current = detected.get(role)
        choice = grid[i % 3].selectbox(
            labels[role], columns,
            index=columns.index(current) if current in columns else 0,
            key=f"map_{selected}_{role}",
        )
        roles[role] = None if choice == NONE_OPTION else choice
    scale_cols = st.columns(2)
    scale_labels = {"auto": "Tự nhận diện", "fraction": "Tỷ lệ 0–1", "percent": "Phần trăm 0–100"}
    metric_scale = scale_cols[0].selectbox(
        "Thang đo metric trong file", list(scale_labels), format_func=scale_labels.get,
        key=f"mscale_{selected}")
    rate_scale = scale_cols[1].selectbox(
        "Thang đo poisoning rate trong file", list(scale_labels), format_func=scale_labels.get,
        key=f"rscale_{selected}")

table = standardize(raw, roles, metric_scale=metric_scale, rate_scale=rate_scale)
for warning in table.warnings:
    st.warning(warning)

kind_label = {"run": "Per-run (từng seed)", "aggregated": "Đã tổng hợp mean/std",
              "per_class": "Per-class"}[table.kind]
head = st.columns(3)
head[0].metric("Loại dữ liệu", kind_label)
head[1].metric("Số dòng", len(raw))
scale_note = ", ".join(f"{ROLE_LABELS.get(k, k)}: {'0–1' if v == 'fraction' else '0–100'}"
                       for k, v in table.input_scales.items())
head[2].metric("Thang đo gốc (đã quy về %)", scale_note or "—")

if table.fixed:
    st.caption("Cấu hình cố định trong file: " + "; ".join(f"{k} = {v}" for k, v in table.fixed.items()))

st.divider()


def condition_title(column: str) -> str:
    return {"experiment": "Experiment", "trigger_size": "Trigger size",
            "trigger_position": "Trigger position", "target_class": "Target class"}.get(column, column)


# =========================================================================== #
# PER-CLASS
# =========================================================================== #
if table.kind == "per_class":
    if not table.class_metrics:
        st.warning("File per-class không có cột metric (accuracy / precision / recall / F1 / ASR).")
        st.stop()

    frame = table.frame
    st.subheader("Phân tích theo lớp")
    cols = st.columns(3)
    # Mỗi điều kiện thí nghiệm chọn một giá trị để các lớp không bị trộn điều kiện.
    slot = 0
    for column in table.varying:
        values = natural_sort(frame[column].dropna().unique().tolist())
        pick = cols[slot % 3].selectbox(condition_title(column), values, key=f"pc_{selected}_{column}")
        frame = frame[frame[column] == pick]
        slot += 1
    if table.has_rate and frame["rate"].nunique() > 1:
        rates = sorted(frame["rate"].dropna().unique().tolist())
        pick = cols[slot % 3].selectbox("Poisoning rate (%)", rates, index=len(rates) - 1,
                                        format_func=lambda v: f"{v:g}%", key=f"pc_{selected}_rate")
        frame = frame[frame["rate"] == pick]

    default_metric = next((m for m in table.class_metrics if m.lower() in {"f1", "f1_score", "asr"}),
                          table.class_metrics[0])
    c1, c2, c3 = st.columns(3)
    metric = c1.selectbox("Metric", table.class_metrics, index=table.class_metrics.index(default_metric))
    order = c2.radio("Sắp xếp", ["Thấp → cao", "Cao → thấp"], horizontal=True)
    limit = c3.selectbox("Hiển thị", ["Tất cả", "10 lớp đầu", "20 lớp đầu"])

    summary = summarize_per_class(table, frame, metric)
    kind = scale_kind(frame[metric], metric)
    ascending = order == "Thấp → cao"
    summary = summary.sort_values(metric, ascending=ascending, kind="stable")
    if limit != "Tất cả":
        summary = summary.head(int(limit.split()[0]))
    highlight = table.fixed.get("target_class")
    fig = charts.hbar_figure(
        summary, "class", metric, std="std" if summary["n"].max() > 1 else None,
        value_kind=kind, ascending=ascending, highlight=highlight, value_title=metric,
        title=f"{metric} theo lớp",
    )
    st.plotly_chart(fig, width="stretch", config=charts.PLOT_CONFIG)
    if highlight is not None:
        st.caption(f"Cột màu cam là target class ({highlight}).")
    if summary["n"].max() > 1:
        st.caption("Error bar là ± std giữa các seed của cùng lớp, cùng điều kiện.")
    with st.expander("Bảng dữ liệu"):
        st.dataframe(summary, width="stretch", hide_index=True)
    st.stop()

# =========================================================================== #
# SUMMARY (per-run / aggregated)
# =========================================================================== #
if not table.metrics:
    st.warning("Không có metric nào được nhận diện. Mở phần ánh xạ cột ở trên để chọn thủ công.")
    st.stop()

# --- bộ lọc điều kiện -------------------------------------------------------
frame = table.frame
if table.varying:
    st.subheader("Bộ lọc điều kiện")
    st.caption("Các điều kiện còn nhiều giá trị sẽ trở thành các đường/nhóm riêng trên biểu đồ.")
    grid = st.columns(min(len(table.varying), 4))
    for i, column in enumerate(table.varying):
        values = natural_sort(frame[column].dropna().unique().tolist())
        chosen = grid[i % len(grid)].multiselect(
            condition_title(column), values, default=values, key=f"flt_{selected}_{column}")
        frame = frame[frame[column].isin(chosen)]
if frame.empty:
    st.info("Không còn dòng nào sau khi lọc.")
    st.stop()

summary, sum_warnings = summarize(table, frame)
for warning in sum_warnings:
    st.warning(warning)
series_cols = [c for c in table.varying if c in summary and summary[c].nunique(dropna=False) > 1]
summary["series"] = add_series_label(summary, series_cols)
n_series = summary["series"].nunique()
if n_series > 10:
    st.warning(f"Đang có {n_series} nhóm trên cùng biểu đồ, khó đọc. Hãy lọc bớt điều kiện ở trên.")

# --- KPI --------------------------------------------------------------------
kpi = st.columns(4)
if table.has_rate:
    rates = sorted(summary["rate"].dropna().unique())
    kpi[0].metric("Số mức rate", len(rates), f"{rates[0]:g}% → {rates[-1]:g}%")
kpi[1].metric("Số nhóm điều kiện", n_series)
n_max = summary["n"].max() if "n" in summary else None
kpi[2].metric("Số seed / điểm", "—" if pd.isna(n_max) else int(n_max))
if "asr" in summary and summary["asr"].notna().any():
    top = summary.loc[summary["asr"].idxmax()]
    kpi[3].metric("ASR cao nhất", f"{top['asr']:.2f}%",
                  f"rate {top['rate']:g}%" if pd.notna(top["rate"]) else None, delta_color="off")

tab_rate, tab_trade, tab_trigger, tab_seed, tab_data = st.tabs([
    "ASR & Clean Accuracy theo rate", "Đánh đổi ASR – CA", "Trigger (size / position)",
    "Phân tán theo seed", "Dữ liệu & tải về",
])

# --- Tab 1 ------------------------------------------------------------------
with tab_rate:
    if not table.has_rate:
        st.info("File không có cột poisoning rate nên không vẽ được biểu đồ theo rate.")
    else:
        has_std = any(f"{m}_std" in summary and summary[f"{m}_std"].notna().any() for m in table.metrics)
        o = st.columns(4)
        show_error = o[0].checkbox("Error bar (± std)", value=has_std, disabled=not has_std,
                                   help="Chỉ có khi file có nhiều seed hoặc cột std.")
        category_x = o[1].checkbox("Trục X đều khoảng", value=False,
                                   help="Dùng khi các mức rate cách nhau không đều (0, 1, 2, 5, 10, 20, 30, 40).")
        zoom_ca = o[2].checkbox("Zoom trục Y của Clean Acc", value=True,
                                help="Bỏ chọn để hiển thị đủ thang 0–100%.")
        with_f1 = o[3].checkbox("Thêm F1", value=False, disabled="f1" not in table.metrics)
        panels = []
        if "asr" in table.metrics:
            panels.append({"y": "asr", "std": "asr_std", "title": "ASR (%)", "zoom": False})
        if "ca" in table.metrics:
            panels.append({"y": "ca", "std": "ca_std", "title": "Clean Accuracy (%)", "zoom": zoom_ca})
        if with_f1 and "f1" in table.metrics:
            panels.append({"y": "f1", "std": "f1_std", "title": "F1 (%)", "zoom": zoom_ca})
        fig = charts.rate_panels(summary, "series", panels, category_x=category_x, show_error=show_error)
        st.plotly_chart(fig, width="stretch", config=charts.PLOT_CONFIG)
        if show_error:
            st.caption("Chấm = mean giữa các seed trong cùng điều kiện; thanh sai số = ± 1 độ lệch chuẩn (std).")
        if zoom_ca and "ca" in table.metrics:
            st.caption("Trục Y của Clean Accuracy đang được zoom vào khoảng dữ liệu; "
                       "chênh lệch nhỏ trông lớn hơn thực tế.")

        if {"asr", "ca"} <= set(summary.columns):
            st.markdown("##### Rate tối thiểu để tấn công đạt hiệu quả")
            threshold = st.slider("Ngưỡng ASR (%)", 50, 100, 90, 5)
            st.dataframe(minimal_rate_for_asr(summary, "series", threshold).round(2),
                         width="stretch", hide_index=True)
            st.caption("Rỗng (NaN) = chưa đạt ngưỡng ở mọi rate đã thử. Mức giảm Clean Accuracy "
                       "cần có dòng rate = 0 cùng điều kiện.")

# --- Tab 2 ------------------------------------------------------------------
with tab_trade:
    if {"asr", "ca"} <= set(summary.columns):
        st.plotly_chart(charts.tradeoff_figure(summary, "series"), width="stretch",
                        config=charts.PLOT_CONFIG)
        st.caption("Mỗi điểm là một mức poisoning rate (nhãn trên điểm). Điểm lý tưởng với kẻ tấn công "
                   "nằm ở góc trên bên phải: ASR cao mà Clean Accuracy gần như không giảm.")
    else:
        st.info("Cần cả ASR và Clean Accuracy trong file để vẽ biểu đồ đánh đổi.")

# --- Tab 3 ------------------------------------------------------------------
with tab_trigger:
    factors = [c for c in ("trigger_size", "trigger_position") if c in summary and summary[c].nunique() > 1]
    if not factors:
        st.info("File này không thay đổi trigger size hay position. Các thí nghiệm theo protocol "
                "(cố định rate, thay đổi một yếu tố trigger) nằm ở file riêng — chọn file khác ở phía trên.")
    else:
        metric_options = [m for m in ("asr", "ca", "f1") if m in table.metrics]
        c1, c2, c3 = st.columns(3)
        metric = c1.selectbox("Metric", metric_options, format_func=METRIC_TITLES.get, key="trg_metric")
        factor = c2.selectbox("Yếu tố trên trục X", factors, format_func=condition_title, key="trg_factor")
        rate_choices = sorted(summary["rate"].dropna().unique().tolist()) if table.has_rate else []
        data = summary
        if rate_choices:
            counts = summary.groupby("rate").size()
            rate = c3.selectbox("Poisoning rate", rate_choices,
                                index=rate_choices.index(counts.idxmax()),
                                format_func=lambda v: f"{v:g}%", key="trg_rate")
            data = summary[summary["rate"] == rate]
        other = [c for c in series_cols if c != factor and c in data and data[c].nunique(dropna=False) > 1]
        data = data.copy()
        data["group"] = add_series_label(data, other)
        std_col = f"{metric}_std"
        fig = charts.bar_figure(
            data, factor, metric, series="group" if other else None,
            y_std=std_col if std_col in data and data[std_col].notna().any() else None,
            y_kind="percent", x_title=condition_title(factor), y_title=f"{METRIC_TITLES[metric]} (%)",
        )
        st.plotly_chart(fig, width="stretch", config=charts.PLOT_CONFIG)
        st.caption("Theo protocol, chỉ thay đổi một yếu tố tại một thời điểm; các cột còn lại giữ cố định "
                   "hoặc hiển thị thành nhóm riêng.")

        if {"trigger_size"} <= set(summary.columns) and len(rate_choices) > 1 \
                and summary["trigger_size"].nunique() > 1:
            st.markdown("##### Heatmap trigger size × poisoning rate")
            rest = [c for c in series_cols if c != "trigger_size" and summary[c].nunique(dropna=False) > 1]
            heat = summary.copy()
            heat["group"] = add_series_label(heat, rest)
            group = st.selectbox("Nhóm", natural_sort(heat["group"].unique().tolist()), key="heat_group")
            heat = heat[heat["group"] == group].dropna(subset=["rate", metric])
            pivot = heat.pivot_table(index="trigger_size", columns="rate", values=metric, aggfunc="first")
            pivot = pivot.loc[natural_sort(pivot.index.tolist())]
            pivot.columns = [f"{c:g}%" for c in pivot.columns]
            pivot.index = [f"{v}px" if str(v).replace('.', '').isdigit() else v for v in pivot.index]
            st.plotly_chart(
                charts.heatmap_figure(pivot, x_title="Poisoning rate", y_title="Trigger size",
                                      z_title=METRIC_TITLES[metric]),
                width="stretch", config=charts.PLOT_CONFIG)

# --- Tab 4 ------------------------------------------------------------------
with tab_seed:
    if table.kind != "run" or "seed" not in frame or frame["seed"].nunique() < 2 or not table.has_rate:
        st.info("Biểu đồ phân tán cần file per-run có cột seed (≥ 2 seed) và cột rate. "
                "File đã tổng hợp mean/std chỉ có thể hiển thị std ở các tab khác.")
    else:
        raw_view = frame.copy()
        raw_view["series"] = add_series_label(raw_view, series_cols)
        metric = st.selectbox("Metric", [m for m in ("asr", "ca", "f1") if m in table.metrics],
                              format_func=METRIC_TITLES.get, key="seed_metric")
        st.plotly_chart(
            charts.seed_box_figure(raw_view, metric, "series", y_title=f"{METRIC_TITLES[metric]} (%)"),
            width="stretch", config=charts.PLOT_CONFIG)
        st.caption("Mỗi chấm là một seed. Hộp càng hẹp thì kết quả càng ổn định giữa các lần chạy.")

# --- Tab 5 ------------------------------------------------------------------
with tab_data:
    st.markdown("##### Bảng tổng hợp (đơn vị %)")
    shown = summary.drop(columns=["series"]).round(3)
    st.dataframe(shown, width="stretch", hide_index=True)
    st.download_button("Tải bảng tổng hợp (CSV)", shown.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"{path.stem}_summary.csv", mime="text/csv")
    with st.expander("Dữ liệu gốc"):
        st.dataframe(raw, width="stretch", hide_index=True)
