import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from demo.analysis.label_flipping import (
    condition_columns,
    group_candidates,
    is_aggregated_result,
    is_evaluation_result,
    is_label_flipping_path,
    is_rate_column,
    matching_std_column,
    metric_columns,
    normalize_column_name,
    preferred_group,
    preferred_metric,
    preferred_x,
    result_kind,
    sort_chart_data,
    x_candidates,
)
from demo import charts
from demo.analysis.common import scale_kind
from demo.analysis.loss_based_filtering import get_elf_scenario_info
from demo.components import render_elf_naming_notice
from demo.config import PROJECT_ROOT
from demo.core.cloud_storage import ensure_cloud_data_or_stop
from demo.core.results_loader import discover_result_files, read_result

ensure_cloud_data_or_stop()


st.title("⚔️ Label Flipping Attack — Analysis")
st.write(
    "Phân tích các kết quả **tấn công Label Flipping** có sẵn (`results/label_flipping/`). "
    "Trang chỉ hiển thị CSV chứa metric đánh giá của nhánh tấn công, không dùng manifest đầu vào "
    "và không trộn lẫn với CSV `E-LF*` thuộc nhánh phòng thủ Loss-based Filtering."
)
render_elf_naming_notice(context="attack", expanded=False)


def discover_label_flipping_files():
    tables = []
    skipped = []
    errors = []

    for path in discover_result_files():
        if path.suffix.lower() != ".csv" or not is_label_flipping_path(path):
            continue
        if "manifest" in path.name.lower():
            skipped.append(f"{path}: manifest đầu vào")
            continue
        try:
            frame = read_result(path)
        except Exception as exc:
            errors.append(f"{path}: {exc}")
            continue
        if not isinstance(frame, pd.DataFrame) or not is_evaluation_result(frame):
            skipped.append(f"{path}: không có cột metric đánh giá numeric")
            continue
        tables.append((path, frame))

    tables.sort(key=lambda item: str(item[0]).lower())
    return tables, skipped, errors


def path_label(path: Path) -> str:
    try:
        relative = path.relative_to(PROJECT_ROOT)
    except ValueError:
        relative = path
    kind = result_kind(next(frame for candidate, frame in result_tables if candidate == path))
    return f"⚔️ [ATTACK · Label Flipping | {kind}] {relative}"


result_tables, skipped_files, discovery_errors = discover_label_flipping_files()

if discovery_errors:
    with st.expander("CSV không đọc được", expanded=False):
        for error in discovery_errors:
            st.error(error)

if skipped_files:
    with st.expander("CSV bị bỏ qua", expanded=False):
        for skipped in skipped_files:
            st.caption(skipped)

if not result_tables:
    st.warning(
        "Không tìm thấy CSV kết quả Label Flipping có metric đánh giá. "
        "Hãy kiểm tra RESULTS_ROOTS trong demo/config.py."
    )
    st.stop()

file_options = {
    path_label(path): (path, frame)
    for path, frame in result_tables
}
selected_label = st.selectbox("Chọn file kết quả", options=list(file_options))
selected_path, source_df = file_options[selected_label]
df = source_df.copy()

st.caption(f"File: {selected_path}")
col1, col2, col3 = st.columns(3)
col1.metric("Số records", len(df))
col2.metric("Số columns", len(df.columns))
col3.metric("Loại dữ liệu", result_kind(df))

with st.expander("Xem dữ liệu CSV", expanded=False):
    st.dataframe(df, width="stretch", hide_index=True)

st.divider()
st.subheader("Điều kiện thí nghiệm")

experiment_columns = [
    column
    for column in condition_columns(df)
    if normalize_column_name(column) in {"experiment", "experiment_id"}
]
filtered_df = df.copy()
for column in experiment_columns:
    values = sorted(filtered_df[column].dropna().unique().tolist(), key=str)
    if len(values) <= 1:
        continue
    default_values = values[:1]
    selected_values = st.multiselect(
        f"Lọc {column} (mặc định chọn một kịch bản tấn công Label Flipping)",
        options=values,
        default=default_values,
        format_func=lambda v: get_elf_scenario_info(str(v))["attack_badge"] if str(v).upper().startswith("E-LF") else str(v),
        key=f"lf_filter_{selected_path}_{column}",
    )
    if not selected_values:
        filtered_df = filtered_df.iloc[0:0]
        st.info(f"Hãy chọn ít nhất một giá trị cho {column}.")
        break
    filtered_df = filtered_df[filtered_df[column].isin(selected_values)]

if len(experiment_columns) == 0:
    st.caption("File chỉ chứa một điều kiện experiment hoặc không có cột experiment.")
elif not filtered_df.empty:
    st.caption(
        f"Đang phân tích {len(filtered_df)} record sau khi lọc; "
        "có thể chọn nhiều experiment để so sánh nếu các điểm không bị trùng điều kiện."
    )

st.divider()
st.subheader("Metric Analysis")

available_metrics = metric_columns(filtered_df)
if not available_metrics:
    st.info("Không có metric numeric trong dữ liệu đã chọn.")
else:
    default_metric = preferred_metric(available_metrics, filtered_df)
    metric = st.selectbox(
        "Chọn metric",
        options=available_metrics,
        index=available_metrics.index(default_metric),
    )

    st.subheader("Metric Visualization")
    x_options = x_candidates(filtered_df, metric)
    if not x_options:
        st.info("Không tìm thấy biến thí nghiệm hoặc phân loại phù hợp làm trục X.")
    else:
        default_x = preferred_x(x_options, filtered_df)
        x_column = st.selectbox(
            "Trục X",
            options=x_options,
            index=x_options.index(default_x),
        )

        group_options = group_candidates(filtered_df, x_column)
        group_label = "Không phân nhóm"
        selected_group = None
        if group_options:
            default_group = preferred_group(group_options, filtered_df, x_column)
            group_choices = ["Không phân nhóm"] + group_options
            default_index = (
                group_choices.index(default_group)
                if default_group is not None
                else 0
            )
            group_label = st.selectbox(
                "Phân biệt các nhóm (tùy chọn)",
                options=group_choices,
                index=default_index,
            )
            if group_label != "Không phân nhóm":
                selected_group = group_label
        else:
            st.selectbox(
                "Phân biệt các nhóm (tùy chọn)",
                options=["Không phân nhóm"],
                index=0,
            )

        if filtered_df.empty:
            st.warning("Không có record sau khi lọc điều kiện thí nghiệm.")
        else:
            std_column = matching_std_column(metric, filtered_df)
            chart_columns = [x_column, metric]
            if std_column is not None:
                chart_columns.append(std_column)
            if selected_group is not None:
                chart_columns.append(selected_group)
            chart_df = filtered_df[chart_columns].copy()
            if is_rate_column(x_column):
                chart_df[x_column] = pd.to_numeric(chart_df[x_column], errors="coerce")
            chart_df[metric] = pd.to_numeric(chart_df[metric], errors="coerce")
            chart_df = chart_df.dropna(subset=[x_column, metric])

            if chart_df.empty:
                st.warning("Không có dữ liệu numeric hợp lệ để vẽ biểu đồ.")
            else:
                key_columns = [x_column]
                if selected_group is not None:
                    key_columns.append(selected_group)
                duplicate_mask = chart_df.duplicated(key_columns, keep=False)
                if duplicate_mask.any() and std_column is None:
                    if st.checkbox(
                        "Gộp các record trùng thành mean ± std",
                        value=False,
                        help="Chỉ gộp các record có cùng giá trị trục X và nhóm đang chọn "
                        "(thường là các seed). Hãy lọc experiment/strategy trước để không trộn điều kiện.",
                    ):
                        grouped = chart_df.groupby(key_columns, dropna=False)[metric]
                        chart_df = grouped.mean().reset_index()
                        chart_df["std"] = grouped.std(ddof=1).values
                        std_column = "std"
                        duplicate_mask = chart_df.duplicated(key_columns, keep=False)
                        st.caption(
                            f"Đang hiển thị mean ± std của {int(grouped.size().max())} record mỗi điểm."
                        )
                if duplicate_mask.any():
                    st.warning(
                        "Có nhiều record cho cùng điều kiện trên biểu đồ. "
                        "Trang không tự lấy mean; hãy lọc experiment hoặc chọn "
                        "biến phân nhóm phù hợp (ví dụ seed)."
                    )
                    st.dataframe(
                        chart_df.loc[duplicate_mask].head(100),
                        width="stretch",
                        hide_index=True,
                    )
                else:
                    chart_df = sort_chart_data(chart_df, x_column, metric)
                    y_kind = scale_kind(chart_df[metric], metric)
                    std_arg = std_column if std_column in chart_df.columns else None
                    x_is_rate = is_rate_column(x_column)
                    if x_is_rate:
                        zoom_y = st.checkbox(
                            "Zoom trục Y vào khoảng dữ liệu",
                            value=False,
                            help="Mặc định hiển thị đủ thang 0–100% để không phóng đại chênh lệch.",
                        )
                        fig = charts.line_figure(
                            chart_df, x_column, metric,
                            series=selected_group, y_std=std_arg,
                            x_kind=scale_kind(chart_df[x_column], x_column), y_kind=y_kind,
                            x_title=x_column, y_title=metric, zoom_y=zoom_y,
                            title=f"{metric} theo {x_column}",
                        )
                        st.caption(
                            "Mỗi điểm là một record gốc từ CSV, không gộp. "
                            + ("Thanh sai số lấy từ cột std trong file." if std_arg else "")
                        )
                    elif selected_group is None and chart_df[x_column].nunique() > 12:
                        fig = charts.hbar_figure(
                            chart_df, x_column, metric, std=std_arg, value_kind=y_kind,
                            ascending="drop" not in metric.lower(), value_title=metric,
                            title=f"{metric} theo {x_column}",
                        )
                        st.caption("Các lớp được sắp theo giá trị metric, không theo chữ cái.")
                    else:
                        fig = charts.bar_figure(
                            chart_df, x_column, metric,
                            series=selected_group, y_std=std_arg, y_kind=y_kind,
                            x_title=x_column, y_title=metric,
                            title=f"{metric} theo {x_column}",
                        )
                    st.plotly_chart(fig, width="stretch", config=charts.PLOT_CONFIG)

                    strategy_column = next(
                        (
                            column
                            for column in filtered_df.columns
                            if normalize_column_name(column) == "strategy"
                        ),
                        None,
                    )
                    effective_rate_column = next(
                        (
                            column
                            for column in filtered_df.columns
                            if normalize_column_name(column) == "effective_rate"
                        ),
                        None,
                    )
                    if (
                        selected_group == strategy_column
                        and effective_rate_column is not None
                        and filtered_df[strategy_column].nunique(dropna=True) > 1
                    ):
                        st.info(
                            "Rate là tỷ lệ cấu hình; với targeted flipping, "
                            "denominator có thể khác random. effective_rate "
                            "trong CSV thể hiện tỷ lệ mẫu thực sự bị lật."
                        )

    st.divider()
    st.subheader("Descriptive Statistics")
    st.write(f"Metric đang chọn: **{metric}**")

    if filtered_df.empty:
        st.info("Không có dữ liệu để thống kê sau khi lọc.")
    elif is_aggregated_result(filtered_df):
        std_column = matching_std_column(metric, filtered_df)
        display_columns = []
        rate_column = next(
            (column for column in filtered_df.columns if is_rate_column(column)),
            None,
        )
        if rate_column is not None:
            display_columns.append(rate_column)
        seed_count_column = next(
            (
                column
                for column in filtered_df.columns
                if normalize_column_name(column) == "n_seeds"
            ),
            None,
        )
        if seed_count_column is not None:
            display_columns.append(seed_count_column)
        display_columns.append(metric)
        if std_column is not None:
            display_columns.append(std_column)
        statistics_df = filtered_df[display_columns].copy()
        if rate_column is not None:
            statistics_df[rate_column] = pd.to_numeric(
                statistics_df[rate_column], errors="coerce"
            )
            statistics_df = statistics_df.sort_values(rate_column, kind="stable")
        st.caption(
            "Đây là dữ liệu đã tổng hợp; mean/std hiển thị nguyên trạng từ CSV, "
            "không được tính lại."
        )
        st.dataframe(statistics_df, width="stretch", hide_index=True)
    else:
        seed_column = next(
            (
                column
                for column in filtered_df.columns
                if normalize_column_name(column) in {"seed", "run_seed"}
            ),
            None,
        )
        rate_column = next(
            (column for column in filtered_df.columns if is_rate_column(column)),
            None,
        )
        seed_summary = False

        if (
            seed_column is not None
            and rate_column is not None
            and filtered_df[seed_column].nunique(dropna=True) > 1
        ):
            dimensions = [
                column
                for column in x_candidates(filtered_df, metric)
                if column != rate_column
                and normalize_column_name(column) not in {"seed", "run_seed"}
            ]
            keys = [rate_column] + dimensions
            if not filtered_df.duplicated(keys + [seed_column]).any():
                summary = (
                    filtered_df.groupby(keys, dropna=False)[metric]
                    .agg(n_seeds="count", mean="mean", std="std")
                    .reset_index()
                )
                summary[rate_column] = pd.to_numeric(
                    summary[rate_column], errors="coerce"
                )
                summary = summary.sort_values(rate_column, kind="stable")
                st.caption(
                    "Thống kê được tính riêng theo rate và các điều kiện khác, "
                    "chỉ tổng hợp các seed tương ứng trong cùng điều kiện."
                )
                st.dataframe(summary, width="stretch", hide_index=True)
                seed_summary = True

        if not seed_summary:
            display_columns = []
            if rate_column is not None:
                display_columns.append(rate_column)
            if seed_column is not None:
                display_columns.append(seed_column)
            for column in (x_column, selected_group):
                if column is not None and column not in display_columns:
                    display_columns.append(column)
            if metric not in display_columns:
                display_columns.append(metric)
            st.caption(
                "Hiển thị giá trị theo từng record/điều kiện. Không gộp các rate "
                "hoặc điều kiện thí nghiệm khác nhau."
            )
            st.dataframe(
                filtered_df[display_columns],
                width="stretch",
                hide_index=True,
            )

st.divider()
st.subheader("Export")
csv_data = df.to_csv(index=False).encode("utf-8-sig")
st.download_button(
    label="Download selected result CSV",
    data=csv_data,
    file_name=selected_path.name,
    mime="text/csv",
)
