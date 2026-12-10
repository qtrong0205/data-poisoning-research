import pandas as pd
import streamlit as st

from demo.analysis.loss_based_filtering import ELF_SCENARIO_INFO, get_elf_scenario_info


def show_prediction(title, prediction, class_names):
    st.subheader(title)
    if not prediction:
        st.info("Không có kết quả dự đoán.")
        return
    first = prediction[0]
    name = class_names.get(first["class_idx"], f"Class {first['class_idx']}")
    st.metric("Top prediction", name, f"{first['confidence']:.2%}")
    frame = pd.DataFrame([
        {
            "Rank": i + 1,
            "Class": class_names.get(item["class_idx"], f"Class {item['class_idx']}"),
            "Confidence": item["confidence"],
        }
        for i, item in enumerate(prediction)
    ])
    st.dataframe(frame.style.format({"Confidence": "{:.2%}"}), width="stretch", hide_index=True)


def show_metric_columns(df: pd.DataFrame, candidates: tuple[str, ...]):
    columns = [c for c in df.columns if c.lower() in {x.lower() for x in candidates}]
    if columns:
        st.dataframe(df[columns], width="stretch", hide_index=True)


def render_elf_naming_notice(*, context: str = "defense", expanded: bool = True) -> None:
    """Hiển thị khối cảnh báo & bảng đối chiếu tránh nhầm lẫn mã E-LF* giữa Label Flipping và Loss-based Filtering."""
    badge_html = """
    <div style="
        border-left: 5px solid #D55E00;
        background: rgba(213, 94, 0, 0.08);
        padding: 12px 16px;
        border-radius: 6px;
        margin-bottom: 10px;
        line-height: 1.55;
    ">
        <div style="font-weight: 700; font-size: 0.98rem; margin-bottom: 6px;">
            ⚠️ Lưu ý quan trọng về quy ước đặt tên thí nghiệm <code>E-LF*</code> (Tránh nhầm lẫn Attack vs Defense)
        </div>
        <div style="font-size: 0.92rem;">
            Hiện tại cả <b>Label Flipping</b> (tấn công) và <b>Loss-based Filtering</b> (phòng thủ) đều có chữ cái đầu
            <code>L-F</code>, đồng thời thư mục kết quả phòng thủ
            <code>results/defenses/loss-based_filtering/</code> đang dùng lại mã <code>E-LF1</code>, <code>E-LF2</code>, <code>E-LF3</code>:
            <ul style="margin: 6px 0 4px 18px; padding: 0;">
                <li>
                    <span style="background:#D55E00;color:#fff;padding:2px 7px;border-radius:4px;font-weight:600;font-size:0.82rem;">
                        ⚔️ ATTACK · Label Flipping
                    </span>
                    &nbsp;<code>results/label_flipping/E-LF*</code>: Kết quả <b>mô hình bị tấn công lật nhãn</b> gốc.
                </li>
                <li style="margin-top:4px;">
                    <span style="background:#0072B2;color:#fff;padding:2px 7px;border-radius:4px;font-weight:600;font-size:0.82rem;">
                        🛡️ DEFENSE · Loss-based Filtering
                    </span>
                    &nbsp;<code>results/defenses/loss-based_filtering/E-LF*</code>: Kết quả <b>pipeline phòng thủ lọc mẫu &amp; huấn luyện lại</b>
                    được áp dụng <i>để phòng thủ trên kịch bản tấn công <code>E-LF*</code> tương ứng</i>
                    (<code>E-LF*</code> ở đây chỉ <b>đối tượng bị tấn công đem ra phòng thủ</b>, không phải viết tắt tên thuật toán phòng thủ).
                </li>
            </ul>
        </div>
    </div>
    """
    st.markdown(badge_html, unsafe_allow_html=True)

    label = (
        "Bảng đối chiếu mã E-LF1 / E-LF2 / E-LF3 giữa Tấn công (Label Flipping) và Phòng thủ (Loss-based Filtering)"
    )
    with st.expander(label, expanded=expanded):
        mapping_rows = [
            {
                "Mã gốc trong thư mục / CSV": code,
                "Ý nghĩa ở nhánh Attack (results/label_flipping/)": info["attack_badge"],
                "Ý nghĩa ở nhánh Defense (results/defenses/loss-based_filtering/)": info["defense_badge"],
                "Phạm vi & cấu hình kịch bản gốc": info["scope_note"],
            }
            for code, info in ELF_SCENARIO_INFO.items()
        ]
        st.dataframe(pd.DataFrame(mapping_rows), width="stretch", hide_index=True)
        if context == "attack":
            st.caption(
                "Trang này chỉ nạp dữ liệu từ nhánh ATTACK (`results/label_flipping/`). "
                "Các file `E-LF*` thuộc nhánh phòng thủ `results/defenses/loss-based_filtering/` đã được tách riêng sang trang **Loss-based Filtering Defense**."
            )
        elif context == "defense":
            st.caption(
                "Mọi biểu đồ và bảng dưới đây đều gắn nhãn `🛡️ LBF ← Attack E-LF*` để thể hiện rõ đây là kết quả phòng thủ Loss-based Filtering áp dụng lên từng kịch bản tấn công Label Flipping."
            )


def render_run_context_badges(exp_code: str, rate_pct: float, seed: int, detector_method: str = "KNN") -> None:
    """Hiển thị dải nhãn ngữ cảnh cho một lần chạy phòng thủ cụ thể."""
    info = get_elf_scenario_info(exp_code)
    html = f"""
    <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:6px 0 12px 0;">
        <span style="background:#0072B2;color:#fff;padding:4px 10px;border-radius:999px;font-size:0.84rem;font-weight:600;">
            🛡️ Pipeline: Loss-based Filtering Defense
        </span>
        <span style="background:#009E73;color:#fff;padding:4px 10px;border-radius:999px;font-size:0.84rem;font-weight:600;">
            🔍 Detector chính: {detector_method} (kèm đối chiếu Loss Score)
        </span>
        <span style="background:#D55E00;color:#fff;padding:4px 10px;border-radius:999px;font-size:0.84rem;font-weight:600;">
            🎯 Đối tượng phòng thủ: Attack {info['code']} · {info['attack_short']}
        </span>
        <span style="background:rgba(128,128,128,0.18);padding:4px 10px;border-radius:999px;font-size:0.84rem;font-weight:600;">
            Poisoning Rate: {rate_pct:g}% · Seed: {seed}
        </span>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)
