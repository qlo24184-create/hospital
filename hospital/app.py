from datetime import datetime
import math
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="智慧醫療 AI 測試與監測平台",
    page_icon="🏥",
    layout="wide",
)

if "show_kpi" not in st.session_state:
    st.session_state.show_kpi = False

if "clinical_df" not in st.session_state:
    st.session_state.clinical_df = pd.DataFrame(
        [
            {"原始姓名": "病人_001", "身分證號": "A12345001", "去識別化ID": "ANON-10482", "科別": "內科", "資料模態": "臨床結構化數據", "年齡層": "60-74歲", "缺失率(%)": 1.5, "預測風險分數": 0.78, "資料不出院合規": "符合（地端NAS/GPU）"},
            {"原始姓名": "病人_002", "身分證號": "A12345002", "去識別化ID": "ANON-29301", "科別": "急診", "資料模態": "胸腔影像(DICOM)", "年齡層": "75歲以上", "缺失率(%)": 0.0, "預測風險分數": 0.86, "資料不出院合規": "符合（地端NAS/GPU）"},
            {"原始姓名": "病人_003", "身分證號": "A12345003", "去識別化ID": "ANON-48192", "科別": "復健科", "資料模態": "門診語音(ASR)", "年齡層": "75歲以上", "缺失率(%)": 4.2, "預測風險分數": 0.62, "資料不出院合規": "符合（地端NAS/GPU）"},
            {"原始姓名": "病人_004", "身分證號": "A12345004", "去識別化ID": "ANON-55910", "科別": "外科", "資料模態": "臨床結構化數據", "年齡層": "40-59歲", "缺失率(%)": 2.0, "預測風險分數": 0.24, "資料不出院合規": "符合（地端NAS/GPU）"},
            {"原始姓名": "病人_005", "身分證號": "A12345005", "去識別化ID": "ANON-67214", "科別": "家醫科", "資料模態": "門診語音(ASR)", "年齡層": "60-74歲", "缺失率(%)": 3.1, "預測風險分數": 0.41, "資料不出院合規": "符合（地端NAS/GPU）"},
            {"原始姓名": "病人_006", "身分證號": "A12345006", "去識別化ID": "ANON-73829", "科別": "內科", "資料模態": "胸腔影像(DICOM)", "年齡層": "75歲以上", "缺失率(%)": 1.0, "預測風險分數": 0.74, "資料不出院合規": "符合（地端NAS/GPU）"},
            {"原始姓名": "病人_007", "身分證號": "A12345007", "去識別化ID": "ANON-81044", "科別": "急診", "資料模態": "臨床結構化數據", "年齡層": "40-59歲", "缺失率(%)": 6.5, "預測風險分數": 0.53, "資料不出院合規": "符合（地端NAS/GPU）"},
            {"原始姓名": "病人_008", "身分證號": "A12345008", "去識別化ID": "ANON-90218", "科別": "復健科", "資料模態": "臨床結構化數據", "年齡層": "60-74歲", "缺失率(%)": 2.8, "預測風險分數": 0.35, "資料不出院合規": "符合（地端NAS/GPU）"},
            {"原始姓名": "病人_009", "身分證號": "A12345009", "去識別化ID": "ANON-34912", "科別": "外科", "資料模態": "胸腔影像(DICOM)", "年齡層": "60-74歲", "缺失率(%)": 8.4, "預測風險分數": 0.49, "資料不出院合規": "符合（地端NAS/GPU）"},
            {"原始姓名": "病人_010", "身分證號": "A12345010", "去識別化ID": "ANON-61503", "科別": "家醫科", "資料模態": "臨床結構化數據", "年齡層": "40-59歲", "缺失率(%)": 0.5, "預測風險分數": 0.19, "資料不出院合規": "符合（地端NAS/GPU）"},
        ]
    )

if "rag_docs" not in st.session_state:
    st.session_state.rag_docs = [
        {"title": "《院內吞嚥與營養照護指引》Sec 3.2", "score": 0.94},
        {"title": "《高齡住院病人吸入性肺炎預防規範》Sec 2.1", "score": 0.89},
        {"title": "《IDDSI 質地調整飲食臨床實務手冊》Sec 4.5", "score": 0.85},
        {"title": "《跨團隊言語治療與營養會診標準作業程序》", "score": 0.79},
        {"title": "《出院準備服務與居家照護衛教指引》", "score": 0.74},
        {"title": "《急性期營養不良篩檢與追蹤指標》", "score": 0.71},
    ]

if "gpu_nodes" not in st.session_state:
    st.session_state.gpu_nodes = [
        {"節點": "OnPrem-GPU-01", "硬體": "NVIDIA A100 80GB", "VRAM(%)": 78, "算力(%)": 84, "掛載模型": "RAG-Clinical-v2.3 + ASR-Whisper", "狀態": "運行中"},
        {"節點": "OnPrem-GPU-02", "硬體": "NVIDIA L40S 48GB", "VRAM(%)": 54, "算力(%)": 61, "掛載模型": "VLM-ChestXray-v1.4", "狀態": "運行中"},
        {"節點": "OnPrem-GPU-03", "硬體": "NVIDIA L40S 48GB", "VRAM(%)": 22, "算力(%)": 18, "掛載模型": "Tabular-Risk-XGB-v3.1", "狀態": "待命/批次訓練"},
    ]

if "audit_logs" not in st.session_state:
    st.session_state.audit_logs = pd.DataFrame(
        [
            {"時間": "2026-12-06 09:15", "科別 / 模組": "資訊室｜HIS介接", "驗證項目": "HIS 病歷欄位介接整合測試", "結果": "通過", "處置 / 備註": "欄位型別與空值處理符合規格，已存檔保存紀錄"},
            {"時間": "2026-12-06 10:40", "科別 / 模組": "營養科｜臨床RAG", "驗證項目": "RAG 檢索延遲與臨床指引引用準確度驗證", "結果": "通過", "處置 / 備註": "P95 延遲 190 ms，指引段落命中率 94%"},
            {"時間": "2026-12-06 11:20", "科別 / 模組": "內科部｜風險預測", "驗證項目": "上線後高齡族群分數漂移監測（W3 觀察）", "結果": "觀察中", "處置 / 備註": "排程每週比對資料分佈，已完成閾值再校正準備"},
        ]
    )

with st.sidebar:
    st.title("🏥 智慧醫療 AI 測試台")
    st.caption("Streamlit 作品集展示版")
    env_mode = st.selectbox("執行環境（地端內網模擬）", ["院內測試環境 (Staging)", "地端正式監測 (Production-Local)"])
    model_ver = st.selectbox("目前比對模型版本", ["v2.3.0-clinical-rag", "v2.2.1-clinical-rag", "v3.1.0-risk-predictor"])
    deid_enabled = st.toggle("啟用個資去識別化遮罩", value=True)
    st.divider()
    st.info("🔒 **資料不出院安全邊界**\n\n所有醫療影像（DICOM）、語音（ASR）與臨床結構化資料均於院內專屬網段與地端 GPU 節點運算，零外部雲端傳輸。")

st.title("智慧醫療 AI 系統開發、介接與安全監測平台")
st.markdown("整合**多模態資料前處理與去識別化**、**LLM / VLM / ASR / RAG 推論沙盒**、**HIS / PACS / NAS 拓撲與地端 GPU 儀表**，以及**臨床安全與公平性偏誤視覺化監測**。")

if st.button("👁️ 顯示系統總覽 KPI 指標卡片" if not st.session_state.show_kpi else "🙈 隱藏系統總覽 KPI 指標卡片"):
    st.session_state.show_kpi = not st.session_state.show_kpi

if st.session_state.show_kpi:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("模型推論準確率（驗證集）", "92.4%", "+1.8% 較前版提升")
    k2.metric("平均端到端推論延遲", "185 ms", "-24 ms 推論加速")
    k3.metric("地端 GPU 整體算力負載", "54.3%", "3 台地端節點在線")
    k4.metric("去識別化與資安合規率", "100%", "資料不出院稽核通過")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "模組 1｜醫療資料工程與去識別化",
        "模組 2｜LLM / RAG / ASR 與預測沙盒",
        "模組 3｜院內系統介接與 GPU 調度",
        "模組 4｜測試驗證與上線偏誤監測",
    ]
)

with tab1:
    st.subheader("醫療資料工程：多模態分佈、去識別化管線與品質查核")

    dept_options = [
        "內科部（一般/胸腔/心臟/腎臟/感染）",
        "外科部（一般/胸腔/神經/骨科/泌尿）",
        "急診醫學部",
        "影像醫學部",
        "復健科",
        "營養科",
        "護理部",
        "藥劑部",
        "家庭醫學科",
        "婦產科",
        "小兒科",
        "精神醫學科",
        "重症醫學部（ICU）",
        "檢驗醫學科",
        "＋ 其他科別 / 單位（自行輸入）",
    ]

    with st.expander("📥 各單位訓練影像與臨床資料集匯入區（自動套用去識別化）", expanded=True):
        c1, c2, c3 = st.columns(3)
        selected_dept = c1.selectbox("提供資料單位（科別）", dept_options)
        if selected_dept == "＋ 其他科別 / 單位（自行輸入）":
            custom_dept = c1.text_input("請輸入科別或單位名稱", placeholder="例如：社區醫學部、癌症中心")
            upload_dept = custom_dept.strip() or "其他單位"
        else:
            upload_dept = selected_dept

        upload_mod = c2.selectbox("資料模態類型", ["胸腔影像(DICOM)", "臨床結構化數據", "門診語音(ASR)"])
        upload_tag = c3.text_input("預設標註任務標籤", value="肺炎浸潤篩檢 / 異常標註")

        uploaded_files = st.file_uploader(
            "選擇本機訓練影像或資料檔（支援 .dcm, .png, .jpg, .csv, .xlsx, .wav, .mp3）",
            type=["dcm", "png", "jpg", "jpeg", "csv", "xlsx", "wav", "mp3"],
            accept_multiple_files=True,
        )
        if uploaded_files and st.button("確認匯入並套用去識別化"):
            new_rows = []
            for idx, f in enumerate(uploaded_files, start=1):
                anon_id = f"ANON-{np.random.randint(10000, 99999)}"
                new_rows.append(
                    {
                        "原始姓名": f"匯入_{f.name[:10]}",
                        "身分證號": f"IMP2026{len(st.session_state.clinical_df) + idx:03d}",
                        "去識別化ID": anon_id,
                        "科別": upload_dept,
                        "資料模態": upload_mod,
                        "年齡層": "60-74歲",
                        "缺失率(%)": 0.0,
                        "預測風險分數": round(0.45 + (idx % 4) * 0.12, 2),
                        "資料不出院合規": "符合（地端NAS/GPU）",
                    }
                )
            st.session_state.clinical_df = pd.concat([pd.DataFrame(new_rows), st.session_state.clinical_df], ignore_index=True)
            st.success(f"已從「{upload_dept}」匯入 {len(new_rows)} 筆資料（標籤：{upload_tag}）並完成去識別化。")

    f1, f2, f3 = st.columns(3)
    all_depts = ["全部科別"] + sorted(st.session_state.clinical_df["科別"].unique().tolist())
    filter_dept = f1.selectbox("篩選科別", all_depts)
    filter_mod = f2.selectbox("篩選資料模態", ["全部模態", "臨床結構化數據", "胸腔影像(DICOM)", "門診語音(ASR)"])
    max_miss = f3.slider("缺失率上限（%）", min_value=0.0, max_value=15.0, value=12.0, step=0.5)

    filtered = st.session_state.clinical_df[st.session_state.clinical_df["缺失率(%)"] <= max_miss]
    if filter_dept != "全部科別":
        filtered = filtered[filtered["科別"] == filter_dept]
    if filter_mod != "全部模態":
        filtered = filtered[filtered["資料模態"] == filter_mod]

    if st.button("執行資料清理與品質查核流程"):
        st.success("資料清理、品質查核與去識別化驗證完成，已產生 v2026.12 訓練/驗證資料集快照。")

    g1, g2 = st.columns(2)
    with g1:
        st.markdown("**篩選後資料模態分佈**")
        if len(filtered) > 0:
            st.bar_chart(filtered["資料模態"].value_counts())
        else:
            st.caption("目前篩選條件下無樣本。")

    with g2:
        st.markdown("**預測風險分數分佈**")
        if len(filtered) > 0:
            st.bar_chart(filtered[["去識別化ID", "預測風險分數"]].set_index("去識別化ID"))
        else:
            st.caption("目前篩選條件下無樣本。")

    if not deid_enabled:
        st.warning("目前已關閉個資去識別化遮罩（僅供本機測試檢視，正式環境請保持開啟）。")
        display_df = filtered
    else:
        display_df = filtered.drop(columns=["原始姓名", "身分證號"], errors="ignore")

    st.dataframe(display_df, width="stretch", hide_index=True)

with tab2:
    st.subheader("LLM / VLM / ASR / RAG 應用與機器學習風險預測沙盒")
    left_col, right_col = st.columns([1.15, 1])

    presets = {
        "【營養科/復健科】高齡吞嚥困難與 IDDSI 質地調整飲食指引": {
            "prompt": "針對高齡病人吞嚥困難與質地調整飲食，院內照護指引重點為何？",
            "asr": "病人主訴近三天進食容易嗆咳，喝水時特別明顯，建議安排吞嚥功能評估與質地調整。",
        },
        "【急診醫學部】胸痛呼吸喘之影像與檢驗風險分流標準": {
            "prompt": "急診胸痛合併呼吸喘病人之初步影像與檢驗風險分流標準為何？",
            "asr": "病人主訴突發性胸悶冒冷汗兩小時，血氧 91%，已安排床邊胸部 X 光與心肌酶檢驗。",
        },
        "【護理部/藥劑部】出院準備與高警訊用藥衛教追蹤重點": {
            "prompt": "出院衛教摘要需要包含哪些抗凝血劑用藥與回診追蹤提醒？",
            "asr": "護理師衛教病人出院後每日固定時間服用抗凝血劑，若出現牙齦出血或黑便需立即返診。",
        },
        "【內科部/營養科】慢性腎臟病第4期飲食衛教原則": {
            "prompt": "慢性腎臟病第4期病人之低蛋白與低鉀飲食衛教原則為何？",
            "asr": "病人近期血鉀偏高 5.6 mEq/L，轉介營養門診進行低鉀蔬菜川燙去湯汁與蛋白質份量衛教。",
        },
    }

    with left_col:
        with st.expander("📄 各單位衛教文字 / 臨床指引知識庫匯入", expanded=False):
            edu_depts = ["營養科", "護理部", "復健科", "藥劑部", "內科部", "外科部", "急診醫學部", "家庭醫學科", "婦產科", "小兒科", "精神醫學科", "＋ 其他科別 / 單位（自行輸入）"]
            ed_sel = st.selectbox("發布單位", edu_depts)
            if ed_sel == "＋ 其他科別 / 單位（自行輸入）":
                edu_dept = st.text_input("請輸入發布單位名稱", placeholder="例如：社區醫學部").strip() or "其他單位"
            else:
                edu_dept = ed_sel
            edu_title = st.text_input("衛教文件標題", value="《高齡吞嚥困難居家飲食質地調整衛教單》")
            edu_text = st.text_area("貼上衛教文字內容", value="飲水易嗆咳者應避免直接飲用清液體，建議依語言治療師評估添加食物增稠劑，並採小口慢吞、進食後維持直立坐姿30分鐘。", height=70)
            if st.button("匯入衛教文字至知識庫"):
                st.session_state.rag_docs.insert(0, {"title": f"[{edu_dept}] {edu_title}", "score": 0.97})
                st.success(f"已將 [{edu_dept}] {edu_title} 寫入知識庫（目前共 {len(st.session_state.rag_docs)} 份指引）。")

        chosen_preset = st.selectbox("臨床情境提問範例", list(presets.keys()))
        prompt_val = st.text_area("臨床查詢內容", value=presets[chosen_preset]["prompt"], height=70)
        asr_val = st.text_area("ASR 語音辨識轉錄結果", value=presets[chosen_preset]["asr"], height=70)
        top_k = st.slider("RAG 檢索文件數量（Top-K）", min_value=1, max_value=len(st.session_state.rag_docs), value=3)

        if st.button("執行推論與檢索相似度視覺化", type="primary"):
            latency = 148 + top_k * 12
            top_docs = st.session_state.rag_docs[:top_k]
            st.info(
                f"**[環境：{env_mode}｜模型：{model_ver}｜Top-{top_k}｜耗時：{latency} ms]**\n\n"
                f"- **查詢摘要**：{prompt_val}\n"
                f"- **語音重點**：{asr_val}\n"
                f"- **照護建議**：結合院內臨床指引與跨團隊評估流程，提供標準化處置與衛教提醒。"
            )
            st.markdown("**檢索片段相似度分數**")
            st.dataframe(pd.DataFrame(top_docs), width="stretch", hide_index=True)

    with right_col:
        st.markdown("**機器學習風險預測試算**")
        age = st.slider("病人年齡", min_value=20, max_value=100, value=72)
        labs = st.slider("異常檢驗指標數量", min_value=0, max_value=10, value=3)
        readmit = st.selectbox("近 30 天非計畫再入院紀錄", ["否", "是"])

        age_contrib = max(0.0, 0.025 * (age - 50))
        lab_contrib = 0.28 * labs
        readmit_contrib = 0.85 if readmit == "是" else 0.0
        logit = -2.1 + age_contrib + lab_contrib + readmit_contrib
        prob = 1.0 / (1.0 + math.exp(-logit))

        st.metric("高風險預測機率", f"{prob * 100:.1f}%")
        if prob >= 0.65:
            st.error("高風險警示：建議列入臨床優先複核清單並追蹤異常檢驗。")
        elif prob >= 0.35:
            st.warning("中風險提醒：建議持續監測後續生命徵象與照護紀錄。")
        else:
            st.success("低風險狀態：維持常規臨床照護流程即可。")

        contrib_df = pd.DataFrame(
            {
                "特徵項目": ["異常檢驗指標數", "病人年齡因子", "30天再入院史"],
                "風險貢獻權重": [round(lab_contrib, 2), round(age_contrib, 2), round(readmit_contrib, 2)],
            }
        ).set_index("特徵項目")
        st.bar_chart(contrib_df)

with tab3:
    st.subheader("院內系統介接與地端 GPU 運算資源調度")
    topo_df = pd.DataFrame(
        [
            {"院內系統 / 節點": "HIS 醫療資訊系統", "介接協定": "FHIR / RESTful", "平均延遲": "42 ms", "狀態": "正常"},
            {"院內系統 / 節點": "PACS 影像系統", "介接協定": "DICOMweb", "平均延遲": "118 ms", "狀態": "正常"},
            {"院內系統 / 節點": "本院自建臨床系統", "介接協定": "RESTful / Webhook", "平均延遲": "265 ms", "狀態": "留意延遲"},
            {"院內系統 / 節點": "NAS 地端儲存伺服器", "介接協定": "SMB / NFS (內網)", "平均延遲": "19 ms", "狀態": "正常"},
        ]
    )
    st.dataframe(topo_df, width="stretch", hide_index=True)

    st.markdown("**地端 GPU 節點即時狀態**")
    gpu_df = pd.DataFrame(st.session_state.gpu_nodes)
    st.dataframe(gpu_df,width="stretch", hide_index=True)
    st.bar_chart(gpu_df.set_index("節點")[["VRAM(%)", "算力(%)"]])

    g_col1, g_col2 = st.columns(2)
    target_node = g_col1.selectbox("選擇調度目標節點", [n["節點"] for n in st.session_state.gpu_nodes])
    new_alloc = g_col2.slider("調整推論工作負載配額（%）", min_value=10, max_value=100, value=65, step=5)
    if st.button("套用 GPU 算力配額"):
        for n in st.session_state.gpu_nodes:
            if n["節點"] == target_node:
                n["算力(%)"] = new_alloc
        st.success(f"已更新 {target_node} 算力配額為 {new_alloc}%。")
        st.rerun()

with tab4:
    st.subheader("臨床安全測試驗證與上線後偏誤 / 漂移監測")
    m_col1, m_col2 = st.columns(2)

    with m_col1:
        st.markdown("**跨年齡與性別群體預測正例率（TPR）**")
        tpr_df = pd.DataFrame(
            {
                "群體": ["65歲以下", "65-79歲", "80歲以上", "男性群體", "女性群體"],
                "TPR": [0.76, 0.79, 0.80, 0.78, 0.77],
            }
        ).set_index("群體")
        st.bar_chart(tpr_df)

    with m_col2:
        st.markdown("**上線後近 6 週準確率與資料漂移（PSI）**")
        drift_df = pd.DataFrame(
            {
                "週次": ["W1", "W2", "W3", "W4", "W5", "W6(本週)"],
                "驗證準確率(%)": [91.6, 91.9, 91.4, 92.1, 92.2, 92.4],
                "PSI(x100)": [11.0, 11.5, 13.8, 12.6, 13.1, 14.0],
            }
        ).set_index("週次")
        st.line_chart(drift_df)

    st.markdown("### 新增測試驗證 / 異常處置紀錄")
    with st.form("audit_form", clear_on_submit=True):
        a1, a2, a3 = st.columns(3)
        rec_dept = a1.selectbox(
            "測試科別 / 系統模組",
            ["胸腔內科｜VLM影像判讀", "營養科｜吞嚥與質地RAG", "急診醫學部｜高風險分流預測", "護理部｜ASR語音護理紀錄", "資訊室｜HIS/PACS介接與去識別化"],
        )
        rec_item = a2.text_input("驗證項目名稱", value="臨床指引引用幻覺與安全邊界壓力測試")
        rec_status = a3.selectbox("驗證結果狀態", ["通過", "觀察中", "異常待排除"])
        rec_note = st.text_input("處置方式 / 測試數據備註", value="測試 50 題超範圍臨床問題，拒答率 100%，無個資外洩風險，已保存稽核快照。")
        submitted = st.form_submit_button("新增並保存至驗證紀錄表")

        if submitted:
            now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
            new_rec = pd.DataFrame(
                [{"時間": now_str, "科別 / 模組": rec_dept, "驗證項目": rec_item, "結果": rec_status, "處置 / 備註": rec_note}]
            )
            st.session_state.audit_logs = pd.concat([new_rec, st.session_state.audit_logs], ignore_index=True)
            st.success("已新增測試紀錄至下方稽核表。")

    st.dataframe(st.session_state.audit_logs, width="stretch", hide_index=True)