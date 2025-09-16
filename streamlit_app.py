# streamlit_app.py
# -*- coding: utf-8 -*-
# =========================================================
# 최종 보고서형 Streamlit 대시보드 (민트+브라운 테마)
# ---------------------------------------------------------
# 🔗 공식 데이터
# - NASA GISTEMP(Global mean temperature anomaly v4)
#   https://data.giss.nasa.gov/gistemp/tabledata_v4/GLB.Ts+dSST.csv
# - NASA Global Mean Sea Level (GMSL) since 1993
#   https://climate.nasa.gov/system/internal_resources/details/original/121_Global_Mean_Sea_Level_Changes_since_1993.csv
# 규칙: 미래데이터 제거 / 캐싱 / 실패시 예시데이터 자동대체 / 한국어 UI
# 이미지: ./images, ./assets/images, /mnt/data 순서로 자동 로딩(사전순 1~4장)
#   1: 서론 / 2: 전세계 해수온 참고 / 3: 피해·사례 / 4: 인식
# =========================================================

import io, os
from datetime import datetime
from typing import Tuple, Optional, Dict, List
from dateutil import tz

import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import matplotlib
from matplotlib import font_manager

APP_TITLE = "🌊🏫 내일은 물 위의 학교? : 해수면 상승 데이터 보고서"
LOCAL_TZ = tz.gettz("Asia/Seoul")

# ---------------------------
# 폰트(Pretendard) 적용 시도
# ---------------------------
def _try_set_pretendard() -> None:
    try:
        font_path = "/fonts/Pretendard-Bold.ttf"
        if os.path.exists(font_path):
            font_manager.fontManager.addfont(font_path)
            matplotlib.rcParams["font.family"] = "Pretendard"
        st.session_state.setdefault("base_font_family", "Pretendard")
    except Exception:
        st.session_state.setdefault("base_font_family", "sans-serif")

_try_set_pretendard()

# ---------------------------
# 민트+브라운 테마(여백 축소 + 카드)
# ---------------------------
THEME_MINT = "#2dd4bf"   # 민트
THEME_BROWN = "#8b5e34"  # 브라운
THEME_BG = "#fbf8f5"     # 따뜻한 베이지 배경
THEME_CARD = "#fcfffe"   # 밝은 카드

_MIN_CSS = f"""
<style>
:root {{
  --mint: {THEME_MINT};
  --brown: {THEME_BROWN};
  --bg: {THEME_BG};
  --card: {THEME_CARD};
}}
html, body, .block-container {{ background-color: var(--bg); }}
.block-container {{padding-top: 1.0rem; padding-bottom: 1.0rem;}}
section[data-testid="stSidebar"] .block-container {{padding-top: .6rem;}}
h1, h2, h3, h4 {{ margin-bottom: .4rem; color: var(--brown); }}
hr {{ margin: .5rem 0 .8rem 0; border-color: #e2e8f0; }}
div[data-testid="stMetricValue"] {{ font-size: 1.15rem; color: var(--brown); }}
.card {{ padding:12px;border:1px solid #e5e7eb;border-radius:14px;background:var(--card); }}
.badge {{ display:inline-block; padding:2px 8px; border-radius:999px; background: var(--mint); color:#064e3b; font-weight:600; font-size:.8rem; }}
.small {{color:#6b7280;font-size:.85rem}}
.muted {{color:#7c7c7c}}
.mini {{font-size:.9rem}}
.stButton>button, .stDownloadButton>button {{
  border-radius: 999px;
  border: 1px solid var(--brown);
  background: var(--mint);
  color: #064e3b;
}}
</style>
"""
st.markdown(_MIN_CSS, unsafe_allow_html=True)

# ---------------------------
# 공통 유틸
# ---------------------------
def truncate_future_rows(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """로컬 자정 이후 데이터 제거"""
    if date_col not in df.columns:
        return df
    now_local = datetime.now(LOCAL_TZ)
    today_midnight = datetime(now_local.year, now_local.month, now_local.day, tzinfo=LOCAL_TZ)
    cutoff = today_midnight.replace(tzinfo=None)
    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col], errors="coerce")
    return out[out[date_col] < cutoff]

@st.cache_data(show_spinner=False)
def safe_get_text(url: str, timeout: int = 25, encoding: Optional[str] = None) -> str:
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    return r.content.decode(encoding) if encoding else r.content.decode()

@st.cache_data(show_spinner=False)
def load_gistemp() -> Tuple[pd.DataFrame, str]:
    url = "https://data.giss.nasa.gov/gistemp/tabledata_v4/GLB.Ts+dSST.csv"
    try:
        raw = safe_get_text(url)
        lines = raw.splitlines()
        start_i = 0
        for i, ln in enumerate(lines):
            if ln.strip().startswith("Year"):
                start_i = i
                break
        csv_text = "\n".join(lines[start_i:])
        df = pd.read_csv(io.StringIO(csv_text))
        df = df.rename(columns=lambda c: c.strip())
        months = [c for c in df.columns if c[:3] in
                  ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]]
        df = df[["Year"] + months].dropna(subset=["Year"])
        long = df.melt(id_vars=["Year"], value_vars=months, var_name="month", value_name="value")
        long["value"] = pd.to_numeric(long["value"], errors="coerce")
        mnum = {'Jan':1,'Feb':2,'Mar':3,'Apr':4,'May':5,'Jun':6,'Jul':7,'Aug':8,'Sep':9,'Oct':10,'Nov':11,'Dec':12}
        long["month_num"] = long["month"].map(mnum)
        long = long.dropna(subset=["month_num", "value"])
        long["date"] = pd.to_datetime(dict(year=long["Year"].astype(int),
                                           month=long["month_num"].astype(int), day=1))
        out = long[["date","value"]].copy()
        out["group"] = "GISTEMP(전지구 기온/해수온 편차, ℃)"
        out = truncate_future_rows(out).drop_duplicates(subset=["date","group"]).sort_values("date")
        return out, url
    except Exception:
        note = "⚠️ GISTEMP 원격 호출 실패 → 예시 데이터로 대체합니다."
        dates = pd.date_range("2019-01-01", periods=84, freq="MS")
        vals = 0.95 + 0.02*np.arange(len(dates)) + 0.1*np.sin(np.linspace(0, 8*np.pi, len(dates)))
        out = pd.DataFrame({"date":dates, "value":vals, "group":"GISTEMP(전지구 기온/해수온 편차, ℃)"})
        out = truncate_future_rows(out)
        return out, note

@st.cache_data(show_spinner=False)
def load_gmsl() -> Tuple[pd.DataFrame, str]:
    url = "https://climate.nasa.gov/system/internal_resources/details/original/121_Global_Mean_Sea_Level_Changes_since_1993.csv"
    try:
        df = pd.read_csv(io.StringIO(safe_get_text(url)))
        cols = {c.lower(): c for c in df.columns}
        if "time (decimal years)" in cols:
            tcol = cols["time (decimal years)"]
            dec = pd.to_numeric(df[tcol], errors="coerce")
            year = dec.astype(int)
            month = ((dec - year) * 12).round().astype("Int64") + 1
            month = month.clip(1,12).astype(int)
            date = pd.to_datetime(dict(year=year, month=month, day=1))
        elif "date" in cols:
            date = pd.to_datetime(df[cols["date"]], errors="coerce")
        else:
            date = pd.date_range("1993-01-01", periods=len(df), freq="MS")
        gmsl_col = next((c for c in df.columns if "gmsl" in c.lower() and "mm" in c.lower()), df.columns[-1])
        out = pd.DataFrame({"date":date, "value":pd.to_numeric(df[gmsl_col], errors="coerce")})
        out["group"] = "GMSL(전지구 평균 해수면, mm)"
        out = out.dropna().pipe(truncate_future_rows).drop_duplicates(subset=["date","group"]).sort_values("date")
        return out, url
    except Exception:
        note = "⚠️ GMSL 원격 호출 실패 → 예시 데이터로 대체합니다."
        dates = pd.date_range("2010-01-01", periods=180, freq="MS")
        vals = np.linspace(0, 100, len(dates)) + 8*np.sin(np.linspace(0, 6*np.pi, len(dates)))
        out = pd.DataFrame({"date":dates, "value":vals, "group":"GMSL(전지구 평균 해수면, mm)"})
        out = truncate_future_rows(out)
        return out, note

# ---------------------------
# 이미지 자동 로딩(사전순 4장)
# ---------------------------
IMG_DIRS = ["./images", "./assets/images", "/mnt/data"]

def _list_images() -> List[str]:
    exts = (".png",".jpg",".jpeg",".webp",".gif")
    found: List[str] = []
    for d in IMG_DIRS:
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                if f.lower().endswith(exts):
                    found.append(os.path.join(d, f))
    return found

@st.cache_data(show_spinner=False)
def find_images_by_order() -> Dict[str, Optional[str]]:
    files = _list_images()
    tags = ["intro", "global", "youth", "awareness"]
    mapping = {t: None for t in tags}
    for i, t in enumerate(tags):
        if i < len(files):
            mapping[t] = files[i]
    return mapping

# ---------------------------
# 시각화 공통(민트/브라운 색상)
# ---------------------------
def style_plot(fig: go.Figure, title: str, xlab: str, ylab: str) -> go.Figure:
    base_font = st.session_state.get("base_font_family", "sans-serif")
    fig.update_layout(
        title=title,
        font=dict(family=base_font, size=14, color=THEME_BROWN),
        xaxis_title=xlab,
        yaxis_title=ylab,
        hovermode="x unified",
        margin=dict(l=40, r=18, t=48, b=36),
        paper_bgcolor=THEME_BG,
        plot_bgcolor="#ffffff",
        colorway=[THEME_MINT, THEME_BROWN, "#0ea5e9", "#65a30d"],
        legend=dict(bgcolor="#ffffff", bordercolor="#e5e7eb", borderwidth=1)
    )
    return fig

def kpi_row(df: pd.DataFrame, label: str) -> None:
    if df.empty or "value" not in df.columns:
        return
    df = df.sort_values("date")
    c1, c2, c3 = st.columns(3)
    with c1: st.metric(f"{label} 시작값", f"{df['value'].iloc[0]:.3f}")
    with c2: st.metric(f"{label} 최신값", f"{df['value'].iloc[-1]:.3f}")
    with c3: st.metric("변화량(최신-시작)", f"{(df['value'].iloc[-1]-df['value'].iloc[0]):.3f}")

def bar_percent(df: pd.DataFrame, horizontal: bool = True, title: str = "") -> go.Figure:
    if horizontal:
        fig = px.bar(df, x="비율(%)", y="항목", orientation="h", text="비율(%)")
    else:
        fig = px.bar(df, x="항목", y="비율(%)", text="비율(%)")
    fig.update_traces(textposition="outside", marker_line_color=THEME_BROWN, marker_line_width=1.2)
    return style_plot(fig, title, "비율(%)" if horizontal else "항목", "항목" if horizontal else "비율(%)")

# ---------------------------
# 팀 구성(이름·학번 + 이모지)
# ---------------------------
TEAM = [
    {"학번":"1502","이름":"국다인","이모지":"🌟"},
    {"학번":"1510","이름":"송예서","이모지":"✨"},
    {"학번":"1507","이름":"박지우","이모지":"🌿"},
    {"학번":"1511","이름":"이연경","이모지":"🌼"},
    {"학번":"1508","이름":"박하얀","이모지":"🌙"},
]

def team_dropdown() -> None:
    with st.expander("👥 팀 구성(1학년 5반 · 1조) — 펼쳐서 보기", expanded=False):
        names = [f"{m['이름']} ({m['학번']})" for m in TEAM]
        picked = st.selectbox("팀원 선택", names, index=0, key="team_sel")
        member = TEAM[names.index(picked)]
        st.markdown(
            f"""
            <div class="card">
              <h4 style="margin:0;">{member['이모지']} {member['이름']} · {member['학번']}</h4>
              <p class="small" style="margin:4px 0 0 0;">우리 팀을 응원해주세요! 💚🤎</p>
            </div>
            """, unsafe_allow_html=True
        )

# ---------------------------
# 자료 수집(상호작용 Sunburst + Segmented Control + 요약 카드)
# ---------------------------
@st.cache_data(show_spinner=False)
def load_sources_table() -> pd.DataFrame:
    rows = [
        ("데이터","대한민국 연안 평균 해수면 35년간 +10.7cm","https://www.mof.go.kr/doc/ko/selectDoc.do?docSeq=44140",
         "국내 해수면 상승 정량 근거","최근 35년간 누적 약 10.7cm 상승(연평균 약 3.03mm)."),
        ("데이터","NOAA 해수온 편차 데이터","https://www.noaa.gov/",
         "해수면/해수온 변화 추세 파악","1980년대 이후 전지구 해수온 편차 장기 상승."),
        ("데이터","국토지리정보원 National Atlas(해수면 영향)","http://nationalatlas.ngii.go.kr/pages/page_3813.php",
         "피해 시나리오","침수·해안침식 등 공간적 취약지역 시각화."),
        ("논문","저지대 해안 위험과 대응 필요성","https://www.nature.com/articles/s41598-022-14303-w",
         "정책 근거","저지대 해안의 위험·대응책의 필요성 검토."),
        ("기사","베트남, 해수면 상승 농작물 피해","https://yna.co.kr/view/AKR20240318090400076",
         "해외 사례","해수면 상승이 농업 생산성에 미치는 영향 사례."),
        ("기사","청소년이 할 수 있는 대응","https://climateaction.re.kr/news01/180492",
         "개인 실천안","학교·지역에서 실천 가능한 행동 제안."),
        ("기사","기후 이상이 청소년에게 미치는 영향(설문)","https://share.google/cne77oLB20CtLeySR",
         "심리·진로 영향","불안·우울 등 정서 영향과 인식도 자료."),
    ]
    return pd.DataFrame(rows, columns=["종류","제목","URL","의도","요약"])

def interactive_sources() -> None:
    df = load_sources_table()
    st.markdown("**🔗 자료 수집(상호작용)**")
    left, right = st.columns([1.2, 0.8])

    # 왼쪽: Sunburst (민트/브라운 테마 반영)
    with left:
        df["size"] = 1
        fig = px.sunburst(
            df, path=["종류","제목"], values="size",
            custom_data=["요약","의도","URL"],
            color="종류",
            color_discrete_sequence=[THEME_MINT, THEME_BROWN, "#65a30d", "#0ea5e9"]
        )
        fig.update_traces(
            hovertemplate="<b>%{label}</b><br>%{customdata[0]}<br>"
                          "<i>%{customdata[1]}</i><br>URL: %{customdata[2]}<extra></extra>"
        )
        st.plotly_chart(style_plot(fig, "자료 둘러보기(클릭/확대)", "", ""), use_container_width=True)

    # 오른쪽: 분류 선택 → 상세 카드
    with right:
        kinds = ["전체"] + sorted(df["종류"].unique().tolist())
        prev = st.session_state.get("chip_sel", "전체")
        # Streamlit 1.37+ segmented_control, 미만 버전은 radio로 폴백
        try:
            chip = st.segmented_control(
                "분류", kinds,
                default=(prev if prev in kinds else "전체"),
                key="seg_kinds"
            )
        except TypeError:
            chip = st.radio(
                "분류", kinds,
                index=(kinds.index(prev) if prev in kinds else 0),
                key="seg_kinds_radio"
            )
        st.session_state["chip_sel"] = chip

        view = df if chip == "전체" else df[df["종류"] == chip]
        pick = st.selectbox("자료 선택", view["제목"].tolist(), index=0, key="src_pick")
        row = view.loc[view["제목"] == pick].iloc[0]

        st.markdown(
            f"""
            <div class="card">
              <span class="badge">요약</span>
              <div style="font-size:18px;font-weight:700;margin:6px 0 4px;">📄 {row['제목']}</div>
              <div class="small" style="margin-bottom:6px;">{row['의도']}</div>
              <div style="margin-bottom:10px;">{row['요약']}</div>
              <a href="{row['URL']}" target="_blank">원문 열기 ↗</a>
            </div>
            """,
            unsafe_allow_html=True
        )

# ---------------------------
# 본문용 설문/인식 데이터 (사용자 제공 수치)
# ---------------------------
YOUTH_AFFECT_TOP = pd.DataFrame({
    "항목":["주거환경 변화 체감","불안감 느낌","어른들의 노력 부족"],
    "비율(%)":[74, 76, 44]
})
YOUTH_HOME_CHANGE = pd.DataFrame({
    "항목":["폭염과 한파","해충 증가","폭우로 인한 침수·곰팡이 증가"],
    "비율(%)":[59, 34, 28]
})
AWARENESS = pd.DataFrame({
    "항목":["기후위기 지식 정도","기후위기 심각성 인식","기후정의 인식"],
    "비율(%)":[63, 78, 69]
})

# ---------------------------
# 보고서(서론-본론-결론) — 본문 요약 강화 + 색감 반영
# ---------------------------
def render_report() -> None:
    imgs = find_images_by_order()

    # 서론
    st.header("서론")
    team_dropdown()
    c1, c2 = st.columns([1,1])
    with c1:
        st.markdown(
            "우리는 **해수면 상승**이 청소년의 현재와 미래에 어떤 영향을 주는지 데이터로 확인하고, "
            "학교 현장에서 실천 가능한 대응을 제안한다. 최근 30년(1991–2020) 동안 우리나라 연안의 평균 해수면은 "
            "매년 약 **3.03mm** 상승해 총 **9~11cm**가량 높아졌다. 이는 전지구적 **해수온 상승**과 연결되며, "
            "폭염·침수·감염병 등 생활 전반의 위험을 키운다. 바다가 뜨거워지면 대기의 극한현상이 잦아지고, "
            "교실의 온도·습도·집중도까지 흔들린다."
        )
        st.markdown(
            "- **연구 질문**: ‘해수온·해수면은 실제로 상승 중인가?’, ‘청소년은 어떤 피해·불안을 겪는가?’\n"
            "- **접근**: 공식 데이터(📊 NASA) + 기사/논문(📰📄) + 설문 수치를 시각화"
        )
        interactive_sources()
    with c2:
        if imgs.get("intro"):
            st.image(imgs["intro"], caption="서론 이미지(사용자 제공)", use_container_width=True)
        else:
            st.info("서론용 이미지를 ./images 또는 /mnt/data 에 넣으면 자동 표시됩니다.")

    st.divider()

    # 본론
    st.header("본론")

    # 본론 1 — 데이터로 본 해수온·해수면
    st.subheader("본론 1 — 데이터로 본 해수온·해수면")
    gtemp, src1 = load_gistemp()
    colA, colB = st.columns([1.25, 0.75])
    with colA:
        df = gtemp.copy().sort_values("date")
        df["스무딩(12개월)"] = df["value"].rolling(12, min_periods=1).mean()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df["date"], y=df["value"], name="월별 편차(℃)", opacity=0.35, line=dict(color=THEME_BROWN)))
        fig.add_trace(go.Scatter(x=df["date"], y=df["스무딩(12개월)"], name="12개월 평균(℃)", line=dict(width=3, color=THEME_MINT)))
        st.plotly_chart(style_plot(fig, "전지구 해수온/기온 편차 추이(GISTEMP)", "날짜", "편차(℃)"),
                        use_container_width=True)
        kpi_df = df[["date","스무딩(12개월)"]].rename(columns={"스무딩(12개월)":"value"})
        kpi_row(kpi_df, "편차(℃)")
        st.caption(f"데이터 출처: {src1 if isinstance(src1, str) else 'NASA GISTEMP'}")
        st.markdown(
            "데이터는 1990년대 이후 상승 속도가 뚜렷해졌음을 보여준다. 이는 **해수의 열팽창**과 "
            "**빙하·빙상 융해**가 겹친 결과로 해석된다."
        )
    with colB:
        if imgs.get("global"):
            st.image(imgs["global"], caption="전세계 상승 패턴(사용자 제공 이미지)", use_container_width=True)
        else:
            st.info("전세계 해수온/해수면 참고 이미지를 넣으면 표시됩니다.")

    gmsl, src2 = load_gmsl()
    fig2 = px.line(gmsl, x="date", y="value")
    fig2.update_traces(line=dict(color=THEME_BROWN))
    st.plotly_chart(style_plot(fig2, "전지구 평균 해수면(GMSL, mm)", "날짜", "mm"), use_container_width=True)
    st.caption(f"데이터 출처: {src2 if isinstance(src2, str) else 'NASA Sea Level'}")

    # 본론 1-2 — 피해 통계와 사례(청소년)
    st.subheader("본론 1-2 — 피해 통계와 사례(청소년)")
    cL, cR = st.columns([1.1, 0.9])
    with cL:
        st.plotly_chart(bar_percent(YOUTH_AFFECT_TOP, horizontal=False, title="청소년 체감·정서 영향(%)"),
                        use_container_width=True)
        st.plotly_chart(bar_percent(YOUTH_HOME_CHANGE, horizontal=True, title="가정환경 변화(%)"),
                        use_container_width=True)
        st.markdown(
            "설문에 따르면 다수의 청소년이 **주거환경 변화**와 **불안감**을 호소한다. 폭우·폭염의 증가는 "
            "학습 일정·체육활동·정신건강 지원 수요에 직접적 압력을 준다."
        )
    with cR:
        if imgs.get("youth"):
            st.image(imgs["youth"], caption="청소년 설문(사용자 제공 이미지)", use_container_width=True)
        else:
            st.info("피해·사례 이미지를 넣으면 여기 표시됩니다.")

    # 본론 2 — 차오르는 바다와 흔들리는 청소년의 미래(인식)
    st.subheader("본론 2 — 차오르는 바다와 흔들리는 청소년의 미래")
    cX, cY = st.columns([0.9, 1.1])
    with cX:
        if imgs.get("awareness"):
            st.image(imgs["awareness"], caption="기후위기 인식(사용자 제공 이미지)", use_container_width=True)
        else:
            st.info("인식도 이미지를 넣으면 표시됩니다.")
    with cY:
        st.plotly_chart(bar_percent(AWARENESS, horizontal=True,
                                    title="기후위기 인식 정도(사용자 제공 수치 재시각화)"),
                        use_container_width=True)
        st.markdown(
            "인식은 대체로 높지만, **행동 전환**으로 이어지게 하려면 학교 차원의 교육·캠페인·데이터 리터러시 활동이 "
            "함께 설계되어야 한다."
        )

    with st.expander("본론 수치 데이터 다운로드"):
        merged = pd.concat([
            YOUTH_AFFECT_TOP.assign(분류="체감·정서"),
            YOUTH_HOME_CHANGE.assign(분류="가정환경"),
            AWARENESS.assign(분류="인식")
        ], ignore_index=True)
        st.download_button("CSV 다운로드(본론 수치 모음)",
                           data=merged.to_csv(index=False).encode("utf-8-sig"),
                           file_name="report_numbers.csv", mime="text/csv")

    st.divider()

    # 결론
    st.header("결론")
    st.markdown(
        "📌 **요약**: 전지구 해수온·해수면은 상승 중이며, 그 결과는 청소년의 생활·학습·정서에 직접적 영향을 준다.\n\n"
        "🧭 **실천 제안(학교/학생)**\n"
        "- 교실 **26℃ 유지**, 칼환기, 불필요 전력 차단, 햇빛 강한 시간대 블라인드 사용\n"
        "- ‘**기후 데이터 탐사대**’ 운영: NOAA·기상청 데이터를 직접 시각화·공유\n"
        "- 학생회·지역과 연계한 **차열·그늘 시설** 확충 제안(데이터 근거 포함)\n\n"
        "🏛️ **정책 제언**: 청소년 대상 정신건강·기후교육 지원, 취약가정 안전망 강화, 지역 기후적응 인프라 확충\n\n"
        "💡 **메시지**: ‘바다가 끓으면 교실도 끓는다’—데이터로 확인하고 행동으로 바꾸자. 💚🤎"
    )

# ---------------------------
# 참고 데이터(필터/스무딩)
# ---------------------------
def render_reference() -> None:
    st.subheader("참고: 공식 데이터 탐색")
    ds = st.selectbox("데이터 선택", ["전지구 기온/해수온 편차(GISTEMP)","전지구 평균 해수면(GMSL)"])
    yr_max = datetime.now().year
    yr = st.slider("표시 연도 범위", min_value=1880, max_value=yr_max, value=(1990, yr_max))
    win = st.slider("스무딩(이동평균, 개월)", 1, 24, 12)

    if ds.startswith("전지구 기온"):
        df, src = load_gistemp()
        ylab = "편차(℃)"
    else:
        df, src = load_gmsl()
        ylab = "mm"

    df = df[(df["date"].dt.year >= yr[0]) & (df["date"].dt.year <= yr[1])].copy()
    if win > 1:
        df["value"] = df.sort_values("date")["value"].rolling(win, min_periods=1).mean()
    fig = px.line(df, x="date", y="value")
    st.plotly_chart(style_plot(fig, df["group"].iloc[0] if not df.empty else "", "날짜", ylab),
                    use_container_width=True)
    st.caption(f"데이터 출처: {src}")

# ---------------------------
# 사이드바 안내
# ---------------------------
def sidebar_notes() -> None:
    st.sidebar.markdown("**ℹ️ 사용 안내**")
    st.sidebar.caption(
        "- `/images` 또는 `/assets/images` 혹은 `/mnt/data` 에 사진을 넣으면 자동 배치됩니다.\n"
        "  · 1장: 서론 / 2장: 세계 해수온 / 3장: 피해·사례 / 4장: 인식\n"
        "- API 실패 시 예시 데이터로 자동 대체합니다.\n"
        "- 오늘(로컬 자정) 이후 값은 자동 제거합니다."
    )

# ---------------------------
# 메인
# ---------------------------
def main() -> None:
    st.set_page_config(page_title="해수면 상승 데이터 보고서", layout="wide")
    st.title(APP_TITLE)
    tabs = st.tabs(["📘 보고서(서론-본론-결론)", "📑 참고 데이터"])
    with tabs[0]:
        render_report()
    with tabs[1]:
        render_reference()
    sidebar_notes()
    st.caption("© 데이터 출처: NASA GISTEMP, NASA Sea Level (코드 상단 주석의 URL 참조).")

if __name__ == "__main__":
    main()
