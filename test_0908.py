import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
#import koreanize_matplotlib  # 한글/마이너스 자동 설정

# ---- 한글/마이너스 설정 ----
plt.rcParams["font.family"] = "NanumGothic"
plt.rcParams["axes.unicode_minus"] = False

st.set_page_config(page_title="퇴직율 분석", layout="wide")
sns.set(style="whitegrid", font="Malgun Gothic")

# -------------------------------
# 1) 데이터 로드
# -------------------------------
@st.cache_data
def load_df(path: str = "HR Data.csv") -> pd.DataFrame:
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except Exception:
        return pd.DataFrame()
    # 퇴직 플래그 생성
    if "퇴직여부" in df.columns:
        df["퇴직"] = df["퇴직여부"].map({"Yes": 1, "No": 0, "Y": 1, "N": 0}).fillna(0).astype("int8")
    # 안전 드롭
    for col in ["직원수", "18세이상"]:
        if col in df.columns:
            df.drop(col, axis=1, inplace=True)
    # 숫자형 캐스팅
    for col in ["집과의거리", "근속연수"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

df = load_df()
need_cols = ["퇴직", "집과의거리", "근속연수"]
if df.empty or any(c not in df.columns for c in need_cols):
    st.error("필수 컬럼이 부족합니다. '퇴직여부', '집과의거리', '근속연수'가 있는지 확인하세요.")
    st.stop()

# -------------------------------
# 2) 유틸: 정수 구간(bin) 엣지 + 레이블 만들기
#    - 구간 수: 데이터 범위를 보고 4~10 사이 정수로 자동 결정
#    - 엣지는 정수, 라벨은 'a–b' (b는 우측경계-1) 형태
#    - cut은 right=False로 [a,b) 처리
# -------------------------------
def auto_integer_bins_and_labels(s: pd.Series,
                                 min_bins: int = 4,
                                 max_bins: int = 10):
    s = s.dropna().astype(float)
    if s.empty:
        return None, None

    vmin = int(np.floor(s.min()))
    vmax = int(np.ceil(s.max()))
    if vmin == vmax:           # 값이 한 점이면 최소 범위 확보
        vmax = vmin + 1

    span = (vmax - vmin) + 1   # 정수 포함 범위 길이
    # sqrt 규칙으로 적정 구간 수 추정 후 4~10 사이로 클리핑
    est_bins = int(np.clip(round(np.sqrt(span)), min_bins, max_bins))
    step = max(1, int(np.ceil(span / est_bins)))   # 정수 폭

    edges = list(range(vmin, vmax + step, step))
    if edges[-1] <= vmax:
        edges.append(edges[-1] + step)

    # 라벨은 사람 눈에 맞춰 'a–b' (b는 우측경계-1)
    labels = [f"{edges[i]}–{edges[i+1]-1}" for i in range(len(edges) - 1)]
    return edges, labels

# -------------------------------
# 3) 타이틀
# -------------------------------
st.title("퇴직율 분석")

# -------------------------------
# 4) 그래프 1: 집과의거리 구간별 퇴직율
# -------------------------------
c1, c2 = st.columns(2)

with c1:
    st.subheader("집과의거리 구간별 퇴직율")
    dist = df["집과의거리"].dropna()
    if len(dist) == 0:
        st.info("집과의거리 데이터가 없습니다.")
    else:
        edges, labels = auto_integer_bins_and_labels(dist, 4, 10)
        # [a,b) 구간으로 자르고 사람이 읽기 좋은 정수 라벨 적용
        cats = pd.cut(dist, bins=edges, include_lowest=True, right=False, labels=labels, ordered=True)
        tmp = df.loc[dist.index].copy()
        tmp["거리구간"] = cats
        grp = tmp.groupby("거리구간", observed=True)["퇴직"].mean().mul(100)

        fig1, ax1 = plt.subplots(figsize=(7.2, 3.8))
        sns.barplot(x=grp.index.astype(str), y=grp.values, ax=ax1)
        ax1.set_xlabel("집과의거리 구간")
        ax1.set_ylabel("퇴직율(%)")
        for container in ax1.containers:
            try:
                ax1.bar_label(container, fmt="%.1f")
            except Exception:
                pass
        plt.xticks(rotation=15)
        st.pyplot(fig1)

# -------------------------------
# 5) 그래프 2: 근속연수 구간별 퇴직율
# -------------------------------
with c2:
    st.subheader("근속연수 구간별 퇴직율")
    ten = df["근속연수"].dropna()
    if len(ten) == 0:
        st.info("근속연수 데이터가 없습니다.")
    else:
        edges_t, labels_t = auto_integer_bins_and_labels(ten, 4, 10)
        cats_t = pd.cut(ten, bins=edges_t, include_lowest=True, right=False, labels=labels_t, ordered=True)
        tmp2 = df.loc[ten.index].copy()
        tmp2["근속구간"] = cats_t
        grp2 = tmp2.groupby("근속구간", observed=True)["퇴직"].mean().mul(100)

        fig2, ax2 = plt.subplots(figsize=(7.2, 3.8))
        sns.barplot(x=grp2.index.astype(str), y=grp2.values, ax=ax2)
        ax2.set_xlabel("근속연수 구간")
        ax2.set_ylabel("퇴직율(%)")
        for container in ax2.containers:
            try:
                ax2.bar_label(container, fmt="%.1f")
            except Exception:
                pass
        plt.xticks(rotation=15)
        st.pyplot(fig2)

