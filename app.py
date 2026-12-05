# -*- coding: utf-8 -*-
"""
大学生消费数据智能分析与预警助手
=================================
技术栈：Python + Streamlit + Pandas + Plotly
功能：账单上传 → 数据清洗 → 可视化分析 → 预算预警 → AI 消费体检报告

运行方式：双击 run.bat，或命令行执行  streamlit run app.py
"""

from __future__ import annotations

import io
import json
import os
import re
from datetime import date, datetime, timedelta

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

# =============================================================================
# 一、全局配置（大模型 API 预留位置）
# =============================================================================

def _secret(key: str, default: str = "") -> str:
    """配置读取优先级：Streamlit Secrets（云端部署）> 环境变量 > 默认值。"""
    try:
        val = st.secrets.get(key)
    except Exception:
        val = None
    if val:
        return str(val)
    return os.environ.get(key, default) or default


# ↓↓↓ 本地运行可直接填这里；云端部署请在 Secrets 里配 ARK_API_KEY，不要把 Key 写进代码 ↓↓↓
DEFAULT_API_KEY = _secret("ARK_API_KEY", "")
# 兼容 OpenAI 协议的服务地址，按你使用的平台改：
#   火山方舟（豆包）：https://ark.cn-beijing.volces.com/api/v3
#   DeepSeek        ：https://api.deepseek.com/v1
#   阿里通义百炼     ：https://dashscope.aliyuncs.com/compatible-mode/v1
#   Kimi            ：https://api.moonshot.cn/v1
DEFAULT_BASE_URL = _secret("ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3")
DEFAULT_MODEL = _secret("ARK_MODEL", "doubao-seed-1-6-250615")

APP_TITLE = "大学生消费数据智能分析与预警助手"
APP_SUBTITLE = "记账 · 诊断 · 预警 · 省钱，一站式看清你的每一笔钱"

# 标准消费分类
CATEGORIES = ["餐饮", "交通", "购物", "学习", "娱乐", "住宿", "通讯", "医疗", "人情", "其他"]

# 分类颜色（与整体视觉统一）
CATEGORY_COLORS = {
    "餐饮": "#0E9F6E",
    "交通": "#3B82F6",
    "购物": "#F59E0B",
    "学习": "#8B5CF6",
    "娱乐": "#EC4899",
    "住宿": "#14B8A6",
    "通讯": "#6366F1",
    "医疗": "#EF4444",
    "人情": "#F97316",
    "其他": "#94A3B8",
}

# 关键词 → 标准分类（用于自动归类）
CATEGORY_KEYWORDS = {
    "餐饮": ["饭", "餐", "食堂", "外卖", "美团", "饿了么", "奶茶", "咖啡", "星巴克", "瑞幸",
             "早餐", "午餐", "晚餐", "夜宵", "烧烤", "火锅", "面", "粉", "小吃", "零食",
             "水果", "超市食品", "蜜雪", "肯德基", "麦当劳", "汉堡", "饮料", "雪糕"],
    "交通": ["地铁", "公交", "打车", "滴滴", "出租", "高铁", "火车", "机票", "共享单车",
             "哈啰", "青桔", "加油", "停车", "车费", "出行", "网约车", "单车"],
    "购物": ["淘宝", "天猫", "京东", "拼多多", "服饰", "衣服", "鞋", "裤子", "外套", "化妆品",
             "护肤", "洗发", "日用", "纸巾", "洗护", "箱包", "数码", "耳机", "手机壳",
             "超市", "便利店", "名创", "优衣库", "商城"],
    "学习": ["书", "教材", "文具", "打印", "复印", "网课", "课程", "考试", "报名", "培训",
             "四六级", "资料", "笔记本", "笔", "词典", "学习", "学费", "论文"],
    "娱乐": ["电影", "游戏", "ktv", "唱歌", "旅游", "门票", "演唱会", "剧本杀", "密室",
             "健身", "会员", "视频会员", "爱奇艺", "腾讯视频", "b站", "网易云", "球"],
    "住宿": ["房租", "宿舍", "水电", "电费", "水费", "物业", "宾馆", "酒店", "民宿", "住宿"],
    "通讯": ["话费", "流量", "充值", "移动", "联通", "电信", "宽带", "网费"],
    "医疗": ["药", "医院", "门诊", "挂号", "体检", "牙", "诊所", "口罩", "创可贴", "医保"],
    "人情": ["红包", "礼物", "随礼", "聚会", "请客", "生日", "转账给", "份子钱", "送"],
}

# 列名别名表（尽量兼容各家记账 App 导出的 CSV）
COLUMN_ALIASES = {
    "date": ["日期", "交易日期", "消费日期", "时间", "交易时间", "date", "datetime", "time", "记账日期"],
    "amount": ["金额", "交易金额", "消费金额", "支出金额", "money", "amount", "价格", "费用", "金额(元)"],
    "category": ["消费分类", "分类", "类别", "消费类型", "科目", "category", "标签", "账目分类"],
    "note": ["备注", "说明", "商户", "商家", "商品", "商品说明", "摘要", "描述", "note",
             "remark", "desc", "merchant", "交易对象", "用途"],
    "direction": ["收支类型", "收/支", "收支", "交易类型", "资金流向", "方向", "借贷标志", "direction"],
}

PLOTLY_LAYOUT = dict(
    font=dict(family="Microsoft YaHei, PingFang SC, Helvetica Neue, Arial, sans-serif", size=13),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=10, r=10, t=48, b=10),
    hoverlabel=dict(bgcolor="white", font_size=13, bordercolor="#E2E8F0"),
)


# =============================================================================
# 二、页面基础设置 + 视觉样式
# =============================================================================

st.set_page_config(
    page_title="大学生消费智能分析助手",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* ---------- 全局 ---------- */
    html, body, [class*="css"] {
        font-family: "Microsoft YaHei", "PingFang SC", "Helvetica Neue", Arial, sans-serif;
    }
    .stApp { background: #F5F7FA; }
    .block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1400px; }

    /* 隐藏 Streamlit 默认页眉页脚，界面更干净 */
    header[data-testid="stHeader"] { background: transparent; }
    #MainMenu, footer { visibility: hidden; }
    [data-testid="stToolbar"], [data-testid="stDecoration"], .stAppDeployButton { display: none; }

    /* ---------- 顶部横幅 ---------- */
    .hero {
        background: linear-gradient(120deg, #0B3D2E 0%, #0E9F6E 55%, #34D399 100%);
        border-radius: 22px;
        padding: 30px 36px;
        color: #FFFFFF;
        position: relative;
        overflow: hidden;
        box-shadow: 0 12px 30px rgba(14, 159, 110, 0.22);
    }
    .hero::after {
        content: "";
        position: absolute;
        right: -60px; top: -80px;
        width: 280px; height: 280px;
        background: rgba(255,255,255,0.10);
        border-radius: 50%;
    }
    .hero::before {
        content: "";
        position: absolute;
        right: 90px; bottom: -110px;
        width: 200px; height: 200px;
        background: rgba(255,255,255,0.08);
        border-radius: 50%;
    }
    .hero-title { font-size: 30px; font-weight: 700; letter-spacing: 0.5px; margin: 0; }
    .hero-sub { font-size: 14px; opacity: 0.88; margin-top: 8px; }
    .hero-tags { margin-top: 16px; }
    .hero-tag {
        display: inline-block;
        background: rgba(255,255,255,0.18);
        border: 1px solid rgba(255,255,255,0.28);
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 12px;
        margin-right: 8px;
    }

    /* ---------- KPI 卡片 ---------- */
    .kpi-card {
        background: #FFFFFF;
        border-radius: 16px;
        padding: 16px 18px;
        border: 1px solid #EDF1F5;
        border-left: 4px solid #0E9F6E;
        box-shadow: 0 4px 14px rgba(15, 40, 66, 0.05);
        height: 100%;
    }
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 14px;
    }
    .kpi-label {
        font-size: 12.5px; color: #7A8794; letter-spacing: 0.4px;
        white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    }
    .kpi-value {
        font-size: clamp(17px, 1.55vw, 25px); font-weight: 700; color: #10243A;
        margin-top: 6px; line-height: 1.25; white-space: nowrap;
    }
    .kpi-sub { font-size: 11.5px; color: #93A1AF; margin-top: 6px; line-height: 1.5; }
    @media (max-width: 1100px) {
        .kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    }
    @media (max-width: 720px) {
        .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    .kpi-card.warn { border-left-color: #F59E0B; }
    .kpi-card.danger { border-left-color: #EF4444; }
    .kpi-card.info { border-left-color: #3B82F6; }

    /* ---------- 卡片容器 ---------- */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #FFFFFF;
        border-radius: 16px;
    }

    /* ---------- 预警条 ---------- */
    .alert {
        border-radius: 14px;
        padding: 14px 18px;
        font-size: 14px;
        line-height: 1.7;
        margin-bottom: 10px;
        border: 1px solid transparent;
    }
    .alert-ok { background: #ECFDF5; border-color: #A7F3D0; color: #065F46; }
    .alert-info { background: #EFF6FF; border-color: #BFDBFE; color: #1E40AF; }
    .alert-warn { background: #FFFBEB; border-color: #FDE68A; color: #92400E; }
    .alert-danger { background: #FEF2F2; border-color: #FECACA; color: #991B1B; }
    .alert b { font-weight: 700; }

    /* ---------- 报告区 ---------- */
    .report-box {
        background: #FFFFFF;
        border-radius: 18px;
        padding: 8px 26px 22px 26px;
        border: 1px solid #EDF1F5;
        box-shadow: 0 4px 14px rgba(15, 40, 66, 0.05);
    }

    /* ---------- 标签页 ---------- */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background: #FFFFFF;
        padding: 6px;
        border-radius: 14px;
        border: 1px solid #EDF1F5;
    }
    .stTabs [data-baseweb="tab"] {
        height: 42px;
        border-radius: 10px;
        padding: 0 20px;
        font-weight: 600;
        color: #64748B;
    }
    .stTabs [aria-selected="true"] {
        background: #E8F7F1 !important;
        color: #0B7A5B !important;
    }

    /* ---------- 按钮 ---------- */
    .stButton > button {
        border-radius: 12px;
        font-weight: 600;
        border: 1px solid #E2E8F0;
        transition: all 0.18s ease;
    }
    .stButton > button:hover {
        border-color: #0E9F6E;
        color: #0B7A5B;
        transform: translateY(-1px);
    }
    .stDownloadButton > button { border-radius: 12px; font-weight: 600; }
    .stButton > button[kind="primary"],
    .stButton > button[data-testid="stBaseButton-primary"] {
        background: linear-gradient(135deg, #0E9F6E 0%, #12B981 100%);
        color: #FFFFFF !important;
        border: none;
        box-shadow: 0 6px 16px rgba(14, 159, 110, 0.28);
    }
    .stButton > button[kind="primary"]:hover,
    .stButton > button[data-testid="stBaseButton-primary"]:hover {
        background: linear-gradient(135deg, #0B7A5B 0%, #0E9F6E 100%);
        color: #FFFFFF !important;
    }

    /* ---------- 报告正文排版 ---------- */
    .stMarkdown h2 {
        font-size: 19px !important;
        color: #0B7A5B;
        margin-top: 18px;
        padding-bottom: 6px;
        border-bottom: 2px solid #E8F7F1;
    }
    .stMarkdown h3 {
        font-size: 15.5px !important;
        color: #10243A;
        margin-top: 14px;
    }
    .stMarkdown li { line-height: 1.85; }
    .stMarkdown p { line-height: 1.8; }

    /* ---------- 侧边栏 ---------- */
    section[data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid #EDF1F5;
    }
    .side-title {
        font-size: 13px; font-weight: 700; color: #0B7A5B;
        letter-spacing: 1px; margin: 6px 0 10px 2px;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# =============================================================================
# 三、数据层：读取 + 清洗
# =============================================================================

def read_csv_bytes(raw: bytes) -> tuple[pd.DataFrame, str]:
    """按常见中文编码逐个尝试读取 CSV，返回 (数据框, 使用的编码)。"""
    for enc in ("utf-8-sig", "utf-8", "gbk", "gb18030", "big5"):
        try:
            df = pd.read_csv(io.BytesIO(raw), encoding=enc)
            if df.shape[1] >= 2:
                return df, enc
        except UnicodeDecodeError:
            continue
        except Exception:
            continue
    # 最后兜底：当成纯文本按逗号切分
    text = raw.decode("utf-8", errors="ignore")
    df = pd.read_csv(io.StringIO(text), sep=None, engine="python")
    return df, "utf-8(ignore)"


def _norm_col(name: str) -> str:
    """列名归一化：去空格、去括号内容、转小写。"""
    s = str(name).strip()
    s = re.sub(r"[（(].*?[）)]", "", s)
    s = re.sub(r"\s+", "", s)
    return s.lower()


def map_columns(df: pd.DataFrame) -> dict[str, str]:
    """把原始列名映射成标准字段名，返回 {标准字段: 原列名}。"""
    normalized = {_norm_col(c): c for c in df.columns}
    mapping: dict[str, str] = {}
    for field, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            key = _norm_col(alias)
            if key in normalized and normalized[key] not in mapping.values():
                mapping[field] = normalized[key]
                break
    return mapping


def _to_float(value) -> float | None:
    """把 "¥1,234.50元" / "12.5" / "" 等转成 float，无法解析返回 None。"""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if not s or s.lower() in ("nan", "none", "-", "--", "null"):
        return None
    negative = s.startswith("-") or (s.startswith("(") and s.endswith(")"))
    s = re.sub(r"[^\d.]", "", s)
    if s in ("", "."):
        return None
    try:
        num = float(s)
    except ValueError:
        return None
    return -num if negative else num


def _norm_direction(value) -> str:
    """归一化收支方向，默认按支出处理。"""
    s = str(value).strip().lower()
    if any(k in s for k in ("收入", "入账", "收款", "退款", "转入", "income", "入")):
        return "收入"
    return "支出"


def auto_categorize(text: str) -> str:
    """根据备注/商户关键词推断消费分类。"""
    s = str(text).lower()
    for cat, words in CATEGORY_KEYWORDS.items():
        for w in words:
            if w.lower() in s:
                return cat
    return "其他"


def normalize_category(value, fallback_text: str = "") -> str:
    """把原始分类名归一到标准分类集合。"""
    s = str(value).strip()
    if s and s.lower() not in ("nan", "none", ""):
        for cat in CATEGORIES:
            if cat in s or s in cat:
                return cat
        guess = auto_categorize(s)
        if guess != "其他":
            return guess
    guess = auto_categorize(fallback_text)
    return guess if guess else "其他"


def clean_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    数据清洗主流程。返回 (清洗后的数据框, 清洗报告字典)。

    清洗步骤：
      1. 列名标准化映射
      2. 缺失关键列检测
      3. 日期解析与非法日期剔除
      4. 金额解析（去货币符号/千分位）与非法金额剔除
      5. 收支方向识别，负数金额自动识别为收入
      6. 消费分类归一 + 关键词自动补全
      7. 备注补全、空行剔除、完全重复记录去重
      8. 时间派生字段（年/月/日/星期/是否周末）
    """
    report = {
        "raw_rows": len(raw_df),
        "dropped_date": 0,
        "dropped_amount": 0,
        "dropped_zero": 0,
        "dropped_dup": 0,
        "filled_category": 0,
        "clean_rows": 0,
        "encoding_note": "",
        "missing_columns": [],
    }

    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    mapping = map_columns(df)

    # 2. 关键列校验
    if "date" not in mapping or "amount" not in mapping:
        missing = [k for k in ("date", "amount") if k not in mapping]
        report["missing_columns"] = missing
        return pd.DataFrame(), report

    std = pd.DataFrame()
    std["日期"] = df[mapping["date"]]
    std["金额"] = df[mapping["amount"]]
    std["分类原始"] = df[mapping["category"]] if "category" in mapping else ""
    std["备注"] = df[mapping["note"]] if "note" in mapping else ""
    std["收支"] = df[mapping["direction"]] if "direction" in mapping else ""

    # 3. 日期解析
    std["日期"] = pd.to_datetime(std["日期"], errors="coerce", format="mixed")
    bad_date = std["日期"].isna()
    report["dropped_date"] = int(bad_date.sum())
    std = std[~bad_date].copy()

    # 4. 金额解析
    parsed = std["金额"].apply(_to_float)
    std["金额"] = pd.to_numeric(parsed, errors="coerce")
    bad_amt = std["金额"].isna()
    report["dropped_amount"] = int(bad_amt.sum())
    std = std[~bad_amt].copy()

    # 5. 收支方向
    dir_list = ["" if pd.isna(v) else str(v).strip() for v in std["收支"].tolist()]
    if not any(dir_list):
        std["收支"] = ["收入" if v < 0 else "支出" for v in std["金额"]]
    else:
        std["收支"] = [
            _norm_direction(d) if d else ("收入" if v < 0 else "支出")
            for d, v in zip(dir_list, std["金额"])
        ]
    # 备注里有「退款 / 退货」也按收入处理
    std.loc[std["金额"] < 0, "收支"] = "收入"
    std["金额"] = std["金额"].abs()

    # 金额为 0 的记录无分析价值
    zero_mask = std["金额"] <= 0
    report["dropped_zero"] = int(zero_mask.sum())
    std = std[~zero_mask].copy()

    # 6. 分类归一
    cats = []
    filled = 0
    for raw_c, raw_note in zip(std["分类原始"].tolist(), std["备注"].tolist()):
        c = "" if pd.isna(raw_c) else str(raw_c).strip()
        note = "" if pd.isna(raw_note) else str(raw_note)
        if not c or c.lower() in ("nan", "none"):
            filled += 1
            c = ""
        cats.append(normalize_category(c, note))
    std["分类"] = cats
    report["filled_category"] = filled

    # 7. 备注 & 去重
    notes = []
    for v in std["备注"].tolist():
        s = "" if pd.isna(v) else str(v).strip()
        notes.append(s if s and s.lower() not in ("nan", "none") else "未填写备注")
    std["备注"] = notes
    before = len(std)
    std = std.drop_duplicates(subset=["日期", "金额", "分类", "备注", "收支"], keep="first")
    report["dropped_dup"] = int(before - len(std))

    # 8. 派生字段
    std["日期"] = std["日期"].dt.normalize()
    std["月份"] = std["日期"].dt.to_period("M").astype(str)
    std["年"] = std["日期"].dt.year
    std["月"] = std["日期"].dt.month
    std["日"] = std["日期"].dt.day
    std["星期"] = std["日期"].dt.dayofweek.map(
        {0: "周一", 1: "周二", 2: "周三", 3: "周四", 4: "周五", 5: "周六", 6: "周日"}
    )
    std["是否周末"] = std["日期"].dt.dayofweek >= 5

    std = std[["日期", "月份", "年", "月", "日", "星期", "是否周末", "分类", "金额", "收支", "备注"]]
    std = std.sort_values("日期").reset_index(drop=True)

    report["clean_rows"] = len(std)
    return std, report


def month_bounds(month_str: str) -> tuple[date, date, int]:
    """给定 'YYYY-MM'，返回 (当月第一天, 当月最后一天, 当月天数)。"""
    period = pd.Period(month_str, freq="M")
    start = period.start_time.date()
    end = period.end_time.date()
    return start, end, (end - start).days + 1


# =============================================================================
# 四、分析层：统计、预警、异常识别
# =============================================================================

def safe_pct(cur: float, base: float) -> float:
    if not base:
        return 0.0
    return (cur - base) / base * 100.0


def build_stats(df: pd.DataFrame, month: str, budget: float) -> dict:
    """汇总当月所有统计指标，供图表、预警、AI 提示词共用。"""
    start, end, days_in_month = month_bounds(month)
    m_df = df[(df["月份"] == month) & (df["收支"] == "支出")].copy()

    prev_period = pd.Period(month, freq="M") - 1
    prev_month = str(prev_period)
    prev_df = df[(df["月份"] == prev_month) & (df["收支"] == "支出")]

    total = float(m_df["金额"].sum())
    prev_total = float(prev_df["金额"].sum())
    income = float(df[(df["月份"] == month) & (df["收支"] == "收入")]["金额"].sum())

    # 统计天数：已过天数（当月）/ 全月天数（历史月份）
    today = date.today()
    if start <= today <= end:
        elapsed = (today - start).days + 1
        is_current = True
    else:
        elapsed = days_in_month
        is_current = False
    elapsed = max(elapsed, 1)

    daily_avg = total / elapsed
    forecast = daily_avg * days_in_month
    remain = budget - total
    remain_days = max(days_in_month - elapsed, 0) if is_current else 0
    daily_quota = (remain / remain_days) if remain_days > 0 else 0.0
    usage = (total / budget * 100) if budget else 0.0

    # 分类统计
    cat = (m_df.groupby("分类")["金额"].agg(["sum", "count", "mean"])
           .reset_index().rename(columns={"sum": "金额", "count": "笔数", "mean": "单笔均值"}))
    cat = cat.sort_values("金额", ascending=False).reset_index(drop=True)
    cat["占比"] = cat["金额"] / total * 100 if total else 0

    # 每日统计（补齐无消费日）
    date_index = pd.date_range(start, end, freq="D")
    daily = m_df.groupby("日期")["金额"].sum().reindex(date_index, fill_value=0.0)
    daily = daily.reset_index()
    daily.columns = ["日期", "金额"]
    daily["星期"] = daily["日期"].dt.dayofweek.map(
        {0: "周一", 1: "周二", 2: "周三", 3: "周四", 4: "周五", 5: "周六", 6: "周日"}
    )
    daily["周末"] = daily["日期"].dt.dayofweek >= 5
    # 只保留已发生的日期（当月未到未来）
    if is_current:
        daily = daily[daily["日期"].dt.date <= today]

    # 星期分布
    weekday = (m_df.groupby("星期")["金额"].sum()
               .reindex(["周一", "周二", "周三", "周四", "周五", "周六", "周日"], fill_value=0.0))

    # 笔数与极值
    tx_count = int(len(m_df))
    avg_ticket = float(m_df["金额"].mean()) if tx_count else 0.0
    max_row = m_df.loc[m_df["金额"].idxmax()] if tx_count else None
    max_amount = float(max_row["金额"]) if max_row is not None else 0.0
    max_desc = f"{max_row['分类']} · {max_row['备注']}" if max_row is not None else "-"

    # 消费节奏：上半月 vs 下半月
    first_half = float(m_df[m_df["日"] <= 15]["金额"].sum())
    second_half = float(m_df[m_df["日"] > 15]["金额"].sum())

    # 周末 vs 工作日 日均
    weekend_days = daily[daily["周末"]]["金额"]
    workday_days = daily[~daily["周末"]]["金额"]
    weekend_avg = float(weekend_days.mean()) if len(weekend_days) else 0.0
    workday_avg = float(workday_days.mean()) if len(workday_days) else 0.0

    stats = {
        "month": month,
        "month_label": f"{start.year}年{start.month}月",
        "days_in_month": days_in_month,
        "elapsed_days": elapsed,
        "is_current_month": is_current,
        "total": total,
        "prev_total": prev_total,
        "mom_pct": safe_pct(total, prev_total),
        "income": income,
        "surplus": income - total,
        "budget": budget,
        "remain": remain,
        "remain_days": remain_days,
        "daily_quota": daily_quota,
        "daily_avg": daily_avg,
        "forecast": forecast,
        "forecast_over": forecast - budget,
        "usage": usage,
        "tx_count": tx_count,
        "avg_ticket": avg_ticket,
        "max_amount": max_amount,
        "max_desc": max_desc,
        "first_half": first_half,
        "second_half": second_half,
        "weekend_avg": weekend_avg,
        "workday_avg": workday_avg,
        "categories": cat,
        "daily": daily,
        "weekday": weekday,
        "m_df": m_df,
        "prev_total_month": prev_total,
    }
    return stats


def risk_level(stats: dict) -> tuple[str, str, str]:
    """返回 (等级, 颜色class, 说明)。基于预算使用率 + 预测超支。"""
    usage = stats["usage"]
    over = stats["forecast_over"]
    if usage >= 100:
        return "已超支", "danger", "预算已击穿，立即停止非必要消费"
    if usage >= 90 or (stats["is_current_month"] and over > 0 and usage >= 80):
        return "高危", "danger", "按当前节奏月底将超支，需紧急收紧"
    if usage >= 70 or over > 0:
        return "预警", "warn", "消费偏快，建议控制大额支出"
    if usage >= 50:
        return "关注", "info", "节奏正常偏快，保持观察"
    return "健康", "ok", "消费节奏良好，继续保持"


def detect_anomalies(df: pd.DataFrame, stats: dict) -> list[dict]:
    """识别异常消费：大额单笔、单日突增、凌晨冲动消费。"""
    m_df = stats["m_df"]
    alerts: list[dict] = []
    if m_df.empty:
        return alerts

    mean = m_df["金额"].mean()
    std = m_df["金额"].std(ddof=0)
    # 双阈值：既要有统计意义上的偏离，也要有最低金额门槛，避免小额账单被误报
    threshold = max(200.0, mean * 3, mean + 2 * std)

    # 1. 异常大额单笔
    big = m_df[m_df["金额"] >= threshold].sort_values("金额", ascending=False).head(3)
    for _, r in big.iterrows():
        alerts.append({
            "level": "warn",
            "icon": "💸",
            "title": f"大额支出 ¥{r['金额']:,.0f}",
            "desc": f"{r['日期']:%m月%d日} {r['星期']} · {r['分类']} · {r['备注']}"
                    f"（是当月均单笔的 {r['金额'] / mean:.1f} 倍）",
        })

    # 2. 单日消费突增
    daily = stats["daily"]
    if not daily.empty:
        d_mean = daily["金额"].mean()
        spikes = daily[daily["金额"] > max(d_mean * 2.5, 80)].sort_values("金额", ascending=False).head(3)
        for _, r in spikes.iterrows():
            alerts.append({
                "level": "info",
                "icon": "📈",
                "title": f"单日消费 ¥{r['金额']:,.0f}",
                "desc": f"{r['日期']:%m月%d日} {r['星期']} 支出明显高于日均 ¥{d_mean:,.0f}",
            })

    # 3. 月末冲刺（最后 5 天占比过高）
    if stats["days_in_month"] - stats["elapsed_days"] <= 5 and stats["total"] > 0:
        last5 = m_df[m_df["日"] > stats["days_in_month"] - 5]["金额"].sum()
        if last5 / stats["total"] > 0.45:
            alerts.append({
                "level": "warn",
                "icon": "🏃",
                "title": "月末冲刺型消费",
                "desc": f"月末 5 天支出占全月 {last5 / stats['total'] * 100:.0f}%，"
                        f"说明月中预算没控住，钱都堆到最后花",
            })

    # 4. 分类集中度过高
    cat = stats["categories"]
    if not cat.empty and cat.iloc[0]["占比"] > 55:
        alerts.append({
            "level": "info",
            "icon": "🍜",
            "title": f"「{cat.iloc[0]['分类']}」占比 {cat.iloc[0]['占比']:.0f}%",
            "desc": "单一品类占比过高，结构失衡，容易掩盖其他隐性支出",
        })

    return alerts


def build_alerts(stats: dict) -> list[str]:
    """生成预算预警文案（HTML）。"""
    msgs: list[str] = []
    usage, remain, budget = stats["usage"], stats["remain"], stats["budget"]

    if budget <= 0:
        return ['<div class="alert alert-info">⚠️ 还没设置月度预算，去左侧边栏填一个数，我才能帮你算超支风险。</div>']

    if usage >= 100:
        msgs.append(
            f'<div class="alert alert-danger">🚨 <b>预算已超支 ¥{abs(remain):,.0f}</b>'
            f'（已用 {usage:.0f}%）。本月剩余 {stats["remain_days"]} 天，建议只保留餐饮、交通等刚性支出。</div>'
        )
    elif usage >= 85:
        if stats["is_current_month"] and stats["forecast_over"] > 0:
            tail = f'按当前节奏，预计月底将超支 ¥{stats["forecast_over"]:,.0f}。'
        elif stats["is_current_month"]:
            tail = "按当前节奏能勉强用完，几乎没有缓冲，任何额外支出都会直接超支。"
        else:
            tail = f'该月最终结余 ¥{remain:,.0f}，几乎没有冗余。'
        msgs.append(
            f'<div class="alert alert-warn">⚠️ <b>预算即将见底</b>，仅剩 ¥{remain:,.0f}'
            f'（{100 - usage:.1f}%）。{tail}</div>'
        )

    if stats["is_current_month"] and stats["remain_days"] > 0 and remain > 0:
        quota = stats["daily_quota"]
        if stats["daily_avg"] > quota * 1.2:
            msgs.append(
                f'<div class="alert alert-warn">📉 你当前日均花 ¥{stats["daily_avg"]:,.2f}，'
                f'剩余 {stats["remain_days"]} 天想守住预算，日均只能花 <b>¥{quota:,.2f}</b>，'
                f'需要砍掉 {(1 - quota / stats["daily_avg"]) * 100:.0f}% 的日常开销。</div>'
            )
        else:
            msgs.append(
                f'<div class="alert alert-ok">✅ 节奏可控：剩余 {stats["remain_days"]} 天，'
                f'每天可用 <b>¥{quota:,.2f}</b>，当前日均 ¥{stats["daily_avg"]:,.2f}。</div>'
            )

    if stats["mom_pct"] > 20:
        msgs.append(
            f'<div class="alert alert-warn">📊 环比上月上涨 <b>{stats["mom_pct"]:.0f}%</b>'
            f'（¥{stats["prev_total"]:,.0f} → ¥{stats["total"]:,.0f}），注意是否出现了新的固定开销。</div>'
        )
    elif stats["mom_pct"] < -10 and stats["prev_total"] > 0:
        msgs.append(
            f'<div class="alert alert-ok">🎉 环比上月下降 <b>{abs(stats["mom_pct"]):.0f}%</b>，'
            f'省下 ¥{stats["prev_total"] - stats["total"]:,.0f}，继续保持。</div>'
        )

    if not msgs:
        msgs.append('<div class="alert alert-ok">✅ 本月各项指标正常，暂未发现风险信号。</div>')
    return msgs


def local_report(stats: dict) -> str:
    """不调用大模型时的本地规则版报告，保证离线也能出结果。"""
    cat = stats["categories"]
    top = cat.iloc[0] if not cat.empty else None
    level, _, _ = risk_level(stats)

    lines = [f"## 一、消费体检报告（{stats['month_label']}）", ""]
    lines.append(f"**整体评级：{level}**　|　总支出 **¥{stats['total']:,.2f}**"
                 f"　|　预算使用率 **{stats['usage']:.1f}%**")
    lines.append("")
    lines.append(f"- 消费笔数 {stats['tx_count']} 笔，平均单笔 ¥{stats['avg_ticket']:.2f}，"
                 f"最大一笔 ¥{stats['max_amount']:,.0f}（{stats['max_desc']}）")
    lines.append(f"- 日均消费 ¥{stats['daily_avg']:.2f}，按此节奏全月预计 ¥{stats['forecast']:,.0f}"
                 f"（预算 ¥{stats['budget']:,.0f}）")
    if top is not None:
        lines.append(f"- 最大支出品类是「{top['分类']}」，共 ¥{top['金额']:,.0f}，占比 {top['占比']:.0f}%")
    if stats["weekend_avg"] and stats["workday_avg"]:
        ratio = stats["weekend_avg"] / stats["workday_avg"]
        if ratio > 1.5:
            lines.append(f"- 周末日均 ¥{stats['weekend_avg']:.0f}，是工作日（¥{stats['workday_avg']:.0f}）的 {ratio:.1f} 倍，"
                         f"周末是主要的「破防」时段")
    if stats["second_half"] > stats["first_half"] * 1.5 and stats["first_half"] > 0:
        lines.append(f"- 下半月支出 ¥{stats['second_half']:,.0f}，明显高于上半月 ¥{stats['first_half']:,.0f}，"
                     f"存在「前松后紧」的节奏问题")

    lines += ["", "### 主要问题", ""]
    problems = []
    if stats["usage"] > 100:
        problems.append(f"预算已超支 {stats['usage'] - 100:.0f}%，支出明显失控")
    elif stats["usage"] > 90:
        problems.append(f"预算几乎耗尽（已用 {stats['usage']:.1f}%），没有任何缓冲空间")
    if top is not None and top["占比"] > 45:
        problems.append(f"支出结构单一，「{top['分类']}」吃掉近半预算")
    if stats["weekend_avg"] > stats["workday_avg"] * 1.5:
        problems.append("周末消费缺乏约束，是超支的主要来源")
    if stats["tx_count"] and stats["avg_ticket"] > 60:
        problems.append(f"单笔金额偏高（均值 ¥{stats['avg_ticket']:.0f}），小额高频反而更健康")
    if not problems:
        problems.append("暂无明显结构性问题，主要风险在预算执行节奏")
    lines += [f"{i + 1}. {p}" for i, p in enumerate(problems)]

    lines += ["", "## 二、省钱方案", ""]
    plans = []
    if top is not None:
        save = top["金额"] * 0.2
        plans.append(f"**主攻「{top['分类']}」**：这是最大支出盘，压缩 20% 即可省下约 ¥{save:,.0f}/月。"
                     f"做法是给它单独设一个周额度，花完就停。")
    if stats["daily_quota"] > 0:
        plans.append(f"**执行日均额度**：把每日上限设为 ¥{stats['daily_quota']:.0f}，"
                     f"超过就顺延到第二天扣减（用「额度银行」思路，而不是每天清零）。")
    if stats["weekend_avg"] > stats["workday_avg"] * 1.4:
        plans.append("**周末专项管控**：周末出门前先定预算（建议 ≤ 日均 1.5 倍），"
                     "优先选免费或低成本活动，把「逛街—吃饭—奶茶」的连锁消费拆开。")
    plans.append("**设置 24 小时冷静期**：单笔超过 ¥100 的非必需品，先加购物车放一天，"
                 "第二天还想要再买，能过滤掉大部分冲动消费。")
    plans.append("**记账当日完成**：当天的账当天记，拖延记账会让你低估真实支出 20% 以上。")
    if stats["budget"] > 0 and not cat.empty:
        budget_plan = "、".join(
            f"{r['分类']} ¥{stats['budget'] * r['占比'] / 100 * 0.85:,.0f}"
            for _, r in cat.head(3).iterrows()
        )
        plans.append(f"**下月预算分配建议**（总量压缩 15%）：{budget_plan}，"
                     f"其余 ¥{stats['budget'] * 0.15:,.0f} 留作机动。")
    lines += [f"{i + 1}. {p}" for i, p in enumerate(plans)]
    lines += ["", "> 本报告由内置规则引擎生成（未配置 API Key）。配置大模型后可获得更个性化的诊断。"]
    return "\n".join(lines)


# =============================================================================
# 五、大模型调用
# =============================================================================

SYSTEM_PROMPT = """你是一位专精于大学生群体的个人理财规划师，兼具数据分析能力与心理洞察力。
你会收到一名大学生某个月的消费统计数据（JSON），请基于数据给出专业、具体、可执行的诊断。

写作要求：
1. 只输出两个一级标题板块：「## 一、消费体检报告」和「## 二、省钱方案」，不要输出其他一级标题。
2. 体检报告包含：整体评级（健康/关注/预警/高危）、核心发现（3-5 条，必须引用具体数字）、
   消费结构问题、行为习惯问题（如周末破防、月末冲刺、小额高频、大额冲动）、潜在风险。
3. 省钱方案：5-7 条，每条都要有「做什么 + 省多少 + 怎么做」三要素，金额用数据推算，不要空话。
   最后给出一个下月预算分配建议（按品类给出具体金额）。
4. 语气像学长/学姐，直接、具体、不说教，可以适度幽默，但不要夸张。
5. 使用 Markdown：小标题、加粗、列表、必要的表格。全文 800-1200 字。
6. 严禁编造数据中没有的事实；数据不足以判断时，明确说明「数据不足，建议补充记录」。
"""


def build_user_prompt(stats: dict, alerts: list[dict]) -> str:
    """把统计结果压缩成结构化 JSON 交给大模型。"""
    cat = stats["categories"]
    payload = {
        "月份": stats["month_label"],
        "月度预算": round(stats["budget"], 2),
        "总支出": round(stats["total"], 2),
        "上月总支出": round(stats["prev_total"], 2),
        "环比变化百分比": round(stats["mom_pct"], 1),
        "预算使用率百分比": round(stats["usage"], 1),
        "剩余预算": round(stats["remain"], 2),
        "已过天数": stats["elapsed_days"],
        "当月总天数": stats["days_in_month"],
        "日均消费": round(stats["daily_avg"], 2),
        "预测月末总支出": round(stats["forecast"], 2),
        "预测超支金额": round(stats["forecast_over"], 2),
        "消费笔数": stats["tx_count"],
        "平均单笔金额": round(stats["avg_ticket"], 2),
        "最大单笔金额": round(stats["max_amount"], 2),
        "最大单笔说明": stats["max_desc"],
        "上半月支出": round(stats["first_half"], 2),
        "下半月支出": round(stats["second_half"], 2),
        "周末日均": round(stats["weekend_avg"], 2),
        "工作日日均": round(stats["workday_avg"], 2),
        "分类明细": [
            {
                "分类": r["分类"],
                "金额": round(r["金额"], 2),
                "占比": round(r["占比"], 1),
                "笔数": int(r["笔数"]),
                "单笔均值": round(r["单笔均值"], 2),
            }
            for _, r in cat.iterrows()
        ],
        "星期分布": {k: round(float(v), 2) for k, v in stats["weekday"].items()},
        "系统识别的异常信号": [f"{a['title']}：{a['desc']}" for a in alerts],
        "单日消费序列": [
            {"日期": d.strftime("%m-%d"), "金额": round(float(v), 2)}
            for d, v in zip(stats["daily"]["日期"], stats["daily"]["金额"])
        ],
    }
    return (
        "这是我这个月的消费统计，请帮我做消费体检并给出省钱方案：\n\n"
        f"```json\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n```"
    )


def call_llm(messages: list[dict], api_key: str, base_url: str, model: str,
             temperature: float = 0.7, timeout: int = 120) -> str:
    """
    调用兼容 OpenAI 协议的大模型接口（豆包方舟 / DeepSeek / 通义 / Kimi / OpenAI 均可）。
    返回模型输出的 Markdown 文本；失败时抛出异常由上层捕获展示。
    """
    if not api_key:
        raise ValueError("API Key 为空")

    base = base_url.rstrip("/")
    url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "stream": False,
    }

    resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    if resp.status_code != 200:
        raise RuntimeError(f"接口返回 {resp.status_code}：{resp.text[:300]}")

    data = resp.json()
    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as exc:
        raise RuntimeError(f"返回结构异常：{str(data)[:300]}") from exc


def diagnose(stats: dict, alerts: list[dict], api_key: str, base_url: str, model: str) -> tuple[str, bool]:
    """执行诊断。返回 (报告文本, 是否为AI生成)。无 Key 时回退到本地规则报告。"""
    if not api_key.strip():
        return local_report(stats), False
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(stats, alerts)},
    ]
    text = call_llm(messages, api_key.strip(), base_url, model)
    return text, True


# =============================================================================
# 六、可视化层（Plotly）
# =============================================================================

def money(v: float) -> str:
    return f"¥{v:,.0f}" if abs(v) >= 100 else f"¥{v:,.2f}"


def fig_category_pie(stats: dict) -> go.Figure:
    """消费分类环形饼图。"""
    cat = stats["categories"]
    colors = [CATEGORY_COLORS.get(c, "#94A3B8") for c in cat["分类"]]

    fig = go.Figure(
        go.Pie(
            labels=cat["分类"],
            values=cat["金额"],
            hole=0.58,
            marker=dict(colors=colors, line=dict(color="#FFFFFF", width=3)),
            texttemplate="%{label}<br>%{percent}",
            textposition="outside",
            textfont=dict(size=11),
            hovertemplate="<b>%{label}</b><br>金额：¥%{value:,.2f}<br>占比：%{percent}<extra></extra>",
            sort=True,
            direction="clockwise",
        )
    )
    fig.update_layout(
        **{**PLOTLY_LAYOUT, "margin": dict(l=46, r=46, t=48, b=10)},
        title=dict(text="消费分类占比", font=dict(size=16, color="#10243A"), x=0.0),
        showlegend=False,
        height=400,
    )
    fig.add_annotation(
        text=f"<b style='font-size:15px;color:#10243A'>¥{stats['total']:,.0f}</b>",
        x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False, align="center",
    )
    return fig


def fig_daily_line(stats: dict) -> go.Figure:
    """每日消费折线图 + 日均线 + 7日移动平均。"""
    daily = stats["daily"].copy()
    if daily.empty:
        fig = go.Figure()
        fig.update_layout(**PLOTLY_LAYOUT, height=400,
                          title=dict(text="每日消费趋势", x=0.02, font=dict(size=16, color="#10243A")))
        fig.add_annotation(text="本月暂无消费记录", x=0.5, y=0.5, showarrow=False,
                           font=dict(size=14, color="#94A3B8"))
        return fig

    daily["均线"] = daily["金额"].rolling(7, min_periods=1).mean()

    fig = go.Figure()
    # 面积填充
    fig.add_trace(go.Scatter(
        x=daily["日期"], y=daily["金额"],
        mode="lines+markers",
        name="每日支出",
        line=dict(color="#0E9F6E", width=2.4, shape="spline", smoothing=0.6),
        marker=dict(size=7, color="#FFFFFF", line=dict(color="#0E9F6E", width=2)),
        fill="tozeroy",
        fillcolor="rgba(14,159,110,0.10)",
        hovertemplate="<b>%{x|%m月%d日}</b><br>支出：¥%{y:,.2f}<extra></extra>",
    ))
    # 7 日移动平均
    fig.add_trace(go.Scatter(
        x=daily["日期"], y=daily["均线"],
        mode="lines", name="7日均线",
        line=dict(color="#F59E0B", width=1.8, dash="solid"),
        hovertemplate="7日均值：¥%{y:,.2f}<extra></extra>",
    ))
    # 日均参考线
    fig.add_hline(
        y=stats["daily_avg"], line=dict(color="#94A3B8", width=1, dash="dot"),
        annotation_text=f"日均 ¥{stats['daily_avg']:,.0f}",
        annotation_position="top left",
        annotation_font=dict(size=11, color="#64748B"),
    )
    # 周末阴影
    weekends = daily[daily["周末"]]
    for d in weekends["日期"]:
        fig.add_vrect(x0=d - timedelta(hours=12), x1=d + timedelta(hours=12),
                      fillcolor="rgba(148,163,184,0.10)", line_width=0, layer="below")

    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text="每日消费趋势", font=dict(size=16, color="#10243A"), x=0.02),
        height=400,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=0.99, xanchor="right", x=1.0,
                    bgcolor="rgba(255,255,255,0.72)", font=dict(size=11),
                    borderwidth=0, itemsizing="constant"),
        xaxis=dict(showgrid=False, tickformat="%m/%d", rangeslider=dict(visible=False),
                   linecolor="#E2E8F0"),
        yaxis=dict(showgrid=True, gridcolor="#F1F5F9", zeroline=False,
                   tickprefix="¥", linecolor="#E2E8F0"),
    )
    return fig


def fig_budget_gauge(stats: dict) -> go.Figure:
    """预算执行仪表盘（只画弧线，数值由页面渲染，避免小屏重叠）。"""
    usage = stats["usage"]
    value = min(usage, 150)
    color = "#0E9F6E" if usage < 70 else ("#F59E0B" if usage < 90 else "#EF4444")
    fig = go.Figure(go.Indicator(
        mode="gauge",
        value=value,
        gauge=dict(
            axis=dict(range=[0, 150], tickwidth=1, tickcolor="#CBD5E1",
                      tickfont=dict(size=9, color="#94A3B8"),
                      tickvals=[0, 50, 100, 150]),
            bar=dict(color=color, thickness=0.62),
            bgcolor="#F1F5F9",
            borderwidth=0,
            steps=[
                dict(range=[0, 70], color="#ECFDF5"),
                dict(range=[70, 90], color="#FFFBEB"),
                dict(range=[90, 150], color="#FEF2F2"),
            ],
            threshold=dict(line=dict(color="#10243A", width=2), thickness=0.8, value=100),
        ),
    ))
    layout = {**PLOTLY_LAYOUT, "margin": dict(l=30, r=30, t=8, b=4)}
    fig.update_layout(**layout, height=200)
    return fig


def fig_weekday_bar(stats: dict) -> go.Figure:
    """星期消费分布柱状图。"""
    wd = stats["weekday"]
    colors = ["#0E9F6E" if i < 5 else "#F59E0B" for i in range(len(wd))]
    short = [str(x).replace("周", "") for x in wd.index]
    fig = go.Figure(go.Bar(
        x=short, y=list(wd.values),
        customdata=list(wd.index),
        marker=dict(color=colors, cornerradius=8),
        text=[f"¥{v:,.0f}" for v in wd.values],
        textposition="outside",
        textfont=dict(size=10, color="#64748B"),
        hovertemplate="<b>%{customdata}</b><br>支出：¥%{y:,.2f}<extra></extra>",
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text="一周消费分布", font=dict(size=16, color="#10243A"), x=0.02),
        height=320,
        bargap=0.45,
        xaxis=dict(showgrid=False, linecolor="#E2E8F0", title=dict(text="星期", font=dict(size=11)),
                   tickfont=dict(size=12)),
        yaxis=dict(showgrid=True, gridcolor="#F1F5F9", zeroline=False, tickprefix="¥", linecolor="#E2E8F0"),
    )
    return fig


def fig_cumulative(stats: dict) -> go.Figure:
    """累计消费 vs 预算进度线（判断超前还是滞后）。"""
    daily = stats["daily"]
    fig = go.Figure()
    if daily.empty:
        fig.update_layout(**PLOTLY_LAYOUT, height=320,
                          title=dict(text="累计消费 vs 预算节奏", x=0.02, font=dict(size=16, color="#10243A")))
        return fig

    cum = daily["金额"].cumsum()
    fig.add_trace(go.Scatter(
        x=daily["日期"], y=cum, mode="lines", name="累计支出",
        line=dict(color="#0E9F6E", width=2.6),
        fill="tozeroy", fillcolor="rgba(14,159,110,0.08)",
        hovertemplate="<b>%{x|%m月%d日}</b><br>累计：¥%{y:,.0f}<extra></extra>",
    ))
    # 理想预算进度线
    n = len(daily)
    ideal = [stats["budget"] * (i + 1) / stats["days_in_month"] for i in range(n)]
    fig.add_trace(go.Scatter(
        x=daily["日期"], y=ideal, mode="lines", name="理想节奏",
        line=dict(color="#94A3B8", width=1.8, dash="dash"),
        hovertemplate="理想：¥%{y:,.0f}<extra></extra>",
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text="累计消费 vs 预算节奏", font=dict(size=16, color="#10243A"), x=0.02),
        height=320,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=0.99, xanchor="right", x=1.0,
                    bgcolor="rgba(255,255,255,0.72)", font=dict(size=11),
                    borderwidth=0, itemsizing="constant"),
        xaxis=dict(showgrid=False, tickformat="%m/%d", linecolor="#E2E8F0"),
        yaxis=dict(showgrid=True, gridcolor="#F1F5F9", zeroline=False, tickprefix="¥", linecolor="#E2E8F0"),
    )
    return fig


# =============================================================================
# 七、示例数据
# =============================================================================

def generate_demo_data(months: int = 3, seed: int = 42) -> pd.DataFrame:
    """生成一份贴近大学生真实消费的示例账单。"""
    import random

    rnd = random.Random(seed)
    today = date.today()
    rows = []

    templates = {
        "餐饮": ["食堂午饭", "食堂晚饭", "外卖 麻辣烫", "外卖 黄焖鸡", "蜜雪冰城", "瑞幸咖啡",
                 "早餐 包子豆浆", "夜宵 烧烤", "水果店", "零食 便利店", "火锅聚餐"],
        "交通": ["地铁 通勤", "公交", "共享单车", "打车 回学校", "高铁 回家", "滴滴"],
        "购物": ["淘宝 衣服", "京东 洗发水", "拼多多 日用品", "名创优品", "运动鞋", "超市 采购"],
        "学习": ["打印资料", "买教材", "四六级报名", "笔记本", "网课会员", "文具"],
        "娱乐": ["电影票", "游戏充值", "KTV", "剧本杀", "视频会员", "健身房月卡"],
        "住宿": ["宿舍水电费", "洗衣房", "住宿费分摊"],
        "通讯": ["话费充值", "流量包"],
        "医疗": ["校医院挂号", "感冒药", "创可贴"],
        "人情": ["同学生日礼物", "聚餐 AA", "宿舍团建"],
    }
    price_range = {
        "餐饮": (8, 28), "交通": (2, 20), "购物": (25, 140), "学习": (5, 80),
        "娱乐": (15, 90), "住宿": (20, 150), "通讯": (20, 50), "医疗": (10, 60), "人情": (25, 120),
    }
    daily_freq = {"餐饮": 0.85, "交通": 0.5, "购物": 0.11, "学习": 0.07,
                  "娱乐": 0.08, "住宿": 0.04, "通讯": 0.03, "医疗": 0.03, "人情": 0.03}

    for m in range(months):
        # 从当月往前推
        period = pd.Period(today, freq="M") - m
        start = period.start_time.date()
        end = period.end_time.date()
        if end > today:
            end = today
        d = start
        while d <= end:
            is_weekend = d.weekday() >= 5
            for cat, freq in daily_freq.items():
                p = freq * (1.55 if is_weekend and cat in ("餐饮", "娱乐", "购物") else 1.0)
                # 月末冲刺：最后 5 天消费概率上升
                if (end - d).days <= 4:
                    p *= 1.3
                if rnd.random() < p:
                    lo, hi = price_range[cat]
                    amount = round(rnd.uniform(lo, hi), 2)
                    if is_weekend and cat == "娱乐" and rnd.random() < 0.15:
                        amount = round(rnd.uniform(150, 320), 2)
                    rows.append({
                        "日期": d.strftime("%Y-%m-%d"),
                        "分类": cat,
                        "金额": amount,
                        "收支类型": "支出",
                        "备注": rnd.choice(templates[cat]),
                    })
            d += timedelta(days=1)

    # 每月一笔生活费收入
    for m in range(months):
        period = pd.Period(today, freq="M") - m
        rows.append({
            "日期": period.start_time.strftime("%Y-%m-%d"),
            "分类": "其他",
            "金额": rnd.choice([1800, 2000, 2200]),
            "收支类型": "收入",
            "备注": "生活费",
        })

    df = pd.DataFrame(rows)
    df["日期"] = pd.to_datetime(df["日期"])
    return df.sort_values("日期").reset_index(drop=True)


# =============================================================================
# 八、界面渲染
# =============================================================================

def render_hero():
    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-title">💰 {APP_TITLE}</div>
            <div class="hero-sub">{APP_SUBTITLE}</div>
            <div class="hero-tags">
                <span class="hero-tag">智能分类</span>
                <span class="hero-tag">趋势可视化</span>
                <span class="hero-tag">预算超支预警</span>
                <span class="hero-tag">AI 消费体检</span>
                <span class="hero-tag">个性化省钱方案</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi(stats: dict):
    level, cls, _ = risk_level(stats)
    mom = stats["mom_pct"]
    mom_arrow = "▲" if mom > 0 else ("▼" if mom < 0 else "—")
    mom_color = "#EF4444" if mom > 0 else "#0E9F6E"

    cards = [
        ("本月总支出", f"¥{stats['total']:,.2f}",
         f"<span style='color:{mom_color}'>{mom_arrow} {abs(mom):.0f}%</span> 环比上月", ""),
        ("剩余预算", f"¥{stats['remain']:,.2f}",
         f"预算 ¥{stats['budget']:,.0f} · 已用 {stats['usage']:.0f}%",
         "danger" if stats["remain"] < 0 else ("warn" if stats["usage"] > 80 else "")),
        ("日均消费", f"¥{stats['daily_avg']:,.2f}",
         f"已过 {stats['elapsed_days']} 天 · 剩余 {stats['remain_days']} 天", "info"),
        ("预测月末支出", f"¥{stats['forecast']:,.2f}",
         ("预计超支 ¥{:,.0f}".format(stats["forecast_over"]) if stats["forecast_over"] > 0
          else "预计结余 ¥{:,.0f}".format(abs(stats["forecast_over"]))),
         "danger" if stats["forecast_over"] > 0 else ""),
        ("风险等级", level, f"共 {stats['tx_count']} 笔 · 均单笔 ¥{stats['avg_ticket']:.0f}", cls),
    ]

    html_cards = "".join(
        f'<div class="kpi-card {c}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f'</div>'
        for label, value, sub, c in cards
    )
    st.markdown(f'<div class="kpi-grid">{html_cards}</div>', unsafe_allow_html=True)


def render_sidebar() -> dict:
    """侧边栏：数据源、预算、模型配置。返回配置字典。"""
    with st.sidebar:
        st.markdown('<div class="side-title">📂 数据源</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader("上传消费账单 CSV", type=["csv"], label_visibility="collapsed")

        template_df = pd.DataFrame([
            {"日期": "2026-11-01", "分类": "餐饮", "金额": 18.5, "收支类型": "支出", "备注": "食堂午饭"},
            {"日期": "2026-11-02", "分类": "交通", "金额": 4.0, "收支类型": "支出", "备注": "地铁"},
            {"日期": "2026-11-03", "分类": "购物", "金额": 129.0, "收支类型": "支出", "备注": "淘宝 衣服"},
        ])
        st.download_button(
            "⬇️ 下载账单模板 CSV",
            data=template_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="账单模板.csv",
            mime="text/csv",
            width="stretch",
        )
        use_demo = st.checkbox("没有账单？加载示例数据体验", value=False)

        st.divider()
        st.markdown('<div class="side-title">🎯 预算设置</div>', unsafe_allow_html=True)
        budget = st.number_input("月度预算（元）", min_value=0.0, max_value=100000.0,
                                 value=1800.0, step=100.0, format="%.0f")
        st.caption("建议按「生活费 − 强制储蓄」来定，比如生活费 2000，先存 200，预算就是 1800。")

        st.divider()
        st.markdown('<div class="side-title">🤖 大模型配置</div>', unsafe_allow_html=True)
        with st.expander("API 设置（可选）", expanded=not bool(DEFAULT_API_KEY)):
            api_key = st.text_input("API Key", value=DEFAULT_API_KEY, type="password",
                                    placeholder="sk-... / 方舟 AK")
            base_url = st.text_input("接口地址 Base URL", value=DEFAULT_BASE_URL)
            model = st.text_input("模型名称", value=DEFAULT_MODEL)
            st.caption("支持任何兼容 OpenAI 协议的服务，填错地址会报错，可在下方提示里查看原因。")

        st.divider()
        st.caption("🛡️ 数据仅在本机内存中处理，不上传服务器。")

    return {
        "uploaded": uploaded,
        "use_demo": use_demo,
        "budget": float(budget),
        "api_key": api_key,
        "base_url": base_url,
        "model": model,
    }


def render_cleaning_report(report: dict, encoding: str):
    with st.expander("🧹 数据清洗报告（点开查看每一步处理了什么）", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("原始记录", f"{report['raw_rows']} 行")
        c2.metric("清洗后", f"{report['clean_rows']} 行")
        removed = report["raw_rows"] - report["clean_rows"]
        c3.metric("剔除记录", f"{removed} 行")
        c4.metric("文件编码", encoding)

        details = [
            ("列名标准化", "已识别并映射日期 / 金额 / 分类 / 备注 / 收支字段，兼容常见记账 App 导出格式"),
            ("日期解析", f"剔除无法解析日期的记录 {report['dropped_date']} 行"),
            ("金额解析", f"剔除无法解析金额的记录 {report['dropped_amount']} 行（已自动去除 ¥、千分位、'元' 等字符）"),
            ("零金额过滤", f"剔除金额为 0 的记录 {report['dropped_zero']} 行"),
            ("重复去重", f"删除完全重复记录 {report['dropped_dup']} 行"),
            ("分类补全", f"通过关键词规则自动补全分类 {report['filled_category']} 行"),
        ]
        st.markdown("\n".join(f"- **{k}**：{v}" for k, v in details))

        if report["missing_columns"]:
            st.error(f"缺少必要列：{'、'.join(report['missing_columns'])}。"
                     f"请确保 CSV 至少包含「日期」和「金额」两列。")


def render_overview(stats: dict):
    """总览页：KPI + 饼图 + 折线图 + 辅助图表。"""
    render_kpi(stats)
    st.write("")

    left, right = st.columns([1, 1.15])
    with left:
        with st.container(border=True):
            if stats["categories"].empty:
                st.info("本月暂无支出记录")
            else:
                st.plotly_chart(fig_category_pie(stats), width="stretch",
                                config={"displayModeBar": False})
    with right:
        with st.container(border=True):
            st.plotly_chart(fig_daily_line(stats), width="stretch",
                            config={"displayModeBar": False})

    c1, c2 = st.columns([1, 1.15])
    with c1:
        with st.container(border=True):
            st.plotly_chart(fig_weekday_bar(stats), width="stretch",
                            config={"displayModeBar": False})
    with c2:
        with st.container(border=True):
            st.plotly_chart(fig_cumulative(stats), width="stretch",
                            config={"displayModeBar": False})

    # 分类明细表
    cat = stats["categories"]
    if not cat.empty:
        with st.container(border=True):
            st.markdown("##### 📋 分类明细")
            show = cat.copy()
            show["金额"] = show["金额"].map(lambda x: f"¥{x:,.2f}")
            show["单笔均值"] = show["单笔均值"].map(lambda x: f"¥{x:,.2f}")
            show["占比"] = show["占比"].map(lambda x: f"{x:.1f}%")
            st.dataframe(show, width="stretch", hide_index=True, height=320)


def render_alerts(stats: dict, alerts: list[dict]):
    """预警页：预算预警 + 异常消费。"""
    st.markdown("##### 🚨 预算与节奏预警")
    for msg in build_alerts(stats):
        st.markdown(msg, unsafe_allow_html=True)

    st.write("")
    left, right = st.columns([1, 1.6])
    with left:
        with st.container(border=True):
            st.markdown(
                '<div style="font-size:13.5px;font-weight:700;color:#10243A;'
                'margin:2px 0 0 6px;">💰 预算执行率</div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(fig_budget_gauge(stats), width="stretch",
                            config={"displayModeBar": False})
            color = "#0E9F6E" if stats["usage"] < 70 else ("#F59E0B" if stats["usage"] < 90 else "#EF4444")
            st.markdown(
                f'<div style="text-align:center;margin-top:-16px;">'
                f'<div style="font-size:28px;font-weight:700;color:{color};line-height:1.1">'
                f'{stats["usage"]:.1f}%</div>'
                f'<div style="font-size:12px;color:#93A1AF;margin-top:6px;">'
                f'已花 <b style="color:#10243A">¥{stats["total"]:,.0f}</b>'
                f' / 预算 ¥{stats["budget"]:,.0f}</div></div>',
                unsafe_allow_html=True,
            )

    with right:
        with st.container(border=True):
            st.markdown("##### 🔍 异常消费识别")
            if not alerts:
                st.markdown('<div class="alert alert-ok">未发现明显异常，消费结构比较平稳。</div>',
                            unsafe_allow_html=True)
            for a in alerts[:6]:
                st.markdown(
                    f'<div class="alert alert-{a["level"]}">{a["icon"]} <b>{a["title"]}</b><br>'
                    f'<span style="font-size:13px;opacity:.9">{a["desc"]}</span></div>',
                    unsafe_allow_html=True,
                )

    if stats["remain"] > 0 and stats["remain_days"] > 0:
        st.markdown("##### 📅 剩余天数分配建议")
        quota = stats["daily_quota"]
        c1, c2, c3 = st.columns(3)
        c1.markdown(f'<div class="kpi-card info"><div class="kpi-label">剩余天数</div>'
                    f'<div class="kpi-value">{stats["remain_days"]} 天</div>'
                    f'<div class="kpi-sub">今天起到月底</div></div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="kpi-card"><div class="kpi-label">每日额度</div>'
                    f'<div class="kpi-value">¥{quota:,.2f}</div>'
                    f'<div class="kpi-sub">守住预算的日均上限</div></div>', unsafe_allow_html=True)
        c3.markdown(f'<div class="kpi-card warn"><div class="kpi-label">需压缩幅度</div>'
                    f'<div class="kpi-value">{max(0, (1 - quota / stats["daily_avg"]) * 100):.0f}%</div>'
                    f'<div class="kpi-sub">相对当前日均 ¥{stats["daily_avg"]:.0f}</div></div>',
                    unsafe_allow_html=True)


def render_ai_tab(stats: dict, alerts: list[dict], cfg: dict):
    """AI 诊断页。"""
    st.markdown("##### 🤖 AI 消费体检")
    st.caption("把本月统计数据脱敏后发送给大模型，生成「消费体检报告」与「个性化省钱方案」。")

    has_key = bool(cfg["api_key"].strip())
    if not has_key:
        st.markdown(
            '<div class="alert alert-info">💡 当前未配置 API Key，点击诊断将使用<b>内置规则引擎</b>生成报告。'
            '在左侧「大模型配置」里填入 Key 后，可切换为大模型深度诊断。</div>',
            unsafe_allow_html=True,
        )

    col1, col2, col3 = st.columns([1.35, 1, 1.65])
    with col1:
        run = st.button("🚀 生成 AI 诊断报告", type="primary", width="stretch")
    with col2:
        clear = st.button("🗑️ 清空报告", width="stretch")
    with col3:
        st.caption(f"数据范围：{stats['month_label']} · {stats['tx_count']} 笔 · ¥{stats['total']:,.0f}")

    key = f"report_{stats['month']}_{stats['total']:.2f}_{cfg['budget']:.0f}"

    if clear:
        st.session_state.pop(key, None)
        st.session_state.pop(key + "_ai", None)

    if run:
        with st.spinner("正在分析你的消费数据，请稍候…"):
            try:
                text, is_ai = diagnose(stats, alerts, cfg["api_key"], cfg["base_url"], cfg["model"])
                st.session_state[key] = text
                st.session_state[key + "_ai"] = is_ai
            except Exception as exc:  # noqa: BLE001
                st.error(f"调用失败：{exc}")
                st.info("已自动回退到内置规则引擎生成报告。")
                st.session_state[key] = local_report(stats)
                st.session_state[key + "_ai"] = False

    report = st.session_state.get(key)
    if report:
        tag = "大模型生成" if st.session_state.get(key + "_ai") else "规则引擎生成"
        st.markdown(
            f'<div style="font-size:12px;color:#0E9F6E;background:#ECFDF5;'
            f'display:inline-block;padding:4px 12px;border-radius:999px;margin-bottom:8px;">'
            f'✓ 报告已生成 · {tag}</div>',
            unsafe_allow_html=True,
        )
        with st.container(border=True):
            st.markdown(report)
        st.download_button(
            "⬇️ 下载报告（Markdown）",
            data=report.encode("utf-8"),
            file_name=f"消费体检报告_{stats['month']}.md",
            mime="text/markdown",
        )
    else:
        with st.container(border=True):
            st.markdown(
                "<div style='text-align:center;padding:40px 10px;color:#94A3B8;'>"
                "<div style='font-size:38px'>🩺</div>"
                "<div style='margin-top:10px;font-size:15px;color:#64748B'>点击上方按钮，生成你的专属消费体检报告</div>"
                "<div style='margin-top:6px;font-size:13px'>包含：消费评级 · 结构诊断 · 行为问题 · 省钱方案 · 下月预算分配</div>"
                "</div>",
                unsafe_allow_html=True,
            )


def render_detail(df: pd.DataFrame, stats: dict):
    """明细页：可筛选的流水表 + 导出。"""
    st.markdown("##### 📑 消费流水明细")
    m_df = stats["m_df"].copy()

    c1, c2, c3 = st.columns([1.2, 1.2, 2])
    with c1:
        cats = ["全部"] + sorted(m_df["分类"].unique().tolist())
        pick = st.multiselect("分类筛选", cats, default=["全部"])
    with c2:
        max_amt = int(m_df["金额"].max()) + 1 if not m_df.empty else 100
        amt_range = st.slider("金额区间", min_value=0, max_value=max(max_amt, 10),
                              value=(0, max(max_amt, 10)))
    with c3:
        kw = st.text_input("关键词搜索（备注/商户）", placeholder="如：外卖、地铁、淘宝")

    view = m_df.copy()
    if pick and "全部" not in pick:
        view = view[view["分类"].isin(pick)]
    view = view[(view["金额"] >= amt_range[0]) & (view["金额"] <= amt_range[1])]
    if kw.strip():
        view = view[view["备注"].str.contains(kw.strip(), case=False, na=False)]

    show = view[["日期", "星期", "分类", "金额", "备注"]].copy()
    show["日期"] = show["日期"].dt.strftime("%Y-%m-%d")
    st.dataframe(
        show, width="stretch", hide_index=True, height=420,
        column_config={
            "金额": st.column_config.NumberColumn("金额", format="¥%.2f"),
            "分类": st.column_config.TextColumn("分类", width="small"),
        },
    )
    st.caption(f"共 {len(view)} 笔，合计 ¥{view['金额'].sum():,.2f}")

    dl = view[["日期", "分类", "金额", "备注"]].copy()
    dl["日期"] = dl["日期"].dt.strftime("%Y-%m-%d")
    st.download_button(
        "⬇️ 导出筛选结果 CSV",
        data=dl.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"消费明细_{stats['month']}.csv",
        mime="text/csv",
    )


# =============================================================================
# 九、主流程
# =============================================================================

def main():
    render_hero()
    st.write("")

    cfg = render_sidebar()

    # ---------- 数据获取 ----------
    raw_df = None
    source_name = ""
    encoding = ""

    if cfg["uploaded"] is not None:
        raw_bytes = cfg["uploaded"].getvalue()
        try:
            raw_df, encoding = read_csv_bytes(raw_bytes)
            source_name = cfg["uploaded"].name
        except Exception as exc:  # noqa: BLE001
            st.error(f"文件读取失败：{exc}")
            st.stop()
    elif cfg["use_demo"]:
        raw_df = generate_demo_data()
        encoding = "内置示例"
        source_name = "示例数据（近 3 个月）"

    if raw_df is None:
        st.markdown(
            """
            <div class="alert alert-info">
            👋 <b>欢迎使用！</b>三步开始：<br>
            1. 在左侧上传账单 CSV（或勾选「加载示例数据体验」）<br>
            2. 设置你的月度预算<br>
            3. 查看图表预警，点击「AI 诊断」生成体检报告
            </div>
            """,
            unsafe_allow_html=True,
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown('<div class="kpi-card"><div class="kpi-label">STEP 1</div>'
                        '<div class="kpi-value" style="font-size:18px">上传账单</div>'
                        '<div class="kpi-sub">支持微信/支付宝/随手记等导出的 CSV，自动识别中文列名</div></div>',
                        unsafe_allow_html=True)
        with c2:
            st.markdown('<div class="kpi-card info"><div class="kpi-label">STEP 2</div>'
                        '<div class="kpi-value" style="font-size:18px">看板分析</div>'
                        '<div class="kpi-sub">分类占比、每日趋势、星期分布、预算执行一目了然</div></div>',
                        unsafe_allow_html=True)
        with c3:
            st.markdown('<div class="kpi-card warn"><div class="kpi-label">STEP 3</div>'
                        '<div class="kpi-value" style="font-size:18px">AI 诊断</div>'
                        '<div class="kpi-sub">生成消费体检报告与个性化省钱方案，可下载留存</div></div>',
                        unsafe_allow_html=True)
        st.write("")
        st.info("💡 手头没有数据？直接勾选左侧「加载示例数据体验」，立刻看到完整效果。")
        st.stop()

    # ---------- 清洗 ----------
    df, report = clean_data(raw_df)

    if report["missing_columns"]:
        st.error(f"❌ CSV 缺少必要列：{'、'.join(report['missing_columns'])}。"
                 f"📌 至少需要「日期」和「金额」两列，可参考侧边栏下载的模板。")
        st.stop()

    if df.empty:
        st.warning("清洗后没有可用数据，请检查文件格式。")
        render_cleaning_report(report, encoding)
        st.stop()

    st.caption(f"📄 数据源：{source_name}　·　共 {len(df)} 条有效记录　·　"
               f"时间跨度 {df['日期'].min():%Y-%m-%d} ~ {df['日期'].max():%Y-%m-%d}")
    render_cleaning_report(report, encoding)

    # ---------- 月份选择 ----------
    months = sorted(df["月份"].unique().tolist(), reverse=True)
    # 默认选「数据最完整的最近月份」：当月初期记录太少时自动回退到上月
    month_counts = df[df["收支"] == "支出"].groupby("月份").size().to_dict()
    default_idx = 0
    for i, m in enumerate(months):
        if month_counts.get(m, 0) >= 12:
            default_idx = i
            break

    col_a, col_b = st.columns([2, 5])
    with col_a:
        month = st.selectbox("📅 分析周期", months, index=default_idx,
                             format_func=lambda m: f"{pd.Period(m, freq='M').year}年"
                                                   f"{pd.Period(m, freq='M').month}月")
    with col_b:
        st.write("")
        st.caption("💡 月份按账单自动识别；当月记录尚少时会默认展示最近的完整月份。")

    stats = build_stats(df, month, cfg["budget"])
    alerts = detect_anomalies(df, stats)

    st.write("")
    tab1, tab2, tab3, tab4 = st.tabs(["📊 消费总览", "🚨 预警中心", "🩺 AI 诊断", "📑 流水明细"])

    with tab1:
        render_overview(stats)
    with tab2:
        render_alerts(stats, alerts)
    with tab3:
        render_ai_tab(stats, alerts, cfg)
    with tab4:
        render_detail(df, stats)

    st.write("")
    st.markdown(
        '<div style="text-align:center;color:#B6C2CE;font-size:12px;padding:18px 0;">'
        '大学生消费数据智能分析与预警助手 · Python + Streamlit + Pandas + Plotly'
        '</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()