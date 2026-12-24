import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# 2. Загрузка данных
# ============================================================
DATA_DIR = Path(__file__).parent / "data"

@st.cache_data
def load_data():
    orders = pd.read_csv(DATA_DIR / "orders.csv")
    users = pd.read_csv(DATA_DIR / "users.csv")
    items = pd.read_csv(DATA_DIR / "items.csv")
    return orders, users, items


st.title("Дашборд анализа продаж")

orders, users, items = load_data()

# ============================================================
# 3. Объединение таблиц
# ============================================================
df = orders.merge(users, on="user_id", how="left")
df = df.merge(items, on="item_id", how="left")

df["revenue"] = df["quantity"] * df["price_per_unit"]

# ============================================================
# 4. Очистка данных
# ============================================================
numeric_cols = df.select_dtypes(include=["number"]).columns
df[numeric_cols] = df[numeric_cols].fillna(0)

categorical_cols = df.select_dtypes(include=["object"]).columns
df[categorical_cols] = df[categorical_cols].fillna("Unknown")

df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
df["registration_date"] = pd.to_datetime(df["registration_date"], errors="coerce")
df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(0).astype(int)
df["price_per_unit"] = pd.to_numeric(df["price_per_unit"], errors="coerce").fillna(0.0).astype(float)
df["revenue"] = pd.to_numeric(df["revenue"], errors="coerce").fillna(0.0).astype(float)

# ============================================================
# 5. ФИЛЬТРЫ (применяются ко всем вкладкам)
# ============================================================
with st.sidebar:
    st.header("Фильтры")

    min_date = df["order_date"].min().date()
    max_date = df["order_date"].max().date()

    date_range = st.date_input(
        "Диапазон дат заказа",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

    categories = sorted(df["category"].dropna().unique().tolist())
    selected_categories = st.multiselect(
        "Категории товаров",
        options=categories,
        default=categories,
    )

    segments = sorted(df["user_segment"].dropna().unique().tolist())
    selected_segments = st.multiselect(
        "Сегменты пользователей",
        options=segments,
        default=segments,
    )

    st.divider()
    st.caption(f"Всего строк в датасете: **{len(df):,}**")

# Применяем фильтры ко всему DataFrame
filtered = df.copy()

if isinstance(date_range, tuple) and len(date_range) == 2:
    start = pd.to_datetime(date_range[0])
    end = pd.to_datetime(date_range[1]) + pd.Timedelta(days=1)
    filtered = filtered[(filtered["order_date"] >= start) & (filtered["order_date"] < end)]

if selected_categories:
    filtered = filtered[filtered["category"].isin(selected_categories)]
else:
    filtered = filtered.iloc[0:0]

if selected_segments:
    filtered = filtered[filtered["user_segment"].isin(selected_segments)]
else:
    filtered = filtered.iloc[0:0]

# Показываем количество строк после фильтрации в сайдбаре
st.sidebar.caption(f"Строк после фильтрации: **{len(filtered):,}**")

# Если после фильтрации данных нет — предупреждение и остановка
if filtered.empty:
    st.warning("По выбранным фильтрам нет данных. Измените параметры фильтрации.")
    st.stop()

# ============================================================
# 6. Дашборд в Streamlit
# ============================================================
tab_raw, tab_kpi, tab_viz, tab_insights = st.tabs(
    ["Cырые данные", "Ключевые показатели", "Визуализация", "Аналитические выводы"]
)

# ------------------------------------------------------------
# 7. Вкладка «Сырые данные»
# ------------------------------------------------------------
with tab_raw:
    st.subheader("Итоговый DataFrame")
    st.dataframe(filtered, use_container_width=True)
    st.caption(f"Показано строк: {len(filtered)} из {len(df)}")

# ------------------------------------------------------------
# 8. Вкладка «Ключевые показатели»
# ------------------------------------------------------------
with tab_kpi:
    st.subheader("Ключевые показатели")

    total_orders = filtered["order_id"].nunique()
    total_revenue = filtered["revenue"].sum()
    unique_users = filtered["user_id"].nunique()
    avg_check = total_revenue / total_orders if total_orders > 0 else 0

    col1, col2 = st.columns(2)
    col1.metric("Общее количество заказов", f"{total_orders:,}")
    col2.metric("Общая выручка", f"{total_revenue:,.2f} ₽")
    col3, col4 = st.columns(2)
    col3.metric("Уникальных пользователей", f"{unique_users:,}")
    col4.metric("Средний чек", f"{avg_check:,.2f} ₽")

# ------------------------------------------------------------
# 9. Вкладка «Визуализация»
# ------------------------------------------------------------
with tab_viz:
    st.subheader("Топ-10 товаров по выручке")
    top_items = (
        filtered.groupby("item_name")["revenue"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    ax1.barh(top_items.index[::-1], top_items.values[::-1], color="steelblue")
    ax1.set_xlabel("Выручка, ₽")
    ax1.set_title("Топ-10 товаров по выручке")
    st.pyplot(fig1)

    st.subheader("Выручка по категориям товаров")
    cat_revenue = filtered.groupby("category")["revenue"].sum().sort_values(ascending=False)
    fig2, ax2 = plt.subplots(figsize=(8, 8))
    ax2.pie(cat_revenue.values, labels=cat_revenue.index, autopct="%1.1f%%", startangle=90)
    ax2.set_title("Доля категорий в общей выручке")
    st.pyplot(fig2)

    st.subheader("Зависимость количества заказов от дня недели")
    filtered["weekday"] = filtered["order_date"].dt.day_name()
    weekday_order = [
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"
    ]
    weekday_counts = (
        filtered.groupby("weekday")["order_id"]
        .nunique()
        .reindex(weekday_order)
        .fillna(0)
    )
    fig3, ax3 = plt.subplots(figsize=(10, 5))
    ax3.bar(weekday_counts.index, weekday_counts.values, color="coral")
    ax3.set_xlabel("День недели")
    ax3.set_ylabel("Количество заказов")
    ax3.set_title("Количество заказов по дням недели")
    plt.xticks(rotation=45)
    st.pyplot(fig3)

# ------------------------------------------------------------
# 10. Вкладка «Аналитические выводы»
# ------------------------------------------------------------
with tab_insights:
    st.subheader("Аналитические выводы")

    top_category = cat_revenue.idxmax()
    top_category_share = cat_revenue.max() / cat_revenue.sum() * 100
    top_item = top_items.idxmax()
    top_item_revenue = top_items.max()

    weekday_ru = {
        "Monday": "понедельник", "Tuesday": "вторник", "Wednesday": "среда",
        "Thursday": "четверг", "Friday": "пятница", "Saturday": "суббота",
        "Sunday": "воскресенье",
    }
    peak_day_en = weekday_counts.idxmax()
    peak_day_ru = weekday_ru.get(peak_day_en, peak_day_en)
    weekend_orders = weekday_counts.get("Saturday", 0) + weekday_counts.get("Sunday", 0)
    weekday_orders = weekday_counts.sum() - weekend_orders

    st.markdown(f"""
* **Основная выручка приходится на категорию «{top_category}»** — её доля составляет **{top_category_share:.1f}%** от общей выручки.
* **Товар «{top_item}» является лидером продаж** по выручке — **{top_item_revenue:,.2f} ₽**.
* **Пик заказов наблюдается в {peak_day_ru}** — {int(weekday_counts.max())} заказов.
* Суммарно за выходные (суббота + воскресенье) оформлено **{int(weekend_orders)}** заказов против **{int(weekday_orders)}** за будние дни.
* Средний чек составляет **{avg_check:,.2f} ₽**, общая выручка — **{total_revenue:,.2f} ₽** при **{total_orders}** заказах.
""")