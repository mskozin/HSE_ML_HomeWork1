import streamlit as st
import pandas as pd
import plotly.express as px
import pickle
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="car price prediction", page_icon="🎯", layout="centered")

MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATH = MODEL_DIR / "best_ridge_model.pkl"
FEATURE_NAMES_PATH = MODEL_DIR / "features.pkl"
SCALER_PATH = MODEL_DIR / "full_scaler.pkl"
ENCODER_PATH = MODEL_DIR / "full_encoder.pkl"
DATA_DIR = Path(__file__).resolve().parent / "app_data"


NUMERIC_FEATURE_NAMES = ["year","km_driven","mileage","engine","max_power","seats", "selling_price"]
CATEGORIAL_FEATURE_NAMES = ["fuel", "seller_type", "owner", "transmission"]

@st.cache_resource
def load_model():
    """Загружаем модель через pickle"""
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    with open(FEATURE_NAMES_PATH, 'rb') as f:
        feature_names = pickle.load(f)
    with open(SCALER_PATH, 'rb') as f:
        scaler = pickle.load(f)
    with open(ENCODER_PATH, 'rb') as f:
        encoder = pickle.load(f)
            
    return model, feature_names, scaler, encoder

# Загружаем датафрейм
df = pd.read_csv('app_data/prepared_cars_train.tsv', sep="\t")

# Загружаем модель
try:
    model, all_feature_names, scaler, encoder = load_model()
except Exception as e:
    st.error(f"❌ Ошибка загрузки модели: {e}")
    st.stop()


# --- Основной интерфейс ---
st.title("🚗 Предсказание стоимости автомобилей")


EDA_tab, Coef_tab, Individual_predict_tab = st.tabs(["📊 EDA", "⚖️ Веса обученной модели", "📝 Форма для оценки стоимости автомобиля"])  # Вкладки
with EDA_tab:
    st.subheader("📈 Exploratory Data Analysis")

    # --- Датафрейм ---
    st.markdown("**Тренировочный датафрейм**") 
    st.dataframe(df)

    # --- Числовые характеристики ---
    st.markdown("**Описательные характеристики числовых переменных**") 
    st.table(df.describe().round(2)) 

    # --- Распределение отдельных характеристик ---
    st.markdown("**Распределение числовых переменных в тренировочном датасете**") 
    histogram_feature = st.selectbox("Выберите характеристику для визуализации распределения", NUMERIC_FEATURE_NAMES)
    histogram_bins = st.slider("Количество бинов в гистограмме", 0, 100, 50)
    fig1 = px.histogram(df, x=histogram_feature, nbins=histogram_bins, title=f"Распределение {histogram_feature} автомобилей в тренировочном датасете")
    st.plotly_chart(fig1, use_container_width=True)


    # --- Парное распредение в формате pairplot ---
    st.markdown("**Парное распределение числовых переменных в тренировочном датасете**")
    pair_feature_1 = st.selectbox("Характеристика 1 для визуализации парного распределения", NUMERIC_FEATURE_NAMES)
    pair_feature_2 = st.selectbox("Характеристика 2 для визуализации парного распределения", NUMERIC_FEATURE_NAMES)
    fig2 = px.scatter(df, x=pair_feature_1, y=pair_feature_2)
    st.plotly_chart(fig2, use_container_width=True)


    # --- Корреляционная матрица ---
    st.markdown("**Тепловая карта корреляций между характеристиками автомобиля (включая цену)**")
    correlation_matrix = df.select_dtypes(include=['number']).corr(method='pearson')
    fig3 = plt.figure()
    heatmap = sns.heatmap(correlation_matrix, 
                        annot=True, 
                        fmt=".2f", 
                        cmap='coolwarm',
                        square=True,
                        cbar_kws={
                            'shrink': 0.8,
                            'label': 'Коэффициент корреляции Пирсона'
                        },
                        annot_kws={'size': 12})

    st.pyplot(fig3)
    
    # --- Категориальные переменные ---
    st.markdown("**Описательные характеристики категориальных переменных**") 
    st.table(df.describe(include='object').round(2)) 

    # --- Сравнение стоимости автомобилей разных категорий ---
    st.markdown("**Сравнение стоимости автомобилей разных категорий**")
    box_plot_feature_2 = st.selectbox("Категория для сравнения стоимости автомобиля", CATEGORIAL_FEATURE_NAMES)
    fig4 = px.box(df, x=box_plot_feature_2, y='selling_price', title=f"Распределение стоимости автомобилей в зависимости от {box_plot_feature_2}")
    st.plotly_chart(fig4, use_container_width=True)


with Coef_tab:
    st.subheader("📈 Визуализация весов обученной модели")
    weight_df = pd.DataFrame({"feature":all_feature_names, "weight":model.coef_})
    if st.checkbox("Показать используемые категориальные пременные, закодированные c помощью One-hot encoding"):
        fig5 = px.bar(weight_df, x='feature', y='weight')
        st.plotly_chart(fig5, use_container_width=True)
    else:
        fig5 = px.bar(weight_df.loc[weight_df["feature"].isin(NUMERIC_FEATURE_NAMES)], x='feature', y='weight')
        st.plotly_chart(fig5, use_container_width=True)        



with Individual_predict_tab:
    # --- Форма для предсказания ---
    st.subheader("🔮 Расчитать ожидаемую стоимость автомобиля")

    with st.form("prediction_form"):

        col_left, col_right = st.columns(2)
        input_data = {}
        
        with col_left:
            st.write("**Категориальные:**")
            for col in CATEGORIAL_FEATURE_NAMES:
                unique_vals = sorted(df[col].astype(str).unique().tolist())
                input_data[col] = st.selectbox(col, unique_vals, key=f"cat_{col}")
        
        with col_right:
            st.write("**Числовые:**")
            for col in NUMERIC_FEATURE_NAMES:
                if col == "selling_price": # не используем целевую переменную в качестве предиктора
                    continue 
                val = float(df[col].median())
                input_data[col] = st.number_input(col, value=val, key=f"num_{col}")

        submitted = st.form_submit_button("Расчитать", use_container_width=True)

        


        if submitted:
            try:
                input_df = pd.DataFrame([input_data])
                cat_columns = ["fuel", "seller_type", "transmission", "owner", "seats"]
                input_df_encoded = encoder.transform(input_df[cat_columns])
                input_df_encoded = pd.DataFrame(input_df_encoded, columns=encoder.get_feature_names_out(cat_columns))
                input_df_full_encoded = pd.concat([input_df, input_df_encoded], axis=1)
                input_df_full_encoded = input_df_full_encoded.drop(cat_columns, axis=1)
                input_df_full_encoded_scaled = scaler.transform(input_df_full_encoded)
                sale_price = model.predict(input_df_full_encoded_scaled)
                st.subheader(f"ожидаемая стоимость автомобиля {sale_price[0]:.2f} ")
                
            except Exception as e:
                st.error(f"❌ Ошибка при предсказании: {e}")
