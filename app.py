from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).parent


@st.cache_resource
def load_model():
    with open(BASE_DIR / 'model.pickle', 'rb') as file:
        return pickle.load(file)


saved = load_model()
model = saved['model']
features = saved['features']
medians = saved['medians']
prep = model.named_steps['prep']
encoder = prep.named_transformers_['cat']

st.title('Предсказание стоимости автомобиля')

with st.form('car'):
    left, right = st.columns(2)
    with left:
        year = st.number_input('Год выпуска', min_value=1983, max_value=2020, value=int(medians['year']))
        km_driven = st.number_input('Пробег, км', min_value=0, value=int(medians['km_driven']))
        mileage = st.number_input('Экономичность (км/л или км/кг)', min_value=0.0, value=float(medians['mileage']))
        engine = st.number_input('Объем двигателя, см3', min_value=1, value=int(medians['engine']))
        max_power = st.number_input('Мощность, bhp', min_value=0.0, value=float(medians['max_power']))
    with right:
        fuel = st.selectbox('Топливо', encoder.categories_[0].tolist())
        seller_type = st.selectbox('Тип продавца', encoder.categories_[1].tolist())
        transmission = st.selectbox('Коробка передач', encoder.categories_[2].tolist())
        owner = st.selectbox('Владельцы', encoder.categories_[3].tolist())
        seats = st.selectbox('Количество мест', encoder.categories_[4].tolist(), index=encoder.categories_[4].tolist().index(5))
    submitted = st.form_submit_button('Предсказать')

if submitted:
    car = pd.DataFrame([{
        'year': year, 'km_driven': km_driven, 'mileage': mileage,
        'engine': engine, 'max_power': max_power, 'fuel': fuel,
        'seller_type': seller_type, 'transmission': transmission,
        'owner': owner, 'seats': seats
    }])
    prediction = model.predict(car[features].fillna(medians))[0]
    st.metric('Прогноз стоимости (в единицах selling_price)', f'{prediction:,.0f}')
    if prediction < 0:
        st.warning('Модель дала отрицательный прогноз. Для такой комбинации признаков результат ненадежен.')

st.subheader('Коэффициенты модели')
weights = pd.Series(model.named_steps['model'].coef_, index=prep.get_feature_names_out()).sort_values()
fig, ax = plt.subplots(figsize=(9, 8))
weights.plot.barh(ax=ax)
ax.set_xlabel('Коэффициент')
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)
st.caption('Числовые признаки стандартизированы, категориальные закодированы с удалением первой категории.')

st.subheader('EDA тренировочной выборки')
st.write('Распределения числовых признаков')
st.image(str(BASE_DIR / 'pairplot.png'))
st.write('Корреляции числовых признаков')
st.image(str(BASE_DIR / 'correlation.png'))
st.write('Распределение цены по типу коробки передач')
st.image(str(BASE_DIR / 'transmission.png'))
