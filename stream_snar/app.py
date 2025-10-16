import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
from statsmodels.tsa.seasonal import seasonal_decompose, STL
warnings.filterwarnings('ignore')
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from prophet import Prophet
import streamlit as st


file = st.file_uploader('**Загрузи файл: Sample - Superstore.xls**')

if file is None:
    st.image('https://www.sostav.ru/blogs/images/feeds/76/151067.jpg')
else:
    # чтение файла и фокус на одной категории
    df = pd.read_excel(file)
    df = df[df['Category'] == 'Furniture'].set_index('Order Date').sort_index()

    # среднее по периодам
    month = df['Sales'].resample('M').mean()
    quarter = df['Sales'].resample('Q').mean()
    week = df['Sales'].resample('W').mean()
    half_yearly_sales = df['Sales'].resample("2Q").mean()
    
    # неделя
    fig, ax = plt.subplots(2, 2, figsize=(20, 20))
    ax[0, 0].plot(week.index, week, marker='o', linestyle='-')
    ax[0, 0].set_title('Продажи по неделям')
    ax[0, 0].set_xlabel('Неделя')
    ax[0, 0].set_ylabel('Сумма продаж')

    # месяц
    ax[0, 1].plot(month.index, month, marker='o', linestyle='-')
    ax[0, 1].set_title('Продажи по месяцам')
    ax[0, 1].set_xlabel('Месяц')
    ax[0, 1].set_ylabel('Сумма продаж')

    # квартал
    ax[1, 0].plot(quarter.index, quarter, marker='o', linestyle='-')
    ax[1, 0].set_title('Продажи по кварталам')
    ax[1, 0].set_xlabel('Квартал')
    ax[1, 0].set_ylabel('Сумма продаж')

    # полугодие
    ax[1, 1].plot(half_yearly_sales.index, half_yearly_sales, marker='o', linestyle='-')
    ax[1, 1].set_title('Продажи по полугодиям')
    ax[1, 1].set_xlabel('Полугодие')
    ax[1, 1].set_ylabel('Сумма продаж')
    ax[1, 1].grid(True)
    ax[1, 1].tick_params(axis='x', rotation=45)
    st.markdown('***1. Усредненная сумма по периодам***')
    st.pyplot(fig)

    # Скользящее
    week_rolling = week.rolling(window=7, min_periods=5).mean().dropna()
    st.markdown('2. Скользящее среднее')
    st.line_chart(week_rolling)
    week_ewn = week.ewm(span=len(week), min_periods=5).mean().dropna()
    st.markdown('3. Взвешенное скользящее среднее')
    st.line_chart(week_ewn)

    a = STL(df['Sales'], period=12)
    res = a.fit()

    # Декомбинизация
    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(10, 8))
    axes[0].plot(res.observed)
    axes[0].set_title('Наблюденные значения')
    axes[1].plot(res.trend)
    axes[1].set_title('Тренд')
    axes[2].plot(res.seasonal)
    axes[2].set_title('Сезонность')
    axes[3].plot(res.resid)
    axes[3].set_title('Остатки')
    st.markdown('4. Декомбинизация')
    st.pyplot(fig)

    # ACF и PACF
    l = 36
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    plot_acf(df['Sales'], ax=axes[0], lags=l)
    plot_pacf(df['Sales'], ax=axes[1], lags=l)
    st.markdown('5. ACF и PACF')
    st.pyplot(fig)

    st.header('Предсказания моделей')
    box = st.selectbox('', ['Выбери модель', 'SARIMAX', 'PROPHET'])
    train = week[week.index.year < 2017]
    test = week[week.index.year >= 2017]
    
    if box == 'Выбери модель':
        st.image('https://memozg.ru/img/posts/11504_66292bbdad06f.webp')


    if box == 'SARIMAX':
        # Моделирование SARIMA
        with st.spinner('Подождите..'):
            model = SARIMAX(
                train,
                order=(2, 1, 2),
                seasonal_order=(1, 1, 1, 52),
                enforce_stationarity=True,
                enforce_invertibility=True
            ).fit()

        # Предсказание
        pred = model.predict(
            start=test.index[0],
            end=test.index[-1]
        )

        # Построй график
        plt.figure(figsize=(12, 6))
        plt.plot(train, label='Обучающие данные')
        plt.plot(test, label='Тестовые данные')
        plt.plot(pred, label='Прогнозы', linestyle='--')
        plt.legend()
        plt.title('SARIMA Прогноз')

        # Вывести график в Streamlit
        st.pyplot(plt.gcf())

    if box == 'PROPHET':
        train = train.reset_index().rename(columns={'Order Date': 'ds', 'Sales': 'y'})
        test = test.reset_index().rename(columns={'Order Date': 'ds', 'Sales': 'y'})

        # Настройки и обучение модели Prophet
        with st.spinner('Подождите..'):
            model = Prophet(
                growth='linear',
                seasonality_mode='additive',
                daily_seasonality=False,
                weekly_seasonality=True,
                yearly_seasonality=True,
                seasonality_prior_scale=10,
                changepoint_prior_scale=0.05,
                n_changepoints=25,
                interval_width=0.95,
                mcmc_samples=0
            )

            model.fit(train)

        # Прогнозируем будущие точки
        pred = model.predict(test)

        # Визуализация графика
        plt.figure(figsize=(14, 7))

        # Исторические данные
        plt.plot(train['ds'], train['y'], label='Исторические данные', color='blue')

        # Прогноз
        plt.plot(pred['ds'], pred['yhat'], label='Прогноз', color='red')
        plt.fill_between(
            pred['ds'],
            pred['yhat_lower'],
            pred['yhat_upper'],
            color='pink',
            alpha=0.3,
            label='Доверительный интервал'
        )

        plt.title('Сравнение прогноза с реальными данными')
        plt.xlabel('Дата')
        plt.ylabel('Значение')
        plt.legend()
        plt.grid(True)

        # Показываем график в Streamlit
        st.pyplot(plt.gcf())
          

