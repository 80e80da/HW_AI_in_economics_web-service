import streamlit as st
import torch
import pandas as pd
from model import Predictor

st.set_page_config(page_title="Name Generator", layout="centered")
st.title("Генератор имён с нейросетью")
st.markdown("Загрузите обученную модель (файл `.pt`) и получите предсказание следующей буквы или целое имя.")

# Инициализация session_state для хранения результатов генерации
if 'generated_name' not in st.session_state:
    st.session_state.generated_name = None
    st.session_state.generation_steps = None
    st.session_state.generation_temperature = 1.0

# Загрузка файла модели
uploaded_file = st.file_uploader("Выберите файл модели", type=["pt"])

if uploaded_file is not None:
    try:
        # Сохраняем загруженный файл во временное место
        with open("temp_model.pt", "wb") as f:
            f.write(uploaded_file.getbuffer())

        # Загружаем модель
        predictor = Predictor("temp_model.pt")
        st.success("Модель успешно загружена!")

        # Две вкладки: предсказание следующей буквы и генерация имени
        tab1, tab2 = st.tabs(["Предсказать букву", "Сгенерировать имя"])

        with tab1:
            st.subheader("Предсказание следующей буквы")
            context = st.text_input("Введите начало имени (можно меньше длины контекста):", value="em")
            if st.button("Предсказать"):
                if len(context) == 0:
                    st.warning("Введите хотя бы один символ.")
                else:
                    try:
                        next_char = predictor.predict(context)
                        st.success(f"Следующая буква: **{next_char}**")
                    except Exception as e:
                        st.error(f"Ошибка при предсказании: {e}")

        with tab2:
            st.subheader("Генерация имени целиком")

            # Настройка температуры
            temperature = st.slider(
                "Температура генерации",
                min_value=0.1, max_value=2.0, value=1.0, step=0.1,
                help="Чем выше температура, тем более случайные имена. При низкой температуре выбор становится почти детерминированным."
            )

            seed = st.number_input("Seed для генерации (необязательно)", min_value=0, value=42, step=1)

            col1, col2 = st.columns(2)
            with col1:
                generate_btn = st.button("Сгенерировать")
            with col2:
                if st.session_state.generated_name:
                    st.download_button(
                        label="Скачать имя",
                        data=st.session_state.generated_name,
                        file_name="generated_name.txt",
                        mime="text/plain"
                    )

            if generate_btn:
                try:
                    name, steps = predictor.generate_with_steps(
                        temperature=temperature,
                        seed=int(seed)
                    )
                    st.session_state.generated_name = name
                    st.session_state.generation_steps = steps
                    st.session_state.generation_temperature = temperature
                except Exception as e:
                    st.error(f"Ошибка при генерации: {e}")

            # Отображение результата и визуализации
            if st.session_state.generated_name:
                st.success(f"Сгенерированное имя: **{st.session_state.generated_name}**")

                # Показываем пошаговую динамику, если температура совпадает с последней использованной
                if st.session_state.generation_steps and temperature == st.session_state.generation_temperature:
                    st.subheader("Динамика генерации")
                    df = pd.DataFrame(st.session_state.generation_steps)
                    # Форматируем вероятность в проценты
                    df['probability'] = df['probability'].apply(lambda p: f"{p:.2%}")
                    st.dataframe(df, use_container_width=True)

    except Exception as e:
        st.error(f"Не удалось загрузить модель: {e}. Убедитесь, что файл содержит все необходимые ключи (C, W1, b1, W2, b2, stoi, itos, block_size).")

else:
    st.info("Ожидание загрузки файла модели...")
    st.markdown("""
    **Формат файла**: файл `.pt`, полученный после обучения нейросети (см. ноутбук).  
    Внутри должен быть словарь с ключами: `C`, `W1`, `b1`, `W2`, `b2`, `stoi`, `itos`, `block_size`.
    """)