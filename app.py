"""Интерактивная модель «хищник — жертва» на Streamlit.

Все модели решаются самостоятельно реализованным методом Рунге — Кутты 4-го порядка.
Для модели с запаздыванием используется постоянная предыстория и линейная интерполяция.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st


# Начальные условия и параметры интегрирования фиксированы, как договорились.
X0 = 20.0
Y0 = 5.0
T_END = 50.0
STEP = 0.05
STEPS_COUNT = int(round(T_END / STEP))

BASE_MODEL = "Обычная модель"
K_MODEL = "С ограничением ресурсов (K)"
E_MODEL = "С отловом (E)"
TAU_MODEL = "С запаздыванием (τ)"
MODELS = [BASE_MODEL, K_MODEL, E_MODEL, TAU_MODEL]

DEFAULTS = {
    "model_choice": BASE_MODEL,
    "alpha": 1.0,
    "beta": 0.10,
    "delta": 0.05,
    "gamma": 0.50,
    "capacity_k": 50.0,
    "harvest_e": 0.10,
    "delay_tau": 0.10,
}


class IntegrationError(Exception):
    """Ошибка, возникающая, если численное решение теряет устойчивость."""


def _check_state(state: np.ndarray, step_number: int) -> None:
    """Проверяет, что численное решение осталось конечным и физически допустимым."""
    if not np.all(np.isfinite(state)):
        raise IntegrationError(
            f"Получены некорректные численные значения на шаге {step_number}. "
            "Попробуйте изменить параметры."
        )

    if np.max(np.abs(state)) > 1e7:
        raise IntegrationError(
            "Численное решение стало слишком большим и потеряло устойчивость. "
            "Попробуйте изменить параметры модели."
        )

    if np.min(state) < -1e-5:
        raise IntegrationError(
            "Численное решение стало отрицательным. При выбранных параметрах "
            "шаг интегрирования может быть недостаточно мал. Попробуйте изменить параметры."
        )


def _ordinary_rhs(
    state: np.ndarray,
    alpha: float,
    beta: float,
    delta: float,
    gamma: float,
    model: str,
    extra_parameter: float | None,
) -> np.ndarray:
    """Правая часть обычных систем без запаздывания."""
    x, y = state

    if model == BASE_MODEL:
        dx = alpha * x - beta * x * y
        dy = delta * x * y - gamma * y
    elif model == K_MODEL:
        if extra_parameter is None:
            raise ValueError("Для модели с ограничением ресурсов не задан K.")
        carrying_capacity = extra_parameter
        dx = alpha * x * (1.0 - x / carrying_capacity) - beta * x * y
        dy = delta * x * y - gamma * y
    elif model == E_MODEL:
        if extra_parameter is None:
            raise ValueError("Для модели с отловом не задан E.")
        harvest = extra_parameter
        dx = alpha * x - beta * x * y - harvest * x
        dy = delta * x * y - gamma * y - harvest * y
    else:
        raise ValueError(f"Неизвестная модель: {model}")

    return np.array([dx, dy], dtype=float)


def solve_without_delay(
    model: str,
    alpha: float,
    beta: float,
    delta: float,
    gamma: float,
    extra_parameter: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Решает обычную систему методом Рунге — Кутты 4-го порядка."""
    times = np.arange(STEPS_COUNT + 1, dtype=float) * STEP
    values = np.zeros((STEPS_COUNT + 1, 2), dtype=float)
    values[0] = [X0, Y0]

    def f(state: np.ndarray) -> np.ndarray:
        return _ordinary_rhs(
            state, alpha, beta, delta, gamma, model, extra_parameter
        )

    for i in range(STEPS_COUNT):
        current = values[i]

        k1 = f(current)
        k2 = f(current + STEP * k1 / 2.0)
        k3 = f(current + STEP * k2 / 2.0)
        k4 = f(current + STEP * k3)

        next_state = current + (STEP / 6.0) * (
            k1 + 2.0 * k2 + 2.0 * k3 + k4
        )
        _check_state(next_state, i + 1)
        values[i + 1] = next_state

    return times, values


def solve_with_delay(
    alpha: float,
    beta: float,
    delta: float,
    gamma: float,
    tau: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Решает систему с запаздыванием методом RK4.

    При t <= 0 задаётся постоянная предыстория x(t)=X0, y(t)=Y0.
    Для значений между узлами сетки применяется линейная интерполяция.
    Требование tau >= STEP гарантирует, что на стадиях RK4 используются
    только уже известные значения прошлого решения.
    """
    if tau < STEP:
        raise ValueError(f"Для модели с запаздыванием τ должно быть не меньше {STEP}.")

    times = np.arange(STEPS_COUNT + 1, dtype=float) * STEP
    values = np.zeros((STEPS_COUNT + 1, 2), dtype=float)
    values[0] = [X0, Y0]

    def state_from_past(query_time: float, last_known_index: int) -> np.ndarray:
        """Возвращает x и y в прошлом моменте времени."""
        if query_time <= 0.0:
            return np.array([X0, Y0], dtype=float)

        known_times = times[: last_known_index + 1]
        known_values = values[: last_known_index + 1]
        return np.array(
            [
                np.interp(query_time, known_times, known_values[:, 0]),
                np.interp(query_time, known_times, known_values[:, 1]),
            ],
            dtype=float,
        )

    def delayed_rhs(state: np.ndarray, delayed_state: np.ndarray) -> np.ndarray:
        x, y = state
        delayed_x, delayed_y = delayed_state
        dx = alpha * x - beta * x * y
        dy = delta * delayed_x * delayed_y - gamma * y
        return np.array([dx, dy], dtype=float)

    for i in range(STEPS_COUNT):
        current_time = times[i]
        current_state = values[i]

        # На каждой стадии RK4 берём запаздывающие значения в свой момент времени.
        past_1 = state_from_past(current_time - tau, i)
        k1 = delayed_rhs(current_state, past_1)

        stage_time_2 = current_time + STEP / 2.0
        past_2 = state_from_past(stage_time_2 - tau, i)
        k2 = delayed_rhs(current_state + STEP * k1 / 2.0, past_2)
        k3 = delayed_rhs(current_state + STEP * k2 / 2.0, past_2)

        stage_time_4 = current_time + STEP
        past_4 = state_from_past(stage_time_4 - tau, i)
        k4 = delayed_rhs(current_state + STEP * k3, past_4)

        next_state = current_state + (STEP / 6.0) * (
            k1 + 2.0 * k2 + 2.0 * k3 + k4
        )
        _check_state(next_state, i + 1)
        values[i + 1] = next_state

    return times, values


def get_equations(model: str) -> str:
    """Возвращает формулу выбранной модели в LaTeX."""
    if model == BASE_MODEL:
        return (
            r"\begin{cases}"
            r"\frac{dx}{dt}=\alpha x-\beta xy \\"
            r"\frac{dy}{dt}=\delta xy-\gamma y"
            r"\end{cases}"
        )
    if model == K_MODEL:
        return (
            r"\begin{cases}"
            r"\frac{dx}{dt}=\alpha x\left(1-\frac{x}{K}\right)-\beta xy \\"
            r"\frac{dy}{dt}=\delta xy-\gamma y"
            r"\end{cases}"
        )
    if model == E_MODEL:
        return (
            r"\begin{cases}"
            r"\frac{dx}{dt}=\alpha x-\beta xy-Ex \\"
            r"\frac{dy}{dt}=\delta xy-\gamma y-Ey"
            r"\end{cases}"
        )
    return (
        r"\begin{cases}"
        r"\frac{dx}{dt}=\alpha x-\beta xy \\"
        r"\frac{dy}{dt}=\delta x(t-\tau)y(t-\tau)-\gamma y(t)"
        r"\end{cases}"
    )


def reset_settings() -> None:
    """Возвращает все элементы интерфейса к исходным значениям."""
    for key, value in DEFAULTS.items():
        st.session_state[key] = value


def make_time_series(times: np.ndarray, values: np.ndarray) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=times,
            y=values[:, 0],
            mode="lines",
            name="Жертвы x(t)",
            line={"width": 2},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=times,
            y=values[:, 1],
            mode="lines",
            name="Хищники y(t)",
            line={"width": 2},
        )
    )
    fig.update_layout(
        xaxis_title="Время t",
        yaxis_title="Численность",
        legend={"orientation": "h", "y": 1.12, "x": 0},
        margin={"l": 10, "r": 10, "t": 25, "b": 10},
        hovermode="x unified",
    )
    return fig


def make_phase_portrait(values: np.ndarray) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=values[:, 0],
            y=values[:, 1],
            mode="lines",
            name="Траектория",
            line={"width": 2},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[values[0, 0]],
            y=[values[0, 1]],
            mode="markers",
            name="Начало",
            marker={"size": 9, "symbol": "circle"},
        )
    )
    fig.update_layout(
        xaxis_title="Жертвы x",
        yaxis_title="Хищники y",
        showlegend=True,
        legend={"orientation": "h", "y": 1.12, "x": 0},
        margin={"l": 10, "r": 10, "t": 25, "b": 10},
    )
    return fig


# ------------------------------ Интерфейс ----------------------------------

st.set_page_config(
    page_title="Модель «Хищник — жертва»",
    page_icon="📈",
    layout="wide",
)

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value

st.title("Модель «Хищник — жертва»")
st.caption(
    "Интерактивное решение системы дифференциальных уравнений "
    "методом Рунге — Кутты 4-го порядка."
)

with st.sidebar:
    st.header("Параметры")
    st.selectbox("Выберите модель", MODELS, key="model_choice")

    st.markdown("**Общие параметры**")
    st.slider("α — рождаемость жертв", 0.10, 2.00, step=0.05, key="alpha", format="%.2f")
    st.slider("β — влияние хищников", 0.01, 0.30, step=0.01, key="beta", format="%.2f")
    st.slider("δ — рост хищников", 0.005, 0.150, step=0.005, key="delta", format="%.3f")
    st.slider("γ — смертность хищников", 0.05, 1.00, step=0.05, key="gamma", format="%.2f")

    selected_model = st.session_state["model_choice"]
    extra_parameter: float | None = None

    if selected_model == K_MODEL:
        st.markdown("**Дополнительный параметр**")
        extra_parameter = st.slider(
            "K — ёмкость среды", 10.0, 200.0, step=1.0,
            key="capacity_k", format="%.0f"
        )
    elif selected_model == E_MODEL:
        st.markdown("**Дополнительный параметр**")
        extra_parameter = st.slider(
            "E — интенсивность отлова", 0.0, 0.50, step=0.01,
            key="harvest_e", format="%.2f"
        )
    elif selected_model == TAU_MODEL:
        st.markdown("**Дополнительный параметр**")
        extra_parameter = st.slider(
            "τ — время запаздывания", STEP, 0.50, step=0.05,
            key="delay_tau", format="%.2f"
        )

    st.button("Сбросить настройки", on_click=reset_settings, use_container_width=True)

# Вывод формулы выбранной системы.
st.subheader("Система уравнений")
st.latex(get_equations(selected_model))

if selected_model == TAU_MODEL:
    st.caption(
        "Для запаздывания используется постоянная начальная история "
        "x(t)=20 и y(t)=5 при t ≤ 0."
    )

# Решение выбранной системы.
alpha = float(st.session_state["alpha"])
beta = float(st.session_state["beta"])
delta = float(st.session_state["delta"])
gamma = float(st.session_state["gamma"])

try:
    if selected_model == TAU_MODEL:
        times, solution = solve_with_delay(
            alpha, beta, delta, gamma, float(extra_parameter)
        )
    else:
        times, solution = solve_without_delay(
            selected_model,
            alpha,
            beta,
            delta,
            gamma,
            extra_parameter,
        )

    st.caption(
        f"Начальные условия: x₀ = {X0:g}, y₀ = {Y0:g} · "
        f"Интервал: 0–{T_END:g} · Шаг: h = {STEP:g}"
    )

    left_chart, right_chart = st.columns(2)
    with left_chart:
        st.subheader("Временной ряд")
        st.plotly_chart(make_time_series(times, solution), use_container_width=True)
    with right_chart:
        st.subheader("Фазовый портрет")
        st.plotly_chart(make_phase_portrait(solution), use_container_width=True)

except (IntegrationError, ValueError, FloatingPointError) as error:
    st.error(str(error))
    st.info(
        "Измените один или несколько параметров. После изменения программа "
        "автоматически пересчитает модель."
    )
