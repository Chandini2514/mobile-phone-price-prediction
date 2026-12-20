from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error


st.set_page_config(
    page_title="Mobile Price Prediction",
    page_icon="📱",
    layout="wide",
)


@st.cache_resource
def train_model():
    csv_path = Path(__file__).resolve().parent / "mobile-phone-price.csv"
    df = pd.read_csv(csv_path)

    df["Ram"] = df["Ram"].astype(str).str.extract(r"(\d+)").astype(float)
    df["Battery"] = df["Battery"].astype(str).str.extract(r"(\d+)").astype(float)
    df["Inbuilt_memory"] = df["Inbuilt_memory"].astype(str).str.extract(r"(\d+)").astype(float)
    df["Camera"] = df["Camera"].astype(str).str.extract(r"(\d+)").astype(float)
    df["Display"] = df["Display"].astype(str).str.extract(r"(\d+\.?\d*)").astype(float)
    df["Price"] = df["Price"].astype(str).str.replace(",", "", regex=False).astype(float)
    df = df.dropna()

    features = [
        "Rating",
        "Spec_score",
        "Ram",
        "Battery",
        "Display",
        "Camera",
        "Inbuilt_memory",
    ]
    X = df[features]
    y = df["Price"]

    model = LinearRegression()
    model.fit(X, y)
    predictions = model.predict(X)
    rmse = float(np.sqrt(mean_squared_error(y, predictions)))

    return model, float(model.score(X, y)), rmse, len(df)


model, model_score, model_rmse, data_points = train_model()

st.session_state.setdefault("authenticated", False)
st.session_state.setdefault("username", "")
st.session_state.setdefault("page", "Dashboard")
st.session_state.setdefault("history", [])
st.session_state.setdefault("users", {
    "admin": "admin",
    "demo": "demo123",
    "tester": "test123",
})


def set_auth_page(page):
    st.session_state.page = page


def login_page():
    col1, col2, col3 = st.columns([1, 1.25, 1])
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("## Welcome back")
        st.caption("Sign in to open the mobile price dashboard")

        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign in", width="stretch")

            if submitted:
                if st.session_state.users.get(username) == password:
                    st.session_state.authenticated = True
                    st.session_state.username = username
                    st.session_state.page = "Dashboard"
                    st.success("Login successful")
                    st.rerun()
                else:
                    st.error("Invalid username or password")

        st.divider()
        left, right = st.columns(2)
        left.button("Create account", width="stretch", on_click=set_auth_page, args=("Sign up",))
        right.button("Forgot password", width="stretch", on_click=set_auth_page, args=("Reset password",))
        st.caption("Demo account: `demo` / `demo123`")


def signup_page():
    col1, col2, col3 = st.columns([1, 1.25, 1])
    with col2:
        st.markdown("## Create account")
        with st.form("signup_form"):
            username = st.text_input("Choose a username")
            password = st.text_input("Choose a password", type="password")
            confirm_password = st.text_input("Confirm password", type="password")
            submitted = st.form_submit_button("Create account", width="stretch")

            if submitted:
                if not username or not password:
                    st.error("Please enter a username and password")
                elif username in st.session_state.users:
                    st.error("Username already exists")
                elif password != confirm_password:
                    st.error("Passwords do not match")
                else:
                    st.session_state.users[username] = password
                    st.success("Account created. Please sign in.")
                    st.session_state.page = "Sign in"
                    st.rerun()

        st.button("Back to sign in", width="stretch", on_click=set_auth_page, args=("Sign in",))


def reset_password_page():
    col1, col2, col3 = st.columns([1, 1.25, 1])
    with col2:
        st.markdown("## Reset password")
        with st.form("reset_form"):
            username = st.text_input("Username")
            new_password = st.text_input("New password", type="password")
            confirm_password = st.text_input("Confirm new password", type="password")
            submitted = st.form_submit_button("Reset password", width="stretch")

            if submitted:
                if username not in st.session_state.users:
                    st.error("No account found with that username")
                elif not new_password:
                    st.error("Please enter a new password")
                elif new_password != confirm_password:
                    st.error("Passwords do not match")
                else:
                    st.session_state.users[username] = new_password
                    st.success("Password updated. Please sign in.")
                    st.session_state.page = "Sign in"
                    st.rerun()

        st.button("Back to sign in", width="stretch", on_click=set_auth_page, args=("Sign in",))


def dashboard_page():
    st.title("Mobile Price Prediction")
    st.caption("Estimate a smartphone price from its specifications")

    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("Model accuracy", f"{model_score * 100:.2f}%", border=True)
    metric2.metric("Prediction RMSE", f"₹{model_rmse:,.0f}", border=True)
    metric3.metric("Training samples", f"{data_points:,}", border=True)

    left, right = st.columns([1.35, 1], gap="large")

    with left:
        with st.container(border=True):
            st.subheader("Phone specifications")
            with st.form("prediction_form"):
                rating = st.slider("Rating", 2.0, 5.0, 4.5, 0.1)
                spec_score = st.slider("Spec score", 20, 100, 78)

                ram_col, battery_col = st.columns(2)
                with ram_col:
                    ram = st.number_input("RAM (GB)", 1, 64, 8)
                with battery_col:
                    battery = st.number_input("Battery (mAh)", 1000, 10000, 4500, 100)

                display_col, camera_col = st.columns(2)
                with display_col:
                    display = st.number_input("Display (inches)", 3.0, 8.0, 6.5, 0.1)
                with camera_col:
                    camera = st.number_input("Rear camera (MP)", 1, 200, 64)

                memory = st.number_input("Inbuilt memory (GB)", 8, 2048, 128, 8)
                submitted = st.form_submit_button("Predict price", type="primary", width="stretch")

            if submitted:
                features = [[rating, spec_score, ram, battery, display, camera, memory]]
                predicted_price = round(float(model.predict(features)[0]), 2)
                st.session_state.history.append({
                    "Rating": rating,
                    "Spec score": spec_score,
                    "RAM": ram,
                    "Battery": battery,
                    "Display": display,
                    "Camera": camera,
                    "Memory": memory,
                    "Predicted price": predicted_price,
                })
                st.session_state.history = st.session_state.history[-10:]
                st.session_state.latest_prediction = predicted_price

    with right:
        with st.container(border=True):
            st.subheader("Prediction")
            predicted_price = st.session_state.get("latest_prediction")
            if predicted_price is None:
                st.markdown(
                    "<div style='text-align:center;padding:56px 10px;color:#64748b;'>"
                    "Enter specifications and predict a price"
                    "</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.metric(
                    "Estimated price",
                    f"₹{predicted_price:,.2f}",
                    border=True,
                )
                st.caption("Estimate based on the current linear regression model")

        with st.container(border=True):
            st.subheader("Recent predictions")
            if not st.session_state.history:
                st.caption("No predictions yet")
            else:
                history = pd.DataFrame(reversed(st.session_state.history)).copy()
                history["Predicted price"] = history["Predicted price"].map(
                    lambda value: f"₹{value:,.2f}"
                )
                st.dataframe(history, hide_index=True, width="stretch")


if not st.session_state.authenticated:
    if st.session_state.page == "Sign up":
        signup_page()
    elif st.session_state.page == "Reset password":
        reset_password_page()
    else:
        st.session_state.page = "Sign in"
        login_page()
else:
    with st.sidebar:
        st.markdown("### Mobile Price AI")
        st.caption(f"Signed in as **{st.session_state.username}**")
        st.divider()
        if st.button("Dashboard", width="stretch"):
            st.session_state.page = "Dashboard"
        if st.button("Log out", width="stretch"):
            st.session_state.authenticated = False
            st.session_state.username = ""
            st.session_state.page = "Sign in"
            st.rerun()

    dashboard_page()
