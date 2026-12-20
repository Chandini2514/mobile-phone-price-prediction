import os
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from supabase import create_client
from supabase.lib.client_options import SyncClientOptions
from supabase_auth.errors import AuthError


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
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    evaluation_model = LinearRegression()
    evaluation_model.fit(X_train, y_train)
    test_predictions = evaluation_model.predict(X_test)
    test_r2 = float(r2_score(y_test, test_predictions))
    test_rmse = float(np.sqrt(mean_squared_error(y_test, test_predictions)))

    model = LinearRegression()
    model.fit(X, y)
    feature_ranges = {
        feature: (float(X[feature].min()), float(X[feature].max()))
        for feature in features
    }

    return model, test_r2, test_rmse, len(df), feature_ranges


model, test_r2, test_rmse, data_points, feature_ranges = train_model()


def get_setting(name):
    value = os.environ.get(name)
    if value:
        return value
    try:
        return st.secrets[name]
    except (KeyError, StreamlitSecretNotFoundError):
        return None


supabase_url = get_setting("SUPABASE_URL")
supabase_key = get_setting("SUPABASE_ANON_KEY")
app_url = get_setting("APP_URL")

if not supabase_url or not supabase_key or not app_url:
    st.error(
        "Email authentication is not configured. Set SUPABASE_URL, "
        "SUPABASE_ANON_KEY, and APP_URL in Streamlit secrets or Render "
        "environment variables. See .streamlit/secrets.toml.example."
    )
    st.stop()

if "supabase_client" not in st.session_state:
    st.session_state.supabase_client = create_client(
        supabase_url,
        supabase_key,
        options=SyncClientOptions(flow_type="implicit"),
    )
supabase = st.session_state.supabase_client

st.session_state.setdefault("authenticated", False)
st.session_state.setdefault("auth_page", "Login")
st.session_state.setdefault("password_reset_pending", False)
st.session_state.setdefault("history", [])

token_hash = st.query_params.get("token_hash")
verification_type = st.query_params.get("type")
if token_hash:
    if verification_type not in {"email", "recovery"}:
        st.query_params.clear()
        st.error("This email link is invalid or expired.")
        st.stop()

    try:
        verification = supabase.auth.verify_otp({
            "token_hash": token_hash,
            "type": verification_type,
        })
    except (AuthError, httpx.HTTPError) as error:
        st.query_params.clear()
        st.error(f"Email verification failed: {error}")
        st.stop()

    st.query_params.clear()
    if not verification.session or not verification.user:
        st.error("Email verification did not create a session. Please try again.")
        st.stop()
    st.session_state.email = verification.user.email
    if verification_type == "recovery":
        st.session_state.password_reset_pending = True
        st.session_state.authenticated = False
    else:
        st.session_state.authenticated = True
    st.rerun()

if st.session_state.password_reset_pending:
    first, center, last = st.columns([1, 1.25, 1])
    with center:
        st.title("Choose a new password")
        st.caption(f"Resetting the password for {st.session_state.email}")
        with st.form("new_password_form"):
            new_password = st.text_input("New password", type="password")
            confirm_password = st.text_input("Confirm new password", type="password")
            update_password = st.form_submit_button(
                "Update password", type="primary", width="stretch"
            )

        if update_password:
            if len(new_password) < 8:
                st.error("Password must be at least 8 characters.")
            elif new_password != confirm_password:
                st.error("Passwords do not match.")
            else:
                try:
                    supabase.auth.update_user({"password": new_password})
                except (AuthError, httpx.HTTPError) as error:
                    st.error(f"Could not update password: {error}")
                else:
                    st.session_state.password_reset_pending = False
                    st.session_state.authenticated = True
                    st.success("Password updated.")
                    st.rerun()
    st.stop()

if not st.session_state.authenticated:
    first, center, last = st.columns([1, 1.25, 1])
    with center:
        if st.session_state.auth_page == "Sign up":
            st.title("Create your account")
            st.caption("Sign up with your email. You must verify it before logging in.")
            with st.form("signup_form"):
                email = st.text_input("Email address")
                new_password = st.text_input("Password", type="password")
                confirm_password = st.text_input("Confirm password", type="password")
                create_account = st.form_submit_button(
                    "Create account", type="primary", width="stretch"
                )

            if create_account:
                email = email.strip().lower()
                if not email or not new_password:
                    st.error("Enter an email address and password.")
                elif len(new_password) < 8:
                    st.error("Password must be at least 8 characters.")
                elif new_password != confirm_password:
                    st.error("Passwords do not match.")
                else:
                    try:
                        result = supabase.auth.sign_up({
                            "email": email,
                            "password": new_password,
                            "options": {"email_redirect_to": app_url},
                        })
                    except (AuthError, httpx.HTTPError) as error:
                        st.error(f"Could not create account: {error}")
                    else:
                        if result.session:
                            supabase.auth.sign_out()
                            st.error(
                                "Email verification appears to be disabled in "
                                "Supabase. Enable Confirm email before allowing sign-up."
                            )
                        else:
                            st.success(
                                "Account created. Check your email and confirm the "
                                "link before logging in."
                            )
                            st.session_state.auth_page = "Login"

            if st.button("Back to login", width="stretch"):
                st.session_state.auth_page = "Login"
                st.rerun()
        elif st.session_state.auth_page == "Forgot password":
            st.title("Forgot password")
            st.caption("We will email you a secure password reset link.")
            with st.form("forgot_password_form"):
                email = st.text_input("Email address")
                send_reset = st.form_submit_button(
                    "Send reset link", type="primary", width="stretch"
                )
            if send_reset:
                if not email.strip():
                    st.error("Enter your email address.")
                else:
                    try:
                        supabase.auth.reset_password_for_email(
                            email.strip().lower(),
                            {"redirect_to": app_url},
                        )
                    except (AuthError, httpx.HTTPError) as error:
                        st.error(f"Could not send reset email: {error}")
                    else:
                        st.success(
                            "If an account exists for that address, a reset link "
                            "will arrive shortly."
                        )
            if st.button("Back to login", width="stretch"):
                st.session_state.auth_page = "Login"
                st.rerun()
        else:
            st.title("Log in with email")
            st.caption("Create an account to get started, or sign in below.")
            with st.form("login_form"):
                email = st.text_input("Email address")
                password = st.text_input("Password", type="password")
                login = st.form_submit_button(
                    "Log in", type="primary", width="stretch"
                )

            if login:
                if not email.strip() or not password:
                    st.error("Enter your email address and password.")
                else:
                    try:
                        result = supabase.auth.sign_in_with_password({
                            "email": email.strip().lower(),
                            "password": password,
                        })
                    except (AuthError, httpx.HTTPError) as error:
                        st.error(f"Could not log in: {error}")
                    else:
                        if not result.user or not result.user.email_confirmed_at:
                            supabase.auth.sign_out()
                            st.error("Verify your email address before logging in.")
                        else:
                            st.session_state.email = result.user.email
                            st.session_state.authenticated = True
                            st.rerun()

            signup_col, forgot_col = st.columns(2)
            if signup_col.button("Create account", width="stretch"):
                st.session_state.auth_page = "Sign up"
                st.rerun()
            if forgot_col.button("Forgot password?", width="stretch"):
                st.session_state.auth_page = "Forgot password"
                st.rerun()

            st.caption("New users can create an account with any email address.")
    st.stop()

st.title("Mobile Price Prediction")
st.caption("Estimate a smartphone price from its specifications.")
st.info(
    "Predictions and recent history are temporary and are not saved to a database."
)

metric1, metric2, metric3 = st.columns(3)
metric1.metric("Holdout R²", f"{test_r2:.1%}", border=True)
metric2.metric("Holdout RMSE", f"₹{test_rmse:,.0f}", border=True)
metric3.metric("Dataset phones", f"{data_points:,}", border=True)
st.caption(
    "Model metrics are measured on a held-out test set. R² is not the percentage "
    "of predictions that are correct."
)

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
            submitted = st.form_submit_button(
                "Predict price", type="primary", width="stretch"
            )

        if submitted:
            inputs = {
                "Rating": rating,
                "Spec_score": spec_score,
                "Ram": ram,
                "Battery": battery,
                "Display": display,
                "Camera": camera,
                "Inbuilt_memory": memory,
            }
            prediction = round(
                float(model.predict(pd.DataFrame([inputs]))[0]), 2
            )
            st.session_state.history.append({
                "Rating": rating,
                "Spec score": spec_score,
                "RAM": ram,
                "Battery": battery,
                "Display": display,
                "Camera": camera,
                "Memory": memory,
                "Predicted price": prediction,
            })
            st.session_state.history = st.session_state.history[-10:]
            st.session_state.latest_prediction = prediction
            st.session_state.out_of_range = [
                feature
                for feature, value in inputs.items()
                if not feature_ranges[feature][0] <= value <= feature_ranges[feature][1]
            ]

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
            st.metric("Estimated price", f"₹{predicted_price:,.2f}", border=True)
            st.caption("Estimate from a linear regression model; actual prices may differ.")
            out_of_range = st.session_state.get("out_of_range", [])
            if out_of_range:
                st.warning(
                    "These values are outside the dataset range, so this estimate "
                    "may be less reliable: " + ", ".join(out_of_range)
                )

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

with st.sidebar:
    st.markdown("### Account")
    st.caption(f"Signed in as **{st.session_state.email}**")
    st.caption("Prediction history lasts only for this browser session.")
    if st.button("Clear prediction history", width="stretch"):
        st.session_state.history = []
        st.session_state.pop("latest_prediction", None)
        st.session_state.pop("out_of_range", None)
        st.rerun()
    if st.button("Log out", width="stretch"):
        supabase.auth.sign_out()
        st.session_state.authenticated = False
        st.session_state.auth_page = "Login"
        st.session_state.pop("email", None)
        st.session_state.history = []
        st.session_state.pop("latest_prediction", None)
        st.session_state.pop("out_of_range", None)
        st.rerun()
