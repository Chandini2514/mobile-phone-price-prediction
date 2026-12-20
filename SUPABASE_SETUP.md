# Supabase email authentication setup

1. Create a Supabase project and enable **Confirm email** under **Authentication → Providers → Email**.
   Configure a production SMTP provider in Supabase so confirmation and reset emails can reach your users reliably.
2. Set **Authentication → URL Configuration → Site URL** to your app URL. Add these allowed redirect URLs:
   - `http://localhost:8501/**`
   - `https://YOUR-RENDER-SERVICE.onrender.com/**`
3. In **Authentication → Email Templates**, use token-hash links so the app can verify them:
   - **Confirm signup:** `<a href="{{ .RedirectTo }}?token_hash={{ .TokenHash }}&type=email">Confirm email</a>`
   - **Reset password:** `<a href="{{ .RedirectTo }}?token_hash={{ .TokenHash }}&type=recovery">Reset password</a>`
4. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` for local use. Fill in the project URL, the public anon/publishable key, and the local app URL. Never use or expose the `service_role`/secret key.
5. In Render, add `SUPABASE_URL`, `SUPABASE_ANON_KEY`, and `APP_URL` as environment variables. Set `APP_URL` to the deployed HTTPS URL without a trailing slash.
6. Deploy with build command `pip install -r requirements.txt` and start command `streamlit run app.py --server.address 0.0.0.0 --server.port $PORT`.

Users can create their own email/password accounts. Supabase handles passwords, email verification, and password reset; the app does not store passwords. Prediction history is still temporary and is not saved across sessions.
