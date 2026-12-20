from flask import Flask, render_template, request, session, redirect, url_for, flash
import pandas as pd
from sklearn.linear_model import LinearRegression
from functools import wraps

app = Flask(__name__)
app.secret_key = 'your_secret_key_here'  # Change this to a random secret key

# -------- LOAD DATASET --------
df = pd.read_csv("mobile-phone-price.csv")

# -------- DATA CLEANING --------
df['Ram'] = df['Ram'].str.extract(r'(\d+)').astype(float)
df['Battery'] = df['Battery'].str.extract(r'(\d+)').astype(float)
df['Inbuilt_memory'] = df['Inbuilt_memory'].str.extract(r'(\d+)').astype(float)
df['Camera'] = df['Camera'].str.extract(r'(\d+)').astype(float)
df['Display'] = df['Display'].str.extract(r'(\d+\.?\d*)').astype(float)
df['Price'] = df['Price'].str.replace(',', '').astype(float)

df = df.dropna()

# -------- MODEL TRAINING --------
X = df[['Rating','Spec_score','Ram','Battery','Display','Camera','Inbuilt_memory']]
y = df['Price']

model = LinearRegression()
model.fit(X,y)

# Simple user storage (in production, use a database)
users = {"admin": "admin"}

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'username' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# -------- LOGIN PAGE --------
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()

        if username in users and users[username] == password:
            session['username'] = username
            flash('Login successful')
            return redirect(url_for('home'))
        else:
            flash('Invalid username or password')

    return render_template('login.html')

# -------- SIGN IN (Registration) --------
@app.route('/signin', methods=['GET', 'POST'])
def signin():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()

        if username and password:
            if username in users:
                flash('Username already exists')
            else:
                users[username] = password
                flash('Account created. Please login.')
                return redirect(url_for('login'))
        else:
            flash('Please enter both username and password')

    return render_template('signin.html')

# -------- LOGOUT --------
@app.route('/logout')
def logout():
    session.pop('username', None)
    flash('Logged out successfully')
    return redirect(url_for('login'))

# -------- HOME PAGE --------
@app.route('/')
@login_required
def home():
    return render_template("index.html")

# -------- PREDICTION --------
@app.route('/predict', methods=['POST'])
@login_required
def predict():
    rating = float(request.form['rating'])
    spec = float(request.form['spec'])
    ram = float(request.form['ram'])
    battery = float(request.form['battery'])
    display = float(request.form['display'])
    camera = float(request.form['camera'])
    memory = float(request.form['memory'])

    prediction = model.predict([[rating, spec, ram, battery, display, camera, memory]])

    return render_template(
        "index.html",
        prediction_text=f"Predicted Price: ₹{round(prediction[0], 2)}"
    )

if __name__ == "__main__":
    app.run(debug=True)
