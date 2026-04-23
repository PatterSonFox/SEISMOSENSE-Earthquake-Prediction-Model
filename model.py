import pandas as pd
import joblib  # Using joblib for high-ratio compression
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR

def train_system():
    # Load cleaned data
    df = pd.read_csv('cleaned_earthquake_data.csv')
    
    # Using a slightly smaller sample if the dataset is massive (e.g., 20k rows) 
    # to keep SVR size down
    if len(df) > 20000:
        df = df.sample(n=20000, random_state=42)

    X = df[['latitude', 'longitude', 'depth', 'depthError', 'magError']]
    y = df['mag']

    # Split and Scale
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    # Optimized Models for size
    models = {
        'lr': LinearRegression(),
        'svr': SVR(kernel='rbf'), 
        # Reduced n_estimators to 50 and added max_depth to shrink file size
        'rf': RandomForestRegressor(n_estimators=50, max_depth=12, random_state=42)
    }

    # Training & Visualizing
    plt.figure(figsize=(15, 5))
    for i, (name, model) in enumerate(models.items()):
        model.fit(X_train_scaled, y_train)
        
        X_test_scaled = scaler.transform(X_test)
        preds = model.predict(X_test_scaled[:50])
        plt.subplot(1, 3, i+1)
        plt.plot(range(50), y_test[:50], label='Actual', color='black')
        plt.plot(range(50), preds, label='Predicted', linestyle='--', color='red')
        plt.title(f'{name.upper()} Performance')
        plt.legend()

    plt.savefig('performance_plot.png')
    
    # CRITICAL CHANGE: Using 'lzma' compression (most aggressive)
    # This should bring 33MB down to ~12-18MB easily
    joblib.dump({'models': models, 'scaler': scaler}, 'model_bundle.joblib', compress=('lzma', 3))
    
    print("Models trained and highly compressed.")

if __name__ == "__main__":
    train_system()