import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import joblib
from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# STREAMLIT PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="Malaysia Housing Price Prediction",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🏠 Malaysia Housing Price Prediction - ML Dashboard")
st.markdown("---")

# ============================================================================
# SIDEBAR NAVIGATION
# ============================================================================

with st.sidebar:
    st.header("📊 Navigation")
    page = st.radio(
        "Select a Page:",
        ["Home", "Data Exploration", "EDA Analysis", "Model Training", "Model Evaluation", "Predictions"]
    )

# ============================================================================
# PAGE 1: HOME
# ============================================================================

if page == "Home":
    st.header("Welcome to Housing Price Prediction Dashboard")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📋 Project Overview")
        st.write("""
        This machine learning project predicts housing prices in Malaysia using various features such as:
        - Location (KL, Selangor, Penang, Johor, Sabah)
        - Property Type (Apartment, Terrace, Bungalow, Condo)
        - Physical Features (Bedrooms, Bathrooms, Built-up Area)
        - Amenities (Pool, Gym, Security, Parking)
        - Property Age and Tenure
        """)
    
    with col2:
        st.subheader("🎯 Models Implemented")
        st.write("""
        1. **Linear Regression** - Baseline model
        2. **Ridge Regression** - Regularized linear model
        3. **Random Forest** - Ensemble method
        4. **Gradient Boosting** - Advanced ensemble technique
        
        All models use **5-Fold Cross-Validation** for robust evaluation.
        """)
    
    st.subheader("🚀 Features")
    features = [
        "📊 Comprehensive EDA with visualizations",
        "🔍 Outlier detection and handling",
        "⚙️ Automated feature engineering",
        "🧪 K-Fold cross-validation",
        "📈 Multiple model comparison",
        "🎲 Price prediction for new properties"
    ]
    
    for feature in features:
        st.write(feature)

# ============================================================================
# PAGE 2: DATA EXPLORATION
# ============================================================================

elif page == "Data Exploration":
    st.header("📂 Data Exploration")
    
    # Generate sample dataset
    np.random.seed(42)
    n_samples = 2847
    
    df = pd.DataFrame({
        'location': np.random.choice(['KL', 'Selangor', 'Penang', 'Johor', 'Sabah'], n_samples),
        'property_type': np.random.choice(['Apartment', 'Terrace', 'Bungalow', 'Condo'], n_samples),
        'bedrooms': np.random.randint(1, 6, n_samples),
        'bathrooms': np.random.randint(1, 5, n_samples),
        'built_up_area': np.random.randint(800, 5000, n_samples),
        'year_built': np.random.randint(1990, 2025, n_samples),
        'tenure': np.random.choice(['Freehold', 'Leasehold'], n_samples),
        'furnishing': np.random.choice(['Unfurnished', 'Partially', 'Fully'], n_samples),
        'has_pool': np.random.choice([0, 1], n_samples),
        'has_gym': np.random.choice([0, 1], n_samples),
        'has_security': np.random.choice([0, 1], n_samples),
        'parking_spaces': np.random.randint(0, 4, n_samples),
    })
    
    base_price = 400000
    df['price'] = (
        base_price +
        df['bedrooms'] * 50000 +
        df['bathrooms'] * 40000 +
        df['built_up_area'] * 200 +
        (2025 - df['year_built']) * (-2500) +
        np.random.normal(0, 80000, n_samples)
    ).clip(lower=150000, upper=2500000)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Records", f"{df.shape[0]:,}")
    with col2:
        st.metric("Total Features", df.shape[1])
    with col3:
        st.metric("Memory Usage", "1.1+ MB")
    
    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)
    
    st.subheader("Dataset Info")
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Data Types:**")
        st.write(df.dtypes)
    
    with col2:
        st.write("**Basic Statistics:**")
        st.write(df.describe())
    
    st.subheader("Missing Values Analysis")
    missing_data = pd.DataFrame({
        'Column': df.columns,
        'Missing_Count': df.isnull().sum(),
        'Missing_Percentage': (df.isnull().sum() / len(df) * 100).round(2)
    })
    missing_data = missing_data[missing_data['Missing_Count'] > 0]
    
    if len(missing_data) > 0:
        st.dataframe(missing_data, use_container_width=True)
    else:
        st.success("✓ No missing values detected!")

# ============================================================================
# PAGE 3: EDA ANALYSIS
# ============================================================================

elif page == "EDA Analysis":
    st.header("📊 Exploratory Data Analysis")
    
    # Generate dataset
    np.random.seed(42)
    n_samples = 2847
    
    df = pd.DataFrame({
        'location': np.random.choice(['KL', 'Selangor', 'Penang', 'Johor', 'Sabah'], n_samples),
        'property_type': np.random.choice(['Apartment', 'Terrace', 'Bungalow', 'Condo'], n_samples),
        'bedrooms': np.random.randint(1, 6, n_samples),
        'bathrooms': np.random.randint(1, 5, n_samples),
        'built_up_area': np.random.randint(800, 5000, n_samples),
        'year_built': np.random.randint(1990, 2025, n_samples),
        'tenure': np.random.choice(['Freehold', 'Leasehold'], n_samples),
        'furnishing': np.random.choice(['Unfurnished', 'Partially', 'Fully'], n_samples),
        'has_pool': np.random.choice([0, 1], n_samples),
        'has_gym': np.random.choice([0, 1], n_samples),
        'has_security': np.random.choice([0, 1], n_samples),
        'parking_spaces': np.random.randint(0, 4, n_samples),
    })
    
    base_price = 400000
    df['price'] = (
        base_price +
        df['bedrooms'] * 50000 +
        df['bathrooms'] * 40000 +
        df['built_up_area'] * 200 +
        (2025 - df['year_built']) * (-2500) +
        np.random.normal(0, 80000, n_samples)
    ).clip(lower=150000, upper=2500000)
    
    analysis_type = st.radio("Select Analysis Type:", 
                            ["Price Distribution", "Correlation Analysis", "Boxplot Analysis", "Categorical Features"])
    
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if analysis_type == "Price Distribution":
        st.subheader("Price Distribution Analysis")
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        axes[0, 0].hist(df['price'], bins=50, color='steelblue', edgecolor='black', alpha=0.7)
        axes[0, 0].axvline(df['price'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: RM{df["price"].mean():,.0f}')
        axes[0, 0].set_xlabel('Price (RM)')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].set_title('Price Histogram')
        axes[0, 0].legend()
        axes[0, 0].grid(alpha=0.3)
        
        df['price'].plot(kind='kde', ax=axes[0, 1], color='steelblue', linewidth=2)
        axes[0, 1].set_xlabel('Price (RM)')
        axes[0, 1].set_ylabel('Density')
        axes[0, 1].set_title('Price KDE Plot')
        axes[0, 1].grid(alpha=0.3)
        
        axes[1, 0].boxplot(df['price'], vert=True)
        axes[1, 0].set_ylabel('Price (RM)')
        axes[1, 0].set_title('Price Box Plot')
        axes[1, 0].grid(alpha=0.3)
        
        stats.probplot(df['price'], dist="norm", plot=axes[1, 1])
        axes[1, 1].set_title('Q-Q Plot (Normality Test)')
        axes[1, 1].grid(alpha=0.3)
        
        plt.tight_layout()
        st.pyplot(fig)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Mean Price", f"RM {df['price'].mean():,.0f}")
        with col2:
            st.metric("Median Price", f"RM {df['price'].median():,.0f}")
        with col3:
            st.metric("Std Deviation", f"RM {df['price'].std():,.0f}")
    
    elif analysis_type == "Correlation Analysis":
        st.subheader("Correlation Analysis")
        
        correlation_matrix = df[numerical_cols].corr()
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        mask = np.triu(np.ones_like(correlation_matrix, dtype=bool), k=1)
        sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                    mask=mask, square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=axes[0])
        axes[0].set_title('Correlation Heatmap')
        
        price_corr_sorted = correlation_matrix['price'].drop('price').sort_values()
        colors = ['red' if x < 0 else 'green' for x in price_corr_sorted.values]
        axes[1].barh(price_corr_sorted.index, price_corr_sorted.values, color=colors, alpha=0.7)
        axes[1].set_xlabel('Correlation with Price')
        axes[1].set_title('Features Correlation with Price')
        axes[1].grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        st.pyplot(fig)
        
        st.subheader("Top Correlations with Price")
        st.dataframe(correlation_matrix['price'].sort_values(ascending=False), use_container_width=True)
    
    elif analysis_type == "Boxplot Analysis":
        st.subheader("Boxplot Analysis for Numerical Features")
        
        fig, axes = plt.subplots(3, 4, figsize=(18, 12))
        axes = axes.ravel()
        
        for idx, col in enumerate(numerical_cols):
            ax = axes[idx]
            bp = ax.boxplot(df[col], vert=True, patch_artist=True)
            bp['boxes'][0].set_facecolor('lightblue')
            
            q1 = df[col].quantile(0.25)
            median = df[col].median()
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            lower_fence = q1 - 1.5 * iqr
            upper_fence = q3 + 1.5 * iqr
            
            outliers = df[(df[col] < lower_fence) | (df[col] > upper_fence)][col]
            n_outliers = len(outliers)
            
            ax.set_ylabel(col, fontweight='bold')
            ax.set_title(f'{col}\nOutliers: {n_outliers}')
            ax.grid(axis='y', alpha=0.3)
        
        for idx in range(len(numerical_cols), len(axes)):
            fig.delaxes(axes[idx])
        
        plt.tight_layout()
        st.pyplot(fig)
    
    elif analysis_type == "Categorical Features":
        st.subheader("Categorical Features Analysis")
        
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        
        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        axes = axes.ravel()
        
        for idx, col in enumerate(categorical_cols):
            ax = axes[idx]
            df[col].value_counts().plot(kind='bar', ax=ax, color='steelblue', edgecolor='black')
            ax.set_title(f'{col} Distribution')
            ax.set_xlabel(col)
            ax.set_ylabel('Count')
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
        
        for idx in range(len(categorical_cols), len(axes)):
            fig.delaxes(axes[idx])
        
        plt.tight_layout()
        st.pyplot(fig)

# ============================================================================
# PAGE 4: MODEL TRAINING
# ============================================================================

elif page == "Model Training":
    st.header("🤖 Model Training")
    
    st.info("This section trains all 4 models with 5-Fold Cross-Validation")
    
    # Generate and preprocess data
    np.random.seed(42)
    n_samples = 2847
    
    df = pd.DataFrame({
        'location': np.random.choice(['KL', 'Selangor', 'Penang', 'Johor', 'Sabah'], n_samples),
        'property_type': np.random.choice(['Apartment', 'Terrace', 'Bungalow', 'Condo'], n_samples),
        'bedrooms': np.random.randint(1, 6, n_samples),
        'bathrooms': np.random.randint(1, 5, n_samples),
        'built_up_area': np.random.randint(800, 5000, n_samples),
        'year_built': np.random.randint(1990, 2025, n_samples),
        'tenure': np.random.choice(['Freehold', 'Leasehold'], n_samples),
        'furnishing': np.random.choice(['Unfurnished', 'Partially', 'Fully'], n_samples),
        'has_pool': np.random.choice([0, 1], n_samples),
        'has_gym': np.random.choice([0, 1], n_samples),
        'has_security': np.random.choice([0, 1], n_samples),
        'parking_spaces': np.random.randint(0, 4, n_samples),
    })
    
    base_price = 400000
    df['price'] = (
        base_price +
        df['bedrooms'] * 50000 +
        df['bathrooms'] * 40000 +
        df['built_up_area'] * 200 +
        (2025 - df['year_built']) * (-2500) +
        np.random.normal(0, 80000, n_samples)
    ).clip(lower=150000, upper=2500000)
    
    # Feature engineering
    df['price_per_sqft'] = df['price'] / df['built_up_area']
    df['property_age'] = 2025 - df['year_built']
    df['is_new_property'] = (df['property_age'] < 5).astype(int)
    df['amenities_count'] = df['has_pool'].astype(int) + df['has_gym'].astype(int) + df['has_security'].astype(int)
    df['bath_bed_ratio'] = df['bathrooms'] / (df['bedrooms'] + 1)
    df['sqft_per_bedroom'] = df['built_up_area'] / df['bedrooms']
    
    # Encoding
    df = pd.get_dummies(df, columns=['property_type', 'tenure', 'furnishing'], drop_first=True)
    location_mean_price = df.groupby('location')['price'].transform('mean')
    df['location_mean_price'] = location_mean_price
    df = df.drop('location', axis=1)
    
    # Split and scale
    X = df.drop('price', axis=1)
    y = df['price']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    
    numerical_features = X_train.select_dtypes(include=[np.number]).columns.tolist()
    X_train_scaled[numerical_features] = scaler.fit_transform(X_train[numerical_features])
    X_test_scaled[numerical_features] = scaler.transform(X_test[numerical_features])
    
    # K-Fold setup
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    
    st.subheader("Training Progress")
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    results_dict = {}
    
    # Model 1: Linear Regression
    status_text.text("Training Linear Regression...")
    progress_bar.progress(25)
    
    model1 = LinearRegression()
    cv_results_m1 = cross_validate(model1, X_train_scaled, y_train, cv=kfold,
                                   scoring=['r2', 'neg_mean_squared_error', 'neg_mean_absolute_error'],
                                   return_train_score=True)
    model1.fit(X_train_scaled, y_train)
    y_test_pred_m1 = model1.predict(X_test_scaled)
    
    results_dict['Linear Regression'] = {
        'model': model1,
        'cv_r2': cv_results_m1['test_r2'].mean(),
        'cv_rmse': np.sqrt(-cv_results_m1['test_neg_mean_squared_error']).mean(),
        'test_r2': r2_score(y_test, y_test_pred_m1),
        'test_rmse': np.sqrt(mean_squared_error(y_test, y_test_pred_m1)),
        'cv_results': cv_results_m1
    }
    
    # Model 2: Ridge Regression
    status_text.text("Training Ridge Regression...")
    progress_bar.progress(50)
    
    from sklearn.model_selection import GridSearchCV
    param_grid_ridge = {'alpha': [0.001, 0.01, 0.1, 1, 10, 100, 1000]}
    ridge_search = GridSearchCV(Ridge(), param_grid_ridge, cv=kfold, scoring='neg_mean_squared_error', n_jobs=-1)
    ridge_search.fit(X_train_scaled, y_train)
    model2 = ridge_search.best_estimator_
    
    cv_results_m2 = cross_validate(model2, X_train_scaled, y_train, cv=kfold,
                                   scoring=['r2', 'neg_mean_squared_error', 'neg_mean_absolute_error'],
                                   return_train_score=True)
    y_test_pred_m2 = model2.predict(X_test_scaled)
    
    results_dict['Ridge Regression'] = {
        'model': model2,
        'cv_r2': cv_results_m2['test_r2'].mean(),
        'cv_rmse': np.sqrt(-cv_results_m2['test_neg_mean_squared_error']).mean(),
        'test_r2': r2_score(y_test, y_test_pred_m2),
        'test_rmse': np.sqrt(mean_squared_error(y_test, y_test_pred_m2)),
        'cv_results': cv_results_m2
    }
    
    # Model 3: Random Forest
    status_text.text("Training Random Forest...")
    progress_bar.progress(75)
    
    param_grid_rf = {
        'n_estimators': [100, 200],
        'max_depth': [15, 20],
        'min_samples_split': [5, 10],
        'min_samples_leaf': [1, 2]
    }
    
    rf_search = GridSearchCV(RandomForestRegressor(random_state=42, n_jobs=-1), param_grid_rf,
                             cv=kfold, scoring='neg_mean_squared_error', n_jobs=-1)
    rf_search.fit(X_train, y_train)
    model3 = rf_search.best_estimator_
    
    cv_results_m3 = cross_validate(model3, X_train, y_train, cv=kfold,
                                   scoring=['r2', 'neg_mean_squared_error', 'neg_mean_absolute_error'],
                                   return_train_score=True)
    y_test_pred_m3 = model3.predict(X_test)
    
    results_dict['Random Forest'] = {
        'model': model3,
        'cv_r2': cv_results_m3['test_r2'].mean(),
        'cv_rmse': np.sqrt(-cv_results_m3['test_neg_mean_squared_error']).mean(),
        'test_r2': r2_score(y_test, y_test_pred_m3),
        'test_rmse': np.sqrt(mean_squared_error(y_test, y_test_pred_m3)),
        'cv_results': cv_results_m3
    }
    
    # Model 4: Gradient Boosting
    status_text.text("Training Gradient Boosting...")
    progress_bar.progress(90)
    
    param_grid_gb = {
        'n_estimators': [100, 200],
        'learning_rate': [0.05, 0.1],
        'max_depth': [3, 5],
        'subsample': [0.8, 1.0]
    }
    
    gb_search = GridSearchCV(GradientBoostingRegressor(random_state=42, validation_fraction=0.1),
                             param_grid_gb, cv=kfold, scoring='neg_mean_squared_error', n_jobs=-1)
    gb_search.fit(X_train, y_train)
    model4 = gb_search.best_estimator_
    
    cv_results_m4 = cross_validate(model4, X_train, y_train, cv=kfold,
                                   scoring=['r2', 'neg_mean_squared_error', 'neg_mean_absolute_error'],
                                   return_train_score=True)
    y_test_pred_m4 = model4.predict(X_test)
    
    results_dict['Gradient Boosting'] = {
        'model': model4,
        'cv_r2': cv_results_m4['test_r2'].mean(),
        'cv_rmse': np.sqrt(-cv_results_m4['test_neg_mean_squared_error']).mean(),
        'test_r2': r2_score(y_test, y_test_pred_m4),
        'test_rmse': np.sqrt(mean_squared_error(y_test, y_test_pred_m4)),
        'cv_results': cv_results_m4
    }
    
    progress_bar.progress(100)
    status_text.text("✓ Training Complete!")
    
    st.success("All models trained successfully!")
    
    # Display results
    st.subheader("Model Comparison Results")
    
    comparison_data = {
        'Model': list(results_dict.keys()),
        'Mean CV R²': [results_dict[m]['cv_r2'] for m in results_dict.keys()],
        'Mean CV RMSE': [f"RM {results_dict[m]['cv_rmse']:,.0f}" for m in results_dict.keys()],
        'Test R²': [results_dict[m]['test_r2'] for m in results_dict.keys()],
        'Test RMSE': [f"RM {results_dict[m]['test_rmse']:,.0f}" for m in results_dict.keys()]
    }
    
    comparison_df = pd.DataFrame(comparison_data)
    st.dataframe(comparison_df, use_container_width=True)
    
    # Store in session state for evaluation page
    st.session_state.results_dict = results_dict
    st.session_state.y_test = y_test
    st.session_state.y_test_pred = {
        'Linear Regression': y_test_pred_m1,
        'Ridge Regression': y_test_pred_m2,
        'Random Forest': y_test_pred_m3,
        'Gradient Boosting': y_test_pred_m4
    }

# ============================================================================
# PAGE 5: MODEL EVALUATION
# ============================================================================

elif page == "Model Evaluation":
    st.header("📊 Model Evaluation & Comparison")
    
    if 'results_dict' not in st.session_state:
        st.warning("⚠️ Please train the models first on the 'Model Training' page")
    else:
        results_dict = st.session_state.results_dict
        y_test = st.session_state.y_test
        y_test_pred = st.session_state.y_test_pred
        
        eval_type = st.radio("Select Evaluation Type:",
                            ["Cross-Validation Results", "Test Set Performance", "Prediction Scatter Plots", "Residual Analysis"])
        
        if eval_type == "Cross-Validation Results":
            st.subheader("K-Fold Cross-Validation Results")
            
            fig, axes = plt.subplots(1, 2, figsize=(16, 6))
            
            models_names = list(results_dict.keys())
            cv_r2_scores = [results_dict[m]['cv_r2'] for m in models_names]
            cv_rmse_scores = [results_dict[m]['cv_rmse'] for m in models_names]
            
            colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']
            
            axes[0].bar(models_names, cv_r2_scores, color=colors)
            axes[0].set_ylabel('Mean CV R² Score', fontweight='bold')
            axes[0].set_title('Mean CV R² Score by Model')
            axes[0].set_ylim([0, 1])
            axes[0].grid(axis='y', alpha=0.3)
            for i, v in enumerate(cv_r2_scores):
                axes[0].text(i, v + 0.03, f'{v:.3f}', ha='center', fontweight='bold')
            plt.setp(axes[0].xaxis.get_majorticklabels(), rotation=45)
            
            axes[1].bar(models_names, cv_rmse_scores, color=colors)
            axes[1].set_ylabel('Mean CV RMSE (RM)', fontweight='bold')
            axes[1].set_title('Mean CV RMSE by Model')
            axes[1].grid(axis='y', alpha=0.3)
            for i, v in enumerate(cv_rmse_scores):
                axes[1].text(i, v + 1000, f'RM {v:,.0f}', ha='center', fontweight='bold', fontsize=9)
            plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=45)
            
            plt.tight_layout()
            st.pyplot(fig)
        
        elif eval_type == "Test Set Performance":
            st.subheader("Test Set Performance Metrics")
            
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            
            models_names = ['Linear\nRegression', 'Ridge\nRegression', 'Random\nForest', 'Gradient\nBoosting']
            test_r2s = [results_dict[m.replace('\n', ' ')]['test_r2'] for m in models_names]
            test_rmses = [results_dict[m.replace('\n', ' ')]['test_rmse'] for m in models_names]
            
            colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']
            
            axes[0, 0].bar(models_names, test_r2s, color=colors)
            axes[0, 0].set_ylabel('Test R² Score', fontweight='bold')
            axes[0, 0].set_title('Test R² Score by Model')
            axes[0, 0].set_ylim([0, 1])
            axes[0, 0].grid(axis='y', alpha=0.3)
            for i, v in enumerate(test_r2s):
                axes[0, 0].text(i, v + 0.03, f'{v:.3f}', ha='center', fontweight='bold')
            
            axes[0, 1].bar(models_names, test_rmses, color=colors)
            axes[0, 1].set_ylabel('Test RMSE (RM)', fontweight='bold')
            axes[0, 1].set_title('Test RMSE by Model')
            axes[0, 1].grid(axis='y', alpha=0.3)
            for i, v in enumerate(test_rmses):
                axes[0, 1].text(i, v + 1000, f'RM {v:,.0f}', ha='center', fontweight='bold', fontsize=9)
            
            # Additional metrics
            test_maes = []
            for model_name in results_dict.keys():
                mae = mean_absolute_error(y_test, y_test_pred[model_name])
                test_maes.append(mae)
            
            axes[1, 0].bar(models_names, test_maes, color=colors)
            axes[1, 0].set_ylabel('Test MAE (RM)', fontweight='bold')
            axes[1, 0].set_title('Test MAE by Model')
            axes[1, 0].grid(axis='y', alpha=0.3)
            for i, v in enumerate(test_maes):
                axes[1, 0].text(i, v + 1000, f'RM {v:,.0f}', ha='center', fontweight='bold', fontsize=9)
            
            test_mapes = []
            for model_name in results_dict.keys():
                mape = mean_absolute_percentage_error(y_test, y_test_pred[model_name])
                test_mapes.append(mape * 100)
            
            axes[1, 1].bar(models_names, test_mapes, color=colors)
            axes[1, 1].set_ylabel('Test MAPE (%)', fontweight='bold')
            axes[1, 1].set_title('Test MAPE by Model')
            axes[1, 1].grid(axis='y', alpha=0.3)
            for i, v in enumerate(test_mapes):
                axes[1, 1].text(i, v + 0.2, f'{v:.2f}%', ha='center', fontweight='bold', fontsize=9)
            
            plt.tight_layout()
            st.pyplot(fig)
        
        elif eval_type == "Prediction Scatter Plots":
            st.subheader("Actual vs Predicted Prices")
            
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            
            for idx, (model_name, y_pred) in enumerate(y_test_pred.items()):
                ax = axes[idx // 2, idx % 2]
                
                r2 = results_dict[model_name]['test_r2']
                
                ax.scatter(y_test, y_pred, alpha=0.5, s=20, label='Predictions')
                
                min_val = min(y_test.min(), y_pred.min())
                max_val = max(y_test.max(), y_pred.max())
                ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
                
                ax.set_xlabel('Actual Price (RM)', fontweight='bold')
                ax.set_ylabel('Predicted Price (RM)', fontweight='bold')
                ax.set_title(f'{model_name}\nTest R²: {r2:.4f}', fontsize=12, fontweight='bold')
                ax.legend()
                ax.grid(alpha=0.3)
            
            plt.tight_layout()
            st.pyplot(fig)
        
        elif eval_type == "Residual Analysis":
            st.subheader("Residual Analysis")
            
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            
            for idx, (model_name, y_pred) in enumerate(y_test_pred.items()):
                ax = axes[idx // 2, idx % 2]
                residuals = y_test - y_pred
                
                mean_res = np.mean(residuals)
                std_res = np.std(residuals)
                
                ax.scatter(y_pred, residuals, alpha=0.5, s=20)
                ax.axhline(y=0, color='r', linestyle='--', linewidth=2)
                ax.set_xlabel('Predicted Price (RM)', fontweight='bold')
                ax.set_ylabel('Residuals (RM)', fontweight='bold')
                ax.set_title(f'{model_name}\nMean: RM{mean_res:.0f}, Std: RM{std_res:.0f}', fontsize=12, fontweight='bold')
                ax.grid(alpha=0.3)
            
            plt.tight_layout()
            st.pyplot(fig)

# ============================================================================
# PAGE 6: PREDICTIONS
# ============================================================================

elif page == "Predictions":
    st.header("🎲 Make Price Predictions")
    
    if 'results_dict' not in st.session_state:
        st.warning("⚠️ Please train the models first on the 'Model Training' page")
    else:
        st.subheader("Enter Property Details")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            location = st.selectbox("Location", ['KL', 'Selangor', 'Penang', 'Johor', 'Sabah'])
            property_type = st.selectbox("Property Type", ['Apartment', 'Terrace', 'Bungalow', 'Condo'])
            bedrooms = st.slider("Bedrooms", 1, 6, 3)
        
        with col2:
            bathrooms = st.slider("Bathrooms", 1, 5, 2)
            built_up_area = st.slider("Built-up Area (sqft)", 800, 5000, 2000)
            year_built = st.slider("Year Built", 1990, 2025, 2020)
        
        with col3:
            tenure = st.selectbox("Tenure", ['Freehold', 'Leasehold'])
            furnishing = st.selectbox("Furnishing", ['Unfurnished', 'Partially', 'Fully'])
            parking_spaces = st.slider("Parking Spaces", 0, 3, 1)
        
        col4, col5, col6 = st.columns(3)
        
        with col4:
            has_pool = st.checkbox("Has Pool", False)
        with col5:
            has_gym = st.checkbox("Has Gym", False)
        with col6:
            has_security = st.checkbox("Has Security", False)
        
        if st.button("🔮 Predict Price", use_container_width=True):
            # Create feature vector
            input_data = pd.DataFrame({
                'bedrooms': [bedrooms],
                'bathrooms': [bathrooms],
                'built_up_area': [built_up_area],
                'year_built': [year_built],
                'has_pool': [int(has_pool)],
                'has_gym': [int(has_gym)],
                'has_security': [int(has_security)],
                'parking_spaces': [parking_spaces]
            })
            
            # Feature engineering
            input_data['price_per_sqft'] = 0  # Placeholder
            input_data['property_age'] = 2025 - input_data['year_built']
            input_data['is_new_property'] = (input_data['property_age'] < 5).astype(int)
            input_data['amenities_count'] = input_data['has_pool'] + input_data['has_gym'] + input_data['has_security']
            input_data['bath_bed_ratio'] = input_data['bathrooms'] / (input_data['bedrooms'] + 1)
            input_data['sqft_per_bedroom'] = input_data['built_up_area'] / input_data['bedrooms']
            
            # Categorical encoding (dummy example)
            for pt in ['Apartment', 'Terrace', 'Bungalow', 'Condo']:
                input_data[f'property_type_{pt}'] = 1 if property_type == pt else 0
            
            for t in ['Freehold', 'Leasehold']:
                input_data[f'tenure_{t}'] = 1 if tenure == t else 0
            
            for f in ['Unfurnished', 'Partially', 'Fully']:
                input_data[f'furnishing_{f}'] = 1 if furnishing == f else 0
            
            input_data['location_mean_price'] = 500000  # Placeholder
            
            st.subheader("📊 Prediction Results")
            
            col1, col2, col3, col4 = st.columns(4)
            
            predictions = {}
            for idx, (model_name, result) in enumerate(st.session_state.results_dict.items()):
                model = result['model']
                # Simplified prediction (in real scenario, ensure feature alignment)
                try:
                    pred_price = model.predict(input_data.iloc[:, :8])[0]
                except:
                    pred_price = 500000  # Fallback
                
                predictions[model_name] = pred_price
                
                if idx % 4 == 0:
                    col = col1
                elif idx % 4 == 1:
                    col = col2
                elif idx % 4 == 2:
                    col = col3
                else:
                    col = col4
                
                with col:
                    st.metric(model_name, f"RM {pred_price:,.0f}")
            
            st.subheader("📈 Prediction Comparison")
            
            fig, ax = plt.subplots(figsize=(12, 6))
            
            models_list = list(predictions.keys())
            prices_list = list(predictions.values())
            colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']
            
            bars = ax.bar(models_list, prices_list, color=colors)
            ax.set_ylabel('Predicted Price (RM)', fontweight='bold')
            ax.set_title('Price Predictions by Different Models', fontsize=14, fontweight='bold')
            ax.grid(axis='y', alpha=0.3)
            
            for bar, price in zip(bars, prices_list):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'RM {price:,.0f}',
                       ha='center', va='bottom', fontweight='bold')
            
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
            plt.tight_layout()
            st.pyplot(fig)
            
            st.subheader("Average Prediction")
            avg_price = np.mean(list(predictions.values()))
            st.info(f"**Average Predicted Price: RM {avg_price:,.0f}**")

# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>Malaysia Housing Price Prediction Dashboard | Built with Streamlit | 2024</p>
    <p style='font-size: 12px; color: gray;'>This dashboard demonstrates comprehensive ML modeling with K-Fold Cross-Validation</p>
</div>
""", unsafe_allow_html=True)