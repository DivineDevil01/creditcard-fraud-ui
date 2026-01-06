import streamlit as st
import pandas as pd
import joblib
import json
import numpy as np

@st.cache_resource
def load_artifacts():
    """Load all trained models and results"""
    scaler = joblib.load("../saved_artifacts/scaler.pkl")
    log_model = joblib.load("../saved_artifacts/logistic_model.pkl")
    rf_model = joblib.load("../saved_artifacts/random_forest.pkl")

    with open("../logistic_results.json") as f:
        log_results = json.load(f)

    with open("../rf_results.json") as f:
        rf_results = json.load(f)

    return scaler, log_model, rf_model, log_results, rf_results

@st.cache_data
def load_sample_data():
    """Load sample/test data for demonstration"""
    try:
        # Try to load actual test data
        sample_df = pd.read_csv("../test_data.csv")
        return sample_df
    except:
        # If test data doesn't exist, create synthetic sample data
        st.warning("Test data file not found. Using synthetic sample data.")
        np.random.seed(42)
        n_samples = 100
        
        # Create synthetic data
        data = {
            'Time': np.random.randint(0, 172800, n_samples),
            'Amount': np.random.exponential(scale=50, size=n_samples)
        }
        
        # Add V1-V28 features (random values)
        for i in range(1, 29):
            data[f'V{i}'] = np.random.randn(n_samples)
        
        return pd.DataFrame(data)

# Load models
scaler, log_model, rf_model, log_results, rf_results = load_artifacts()

# Initialize session state
if 'df' not in st.session_state:
    st.session_state.df = None
if 'predictions_made' not in st.session_state:
    st.session_state.predictions_made = False

# App configuration
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🔍",
    layout="wide"
)

# App title
st.title("🔍 Credit Card Fraud Detection System")
st.write("Detect fraudulent transactions using machine learning models")

# Sidebar configuration
st.sidebar.header("⚙️ Configuration")
model_choice = st.sidebar.selectbox(
    "Select Prediction Model",
    ["Logistic Regression", "Random Forest"]
)

# Data source selection
st.sidebar.divider()
st.sidebar.header("📂 Data Source")
data_source = st.sidebar.radio(
    "Choose data source:",
    ["Upload CSV File", "Use Sample Data"]
)

# Handle data source selection
if data_source == "Upload CSV File":
    st.header("📁 Upload Transaction Data")
    st.info("Your CSV file must contain: Time, V1-V28, and Amount columns")
    
    uploaded_file = st.file_uploader(
        "Choose a CSV file", 
        type=['csv'],
        help="Upload a CSV file with transaction features"
    )
    
    if uploaded_file is not None:
        st.session_state.df = pd.read_csv(uploaded_file)
        st.session_state.predictions_made = False  # Reset predictions when new file uploaded
        st.success(f"✅ File uploaded! Found {len(st.session_state.df)} transactions")
    else:
        st.markdown("""
        ### 📋 Instructions:
        1. Prepare a CSV file with transaction data
        2. Required columns: Time, V1-V28, Amount
        3. Upload using the button above
        
        **Don't have test data?** Switch to "Use Sample Data" in the sidebar!
        """)

else:  # Use Sample Data
    st.header("🎯 Demo Mode - Sample Data")
    st.info("Using pre-loaded sample transactions for demonstration")
    
    if st.button("🔄 Load Sample Data", type="primary"):
        st.session_state.df = load_sample_data()
        st.session_state.predictions_made = False  # Reset predictions
        st.success(f"✅ Sample data loaded! {len(st.session_state.df)} transactions available")
        st.rerun()  # Force refresh to show the data
    
    st.markdown("""
    ### 💡 About Sample Data:
    - Contains synthetic or test transactions
    - Perfect for testing the system
    - Same structure as real data
    """)

# Process data if available
if st.session_state.df is not None:
    df = st.session_state.df
    
    # Show data preview
    with st.expander("📊 View Data Preview"):
        st.dataframe(df.head(10))
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Rows", len(df))
        with col2:
            st.metric("Total Columns", len(df.columns))
    
    # Validate columns
    required_cols = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    if missing_cols:
        st.error(f"❌ Missing required columns: {', '.join(missing_cols)}")
        st.stop()
    
    # Extract features
    X = df[required_cols]
    
    # Add a "Run Prediction" button
    if st.button("🚀 Run Fraud Detection", type="primary"):
        # Progress indicator
        with st.spinner('🔄 Analyzing transactions...'):
            try:
                # Scale features
                scaled_input = scaler.transform(X)
                
                # Make predictions
                if model_choice == "Logistic Regression":
                    probs = log_model.predict_proba(scaled_input)[:, 1]
                    threshold = log_results["optimal_threshold"]
                else:
                    probs = rf_model.predict_proba(scaled_input)[:, 1]
                    threshold = rf_results["optimal_threshold"]
                
                # Add predictions to dataframe
                st.session_state.df['Fraud_Probability'] = probs
                st.session_state.df['Prediction'] = ['FRAUD' if p > threshold else 'SAFE' for p in probs]
                st.session_state.predictions_made = True
                
            except Exception as e:
                st.error(f"❌ Error during prediction: {str(e)}")
                import traceback
                st.code(traceback.format_exc())
    
    # Display results if predictions have been made
    if st.session_state.predictions_made and 'Fraud_Probability' in st.session_state.df.columns:
        df = st.session_state.df  # Update df with predictions
        
        st.success("✅ Analysis completed!")
        
        # Display results
        st.header("📈 Detection Results")
        
        # Summary metrics
        col1, col2, col3, col4 = st.columns(4)
        
        fraud_count = (df['Prediction'] == 'FRAUD').sum()
        safe_count = (df['Prediction'] == 'SAFE').sum()
        fraud_rate = (fraud_count / len(df)) * 100
        avg_fraud_prob = df[df['Prediction'] == 'FRAUD']['Fraud_Probability'].mean() if fraud_count > 0 else 0
        
        with col1:
            st.metric("Total Transactions", len(df))
        with col2:
            st.metric("🚨 Flagged as FRAUD", fraud_count)
        with col3:
            st.metric("✅ Marked as SAFE", safe_count)
        with col4:
            st.metric("Fraud Rate", f"{fraud_rate:.1f}%")
        
        # Threshold info
        if model_choice == "Logistic Regression":
            threshold = log_results["optimal_threshold"]
        else:
            threshold = rf_results["optimal_threshold"]
            
        st.sidebar.divider()
        st.sidebar.metric("Detection Threshold", f"{threshold:.4f}")
        st.sidebar.caption(f"Using {model_choice}")
        
        # Filter and sort options
        st.subheader("🔎 View Results")
        
        col1, col2 = st.columns(2)
        with col1:
            filter_option = st.selectbox(
                "Filter by:",
                ["All Transactions", "Fraud Only", "Safe Only"]
            )
        with col2:
            sort_option = st.selectbox(
                "Sort by:",
                ["Fraud Probability (High to Low)", "Fraud Probability (Low to High)", "Amount (High to Low)"]
            )
        
        # Apply filters
        if filter_option == "Fraud Only":
            display_df = df[df['Prediction'] == 'FRAUD'].copy()
        elif filter_option == "Safe Only":
            display_df = df[df['Prediction'] == 'SAFE'].copy()
        else:
            display_df = df.copy()
        
        # Apply sorting
        if sort_option == "Fraud Probability (High to Low)":
            display_df = display_df.sort_values('Fraud_Probability', ascending=False)
        elif sort_option == "Fraud Probability (Low to High)":
            display_df = display_df.sort_values('Fraud_Probability', ascending=True)
        else:  # Amount
            display_df = display_df.sort_values('Amount', ascending=False)
        
        # Display table
        st.dataframe(
            display_df[['Time', 'Amount', 'Fraud_Probability', 'Prediction']],
            use_container_width=True,
            height=400
        )
        
        # Detailed fraud cases
        if fraud_count > 0:
            with st.expander(f"⚠️ View Detailed Fraud Cases ({fraud_count} transactions)"):
                fraud_df = df[df['Prediction'] == 'FRAUD'].sort_values('Fraud_Probability', ascending=False)
                st.dataframe(fraud_df[['Time', 'Amount', 'Fraud_Probability']], use_container_width=True)
        
        # Download section
        st.divider()
        st.subheader("💾 Export Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            csv_all = df.to_csv(index=False)
            st.download_button(
                label="📥 Download All Results",
                data=csv_all,
                file_name="fraud_detection_all_results.csv",
                mime="text/csv"
            )
        
        with col2:
            if fraud_count > 0:
                fraud_df = df[df['Prediction'] == 'FRAUD']
                csv_fraud = fraud_df.to_csv(index=False)
                st.download_button(
                    label="🚨 Download Fraud Cases Only",
                    data=csv_fraud,
                    file_name="fraud_detection_fraud_only.csv",
                    mime="text/csv"
                )

# Footer
st.divider()
st.header("📚 Model Information")

col1, col2 = st.columns(2)

with col1:
    st.subheader("🧠 About the Models")
    st.markdown("""
    **Logistic Regression:**
    - Fast and interpretable
    - Good baseline performance
    - Linear decision boundary
    
    **Random Forest:**
    - Ensemble of decision trees
    - Captures complex patterns
    - Generally higher accuracy
    """)

with col2:
    st.subheader("📊 Dataset Characteristics")
    st.markdown("""
    - **Highly imbalanced**: Fraud cases are rare
    - **PCA Features**: V1-V28 are transformed for privacy
    - **Threshold optimized**: For best F1-score
    - **Time & Amount**: Additional raw features
    """)