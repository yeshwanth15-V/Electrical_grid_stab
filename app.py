"""
Electrical Grid Stability Prediction - Streamlit Application
Production-grade ML deployment with proper feature engineering and prediction pipeline
"""

import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os
from pathlib import Path
import time
from typing import Tuple, Optional, Dict, Any, Union

# Page configuration - MUST be the first Streamlit command
st.set_page_config(
    page_title="Grid Stability Predictor",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CONFIGURATION AND CONSTANTS
# ============================================================================

# Label mapping - IMPORTANT: Match the LabelEncoder used during training
LABELS = {
    0: "Stable",
    1: "Unstable"
}

# Model accuracy scores (for display purposes)
MODEL_ACCURACIES = {
    "Logistic Regression": 97.37,
    "Decision Tree": 94.74,
    "Random Forest": 96.49,
    "Support Vector Classifier": 98.25,
    "K-Nearest Neighbors": 94.74
}

# Model file mapping
MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree": "decision_tree.pkl",
    "Random Forest": "random_forest.pkl",
    "Support Vector Classifier": "svc.pkl",
    "K-Nearest Neighbors": "knn.pkl"
}

# Feature names in EXACT order as used during training
FEATURE_NAMES = [
    "Reaction_Time_1",
    "Reaction_Time_2",
    "Reaction_Time_3",
    "Reaction_Time_4",
    "Power_1",
    "Power_2",
    "Power_3",
    "Power_4",
    "Price_Elasticity_1",
    "Price_Elasticity_2",
    "Price_Elasticity_3",
    "Price_Elasticity_4"
]

# Feature help text for UI
FEATURE_HELP = {
    "Reaction_Time_1": "Reaction time for consumer type 1 (seconds)",
    "Reaction_Time_2": "Reaction time for consumer type 2 (seconds)",
    "Reaction_Time_3": "Reaction time for consumer type 3 (seconds)",
    "Reaction_Time_4": "Reaction time for consumer type 4 (seconds)",
    "Power_1": "Power consumption for consumer type 1 (MW)",
    "Power_2": "Power consumption for consumer type 2 (MW)",
    "Power_3": "Power consumption for consumer type 3 (MW)",
    "Power_4": "Power consumption for consumer type 4 (MW)",
    "Price_Elasticity_1": "Price elasticity for consumer type 1",
    "Price_Elasticity_2": "Price elasticity for consumer type 2",
    "Price_Elasticity_3": "Price elasticity for consumer type 3",
    "Price_Elasticity_4": "Price elasticity for consumer type 4"
}

# Test cases for validation
TEST_CASES = {
    "Test Case 1": {
        "Reaction_Time_1": 2.959060,
        "Reaction_Time_2": 3.079885,
        "Reaction_Time_3": 8.381025,
        "Reaction_Time_4": 9.780754,
        "Power_1": 3.763085,
        "Power_2": -0.782604,
        "Power_3": -1.257395,
        "Power_4": -1.723086,
        "Price_Elasticity_1": 0.650456,
        "Price_Elasticity_2": 0.859578,
        "Price_Elasticity_3": 0.887445,
        "Price_Elasticity_4": 0.958034
    },
    "Test Case 2": {
        "Reaction_Time_1": 9.304097,
        "Reaction_Time_2": 4.902524,
        "Reaction_Time_3": 3.047541,
        "Reaction_Time_4": 1.369357,
        "Power_1": 5.067812,
        "Power_2": -1.940058,
        "Power_3": -1.872742,
        "Power_4": -1.255012,
        "Price_Elasticity_1": 0.413441,
        "Price_Elasticity_2": 0.862414,
        "Price_Elasticity_3": 0.562139,
        "Price_Elasticity_4": 0.781760
    }
}

# ============================================================================
# INITIALIZE SESSION STATE (BEFORE ANY WIDGETS)
# ============================================================================

# Initialize all session state variables only once
for feature in FEATURE_NAMES:
    if feature not in st.session_state:
        st.session_state[feature] = 0.0

if 'prediction_result' not in st.session_state:
    st.session_state.prediction_result = None

if 'page' not in st.session_state:
    st.session_state.page = '🏠 Prediction'

# ============================================================================
# HANDLE BUTTON ACTIONS (BEFORE RENDERING WIDGETS)
# ============================================================================

# Check for button actions from session state
if 'action' in st.session_state:
    if st.session_state.action == 'reset':
        # Reset all values to 0
        for feature in FEATURE_NAMES:
            st.session_state[feature] = 0.0
        st.session_state.prediction_result = None
        st.session_state.action = None
        st.rerun()
    
    elif st.session_state.action == 'test1':
        # Populate with Test Case 1 values
        for feature, value in TEST_CASES["Test Case 1"].items():
            st.session_state[feature] = value
        st.session_state.prediction_result = None
        st.session_state.action = None
        st.rerun()
    
    elif st.session_state.action == 'test2':
        # Populate with Test Case 2 values
        for feature, value in TEST_CASES["Test Case 2"].items():
            st.session_state[feature] = value
        st.session_state.prediction_result = None
        st.session_state.action = None
        st.rerun()

# ============================================================================
# CACHED LOAD FUNCTIONS
# ============================================================================

@st.cache_resource
def load_scaler() -> Optional[Any]:
    """Load the scaler pickle file with caching for performance."""
    try:
        scaler_path = Path("scaler.pkl")
        if not scaler_path.exists():
            st.error(f"❌ Scaler file 'scaler.pkl' not found in the current directory.")
            return None
        scaler = joblib.load(scaler_path)
        return scaler
    except Exception as e:
        st.error(f"❌ Error loading scaler: {str(e)}")
        return None

@st.cache_resource
def load_model(model_name: str) -> Optional[Any]:
    """Load the selected model pickle file with caching."""
    try:
        model_file = MODEL_FILES.get(model_name)
        if not model_file:
            st.error(f"❌ Unknown model: {model_name}")
            return None
            
        model_path = Path(model_file)
        if not model_path.exists():
            st.error(f"❌ Model file '{model_file}' not found in the current directory.")
            return None
            
        model = joblib.load(model_path)
        return model
    except Exception as e:
        st.error(f"❌ Error loading {model_name}: {str(e)}")
        return None

# ============================================================================
# PREDICTION FUNCTION WITH PROPER PIPELINE
# ============================================================================

def predict_with_pipeline(
    features: Dict[str, float],
    model: Any,
    scaler: Any,
    debug: bool = False
) -> Tuple[str, Optional[float], Dict[str, Any]]:
    """
    Execute the complete prediction pipeline with proper scaling and prediction.
    """
    debug_info = {}
    
    # Step 1: Create DataFrame with EXACT feature order
    feature_df = pd.DataFrame([features])[FEATURE_NAMES]
    debug_info['input_dataframe'] = feature_df.copy()
    
    # Step 2: Apply scaler.transform (NOT fit_transform)
    scaled_features = scaler.transform(feature_df)
    debug_info['scaled_features'] = scaled_features.copy()
    
    # Step 3: Make prediction using model.predict()
    prediction = model.predict(scaled_features)
    debug_info['raw_prediction'] = prediction[0]
    
    # Step 4: Get probability if available
    probability = None
    try:
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(scaled_features)
            probability = np.max(proba) * 100
            debug_info['probabilities'] = proba[0]
            debug_info['max_probability'] = probability
    except Exception as e:
        debug_info['probability_error'] = str(e)
    
    # Step 5: Map prediction to label using LABELS dictionary
    prediction_label = LABELS.get(prediction[0], f"Unknown ({prediction[0]})")
    debug_info['prediction_label'] = prediction_label
    
    return prediction_label, probability, debug_info

# ============================================================================
# SIDEBAR RENDERING
# ============================================================================

def render_sidebar() -> Tuple[str, bool]:
    """Render the sidebar with navigation and controls."""
    with st.sidebar:
        # Project Header
        st.markdown("""
        <div style="text-align: center; padding: 10px 0 20px 0;">
            <h1 style="font-size: 2.5rem; margin: 0;">⚡</h1>
            <h2 style="margin: 0; font-weight: 600; color: #ffffff;">Grid Stability</h2>
            <p style="margin: 0; opacity: 0.7; color: #a0a0a0;">ML Prediction System</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.divider()
        
        # Navigation
        st.markdown("### 🧭 Navigation")
        page = st.radio(
            "Select Section",
            ["🏠 Prediction", "📊 Model Comparison", "ℹ️ About"],
            label_visibility="collapsed",
            key="navigation_radio"
        )
        
        st.divider()
        
        # Algorithm Selection
        st.markdown("### 🤖 Algorithm Selection")
        selected_model = st.selectbox(
            "Choose Model",
            options=list(MODEL_FILES.keys()),
            index=3,
            help="Select the machine learning model for prediction",
            key="model_selector"
        )
        
        # Display model accuracy
        accuracy = MODEL_ACCURACIES.get(selected_model, 0)
        st.info(f"📈 Model Accuracy: **{accuracy:.2f}%**")
        
        st.divider()
        
        # Debug Mode Toggle
        debug_mode = st.toggle(
            "🐛 Debug Mode",
            value=False,
            help="Enable to see detailed prediction pipeline information",
            key="debug_toggle"
        )
        
        st.divider()
        
        # Project Information
        st.markdown("### 📋 Project Information")
        with st.expander("ℹ️ About Dataset", expanded=False):
            st.markdown("""
            **Electrical Grid Stability Dataset**
            
            - 12 Input Features
            - 2 Target Classes
            - Features include:
                - Reaction Times (4)
                - Power Values (4)  
                - Price Elasticity (4)
            """)
        
        with st.expander("📊 Model Performance", expanded=False):
            perf_df = pd.DataFrame({
                "Model": list(MODEL_ACCURACIES.keys()),
                "Accuracy (%)": list(MODEL_ACCURACIES.values())
            })
            perf_df = perf_df.sort_values("Accuracy (%)", ascending=False)
            st.dataframe(
                perf_df,
                hide_index=True,
                use_container_width=True
            )
            st.caption("🏆 Best: Support Vector Classifier")
        
        with st.expander("👨‍💻 Developer", expanded=False):
            st.markdown("""
            **Developed by:** AIML Team  
            **Project:** Grid Stability Classification  
            **Version:** 2.0.0  
            **Date:** 2024
            """)
        
        st.divider()
        st.caption("⚡ Powered by Streamlit")
        
        # Store page in session state
        st.session_state.page = page
        
        return selected_model, debug_mode

# ============================================================================
# PREDICTION PAGE
# ============================================================================

def render_prediction_page(selected_model: str, scaler: Any, debug_mode: bool) -> None:
    """Render the main prediction page."""
    
    # Page header
    st.markdown("""
    <div style="text-align: center; padding: 20px 0 10px 0;">
        <h1 style="font-size: 2.5rem; margin: 0; color: #ffffff;">⚡ Grid Stability Predictor</h1>
        <p style="font-size: 1.1rem; opacity: 0.8; color: #a0a0a0;">
            Predict electrical grid stability using machine learning
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.divider()
    
    # Display selected model
    st.info(f"🤖 Selected Model: **{selected_model}** (Accuracy: {MODEL_ACCURACIES[selected_model]:.2f}%)")
    
    if debug_mode:
        st.warning("🐛 Debug Mode is ENABLED - Detailed prediction information will be shown")
    
    # Create two columns for the form
    col1, col2 = st.columns(2, gap="large")
    
    # Input form
    with st.form(key="prediction_form"):
        # Helper function to create input fields
        def create_inputs(columns, feature_list):
            for i, feature in enumerate(feature_list):
                col_idx = i % 2
                with columns[col_idx]:
                    help_text = FEATURE_HELP.get(feature, "")
                    
                    # Only create the widget with the key
                    # DO NOT assign st.session_state[feature] here
                    st.number_input(
                        label=feature.replace("_", " "),
                        value=st.session_state[feature],
                        step=0.01,
                        format="%.6f",
                        help=help_text,
                        key=feature  # Use feature name as the key
                    )
        
        # Create inputs in two columns
        create_inputs([col1, col2], FEATURE_NAMES)
        
        # Action buttons
        col_buttons = st.columns(4)
        
        with col_buttons[0]:
            submit_button = st.form_submit_button(
                "🔮 Predict",
                use_container_width=True,
                type="primary"
            )
        
        with col_buttons[1]:
            reset_button = st.form_submit_button(
                "🔄 Reset",
                use_container_width=True
            )
        
        with col_buttons[2]:
            test1_button = st.form_submit_button(
                "🧪 Test Case 1",
                use_container_width=True
            )
        
        with col_buttons[3]:
            test2_button = st.form_submit_button(
                "🧪 Test Case 2",
                use_container_width=True
            )
        
        # Handle Reset button - set action in session state
        if reset_button:
            st.session_state.action = 'reset'
            st.rerun()
        
        # Handle Test Case 1 button - set action in session state
        if test1_button:
            st.session_state.action = 'test1'
            st.rerun()
        
        # Handle Test Case 2 button - set action in session state
        if test2_button:
            st.session_state.action = 'test2'
            st.rerun()
        
        # Handle Predict button
        if submit_button:
            # Get current features from session state
            features = {name: st.session_state[name] for name in FEATURE_NAMES}
            
            # Load model
            model = load_model(selected_model)
            
            if model is not None and scaler is not None:
                try:
                    # Make prediction
                    with st.spinner("🔄 Processing prediction..."):
                        time.sleep(0.3)
                        label, probability, debug_info = predict_with_pipeline(
                            features, model, scaler, debug_mode
                        )
                    
                    # Store prediction result in session state
                    st.session_state.prediction_result = {
                        'label': label,
                        'probability': probability,
                        'debug_info': debug_info,
                        'model': selected_model
                    }
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"❌ Error during prediction: {str(e)}")
                    if debug_mode:
                        st.exception(e)
            else:
                st.error("❌ Model or scaler not available. Please check the model files.")
    
    # Display prediction result if available
    if st.session_state.prediction_result is not None:
        result = st.session_state.prediction_result
        label = result['label']
        probability = result['probability']
        debug_info = result['debug_info']
        model_name = result['model']
        
        st.divider()
        st.markdown("### 📊 Prediction Result")
        
        # Determine card style based on prediction
        is_stable = label == "Stable"
        card_color = "#28a745" if is_stable else "#dc3545"
        card_bg = "#d4edda" if is_stable else "#f8d7da"
        card_icon = "✅" if is_stable else "⚠️"
        
        # Create prediction card
        st.markdown(f"""
        <div style="
            background-color: {card_bg};
            border-left: 6px solid {card_color};
            border-radius: 12px;
            padding: 25px 30px;
            margin: 20px 0;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        ">
            <div style="display: flex; align-items: center; gap: 15px;">
                <span style="font-size: 3rem;">{card_icon}</span>
                <div>
                    <h2 style="margin: 0; color: {card_color};">
                        Grid Status: {label.upper()}
                    </h2>
                    <p style="margin: 5px 0 0 0; opacity: 0.8;">
                        Model: {model_name}
                    </p>
                    {f'<p style="margin: 5px 0 0 0; opacity: 0.8;">Confidence: {probability:.2f}%</p>' if probability else '<p style="margin: 5px 0 0 0; opacity: 0.8;">Confidence: N/A (model does not support predict_proba)</p>'}
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Debug information
        if debug_mode:
            st.divider()
            st.markdown("### 🐛 Debug Information")
            
            col_debug1, col_debug2 = st.columns(2)
            
            with col_debug1:
                st.markdown("#### 📋 Input DataFrame")
                st.dataframe(debug_info['input_dataframe'], use_container_width=True)
                
                st.markdown("#### 📊 Raw Prediction")
                st.code(f"Prediction Value: {debug_info['raw_prediction']}")
                st.code(f"Prediction Label: {debug_info['prediction_label']}")
            
            with col_debug2:
                st.markdown("#### 📈 Scaled Features")
                scaled_df = pd.DataFrame(
                    debug_info['scaled_features'],
                    columns=FEATURE_NAMES
                )
                st.dataframe(scaled_df, use_container_width=True)
                
                if 'probabilities' in debug_info:
                    st.markdown("#### 🎯 Class Probabilities")
                    prob_df = pd.DataFrame({
                        'Class': ['Stable', 'Unstable'],
                        'Probability': debug_info['probabilities']
                    })
                    st.dataframe(prob_df, use_container_width=True)
                
                st.markdown("#### 🔧 Feature Order")
                st.code(", ".join(FEATURE_NAMES))

# ============================================================================
# MODEL COMPARISON PAGE
# ============================================================================

def render_model_comparison() -> None:
    """Render the model comparison page with performance metrics."""
    st.markdown("""
    <div style="text-align: center; padding: 20px 0 10px 0;">
        <h1 style="font-size: 2.5rem; margin: 0; color: #ffffff;">📊 Model Performance Comparison</h1>
        <p style="font-size: 1.1rem; opacity: 0.8; color: #a0a0a0;">
            Compare accuracy across different algorithms
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.divider()
    
    # Create DataFrame for comparison
    comparison_df = pd.DataFrame({
        "Model": list(MODEL_ACCURACIES.keys()),
        "Accuracy (%)": list(MODEL_ACCURACIES.values())
    })
    
    # Sort by accuracy descending
    comparison_df = comparison_df.sort_values("Accuracy (%)", ascending=False)
    
    # Find best model
    best_model = comparison_df.iloc[0]
    
    # Display best model card
    st.markdown(f"""
    <div style="
        background-color: #1e2a3a;
        border-radius: 12px;
        padding: 20px;
        margin: 20px 0;
        border-left: 6px solid #ffc107;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    ">
        <h3 style="color: #ffc107;">🏆 Best Performing Model</h3>
        <p style="font-size: 1.2rem; margin: 5px 0; color: #ffffff;">
            <strong>{best_model['Model']}</strong> - {best_model['Accuracy (%)']:.2f}% accuracy
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Display table
    st.markdown("### 📋 Detailed Performance Metrics")
    st.dataframe(
        comparison_df,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Model": st.column_config.TextColumn("Algorithm"),
            "Accuracy (%)": st.column_config.NumberColumn("Accuracy (%)", format="%.2f%%")
        }
    )
    
    # Bar chart
    st.markdown("### 📈 Accuracy Visualization")
    st.bar_chart(
        comparison_df.set_index("Model"),
        use_container_width=True,
        height=400
    )
    
    # Additional insights
    st.divider()
    st.markdown("### 💡 Performance Insights")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            "🎯 Highest Accuracy",
            f"{comparison_df['Accuracy (%)'].max():.2f}%",
            delta="Best Model"
        )
    
    with col2:
        st.metric(
            "📊 Average Accuracy",
            f"{comparison_df['Accuracy (%)'].mean():.2f}%",
            delta="All Models"
        )
    
    with col3:
        range_val = comparison_df['Accuracy (%)'].max() - comparison_df['Accuracy (%)'].min()
        st.metric(
            "📈 Accuracy Range",
            f"{range_val:.2f}%",
            delta="Variance"
        )

# ============================================================================
# ABOUT PAGE
# ============================================================================

def render_about_page() -> None:
    """Render the about page with project information."""
    st.markdown("""
    <div style="text-align: center; padding: 20px 0 10px 0;">
        <h1 style="font-size: 2.5rem; margin: 0; color: #ffffff;">ℹ️ About This Project</h1>
        <p style="font-size: 1.1rem; opacity: 0.8; color: #a0a0a0;">
            Electrical Grid Stability Prediction System
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.divider()
    
    st.markdown("""
    ### 🎯 Project Overview
    
    This application uses machine learning to predict the stability of electrical grids based on 
    various operational parameters. The system analyzes 12 input features to determine whether 
    the grid will remain stable or become unstable.
    
    ### 📊 Dataset Information
    
    **Features:**
    - **Reaction Time (4 features)**: Response times for different consumer types
    - **Power (4 features)**: Power consumption values for different consumer types  
    - **Price Elasticity (4 features)**: Price sensitivity metrics for different consumer types
    
    **Target:**
    - **Grid Stability**: Binary classification (Stable/Unstable)
    
    ### 🤖 Models Implemented
    
    The following machine learning models are available:
    
    1. **Logistic Regression** (97.37% accuracy)
    2. **Decision Tree** (94.74% accuracy)
    3. **Random Forest** (96.49% accuracy)
    4. **Support Vector Classifier** (98.25% accuracy) ⭐ Best Performance
    5. **K-Nearest Neighbors** (94.74% accuracy)
    
    ### 🛠️ Technology Stack
    
    - **Frontend**: Streamlit
    - **Backend**: Python
    - **ML Libraries**: scikit-learn, joblib
    - **Data Processing**: NumPy, pandas
    
    ### 🚀 How to Use
    
    1. **Select Model**: Choose from 5 different algorithms in the sidebar
    2. **Input Features**: Enter values for all 12 parameters
    3. **Test Cases**: Use Test Case 1 or Test Case 2 buttons for quick testing
    4. **Predict**: Click the "Predict" button to get results
    5. **Debug**: Enable Debug Mode to see detailed prediction pipeline
    6. **Compare**: View model performance in the comparison section
    
    ### 📝 Important Notes
    
    - All models are pre-trained and saved as pickle files
    - Input features are automatically scaled using the saved scaler
    - Predictions include confidence scores when available
    - The application is fully responsive and works on mobile devices
    - Debug Mode shows the complete prediction pipeline for verification
    
    ### 🔧 Prediction Pipeline
    
    1. Create DataFrame with exact feature order
    2. Apply scaler.transform() (NOT fit_transform)
    3. Use model.predict() for prediction
    4. Map prediction to labels using LABELS dictionary
    5. Display results with confidence if available
    """)
    
    st.divider()
    st.caption("⚡ Developed for AIML Classification Project | 2024")

# ============================================================================
# MAIN APPLICATION
# ============================================================================

def main() -> None:
    """Main application entry point."""
    # Apply dark theme styling
    st.markdown("""
    <style>
        .stApp {
            background-color: #0e1117;
            color: #ffffff;
        }
        .stMarkdown {
            color: #ffffff;
        }
        .stButton button {
            background-color: #2e3b4e;
            color: #ffffff;
            border: 1px solid #4a5568;
        }
        .stButton button:hover {
            background-color: #4a5568;
            border-color: #6b7a8a;
        }
        .stSelectbox label, .stNumberInput label {
            color: #e0e0e0;
        }
        .stSidebar {
            background-color: #1a2332;
        }
        .stSidebar .stMarkdown {
            color: #e0e0e0;
        }
        .stAlert {
            background-color: #1e2a3a;
        }
        div[data-testid="stMetricValue"] {
            color: #ffffff;
        }
        div[data-testid="stMetricLabel"] {
            color: #a0a0a0;
        }
        .stDataFrame {
            background-color: #1a2332;
        }
    </style>
    """, unsafe_allow_html=True)
    
    # Load scaler once at start
    scaler = load_scaler()
    
    # Check if scaler loaded successfully
    if scaler is None:
        st.error("🚫 Application cannot start: Scaler file missing.")
        st.stop()
    
    # Render sidebar and get selected model and debug mode
    selected_model, debug_mode = render_sidebar()
    
    # Get current page from session state
    page = st.session_state.get('page', '🏠 Prediction')
    
    # Render appropriate page
    if page == '🏠 Prediction':
        render_prediction_page(selected_model, scaler, debug_mode)
    elif page == '📊 Model Comparison':
        render_model_comparison()
    elif page == 'ℹ️ About':
        render_about_page()
    else:
        render_prediction_page(selected_model, scaler, debug_mode)
    
    # Footer
    st.divider()
    st.markdown("""
    <div style="text-align: center; padding: 20px 0; opacity: 0.7; color: #a0a0a0;">
        <p style="margin: 0;">⚡ Project Developed for AIML Classification Project ⚡</p>
        <p style="margin: 5px 0 0 0; font-size: 0.9rem;">Made with ❤️ using Python + Streamlit</p>
    </div>
    """, unsafe_allow_html=True)

# ============================================================================
# APPLICATION ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    main()