import streamlit as st
import pandas as pd
import numpy as np
import pickle
import gender_guesser.detector as gender

# Load the trained model and language dictionary
@st.cache_resource
def load_model():
    with open('fake_account_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('lang_dict.pkl', 'rb') as f:
        lang_dict = pickle.load(f)
    return model, lang_dict

def predict_sex(name):
    d = gender.Detector(case_sensitive=False)
    first_name = str(name).split(' ')[0]
    sex = d.get_gender(u"{}".format(first_name))
    
    sex_code_dict = {'female': -2, 'mostly_female': -1, 'unknown': 0, 'andy': 0, 'mostly_male': 1, 'male': 2}
    code = sex_code_dict.get(sex, 0)  # Default to 0 if sex not found
    
    return code

def extract_features_single(account_data, lang_dict):
    """Extract features for a single account"""
    # Get language code
    lang = account_data.get('lang', 'en')
    lang_code = lang_dict.get(lang, 0)  # Default to 0 if language not found
    
    # Get sex code
    name = account_data.get('name', '')
    sex_code = predict_sex(name)
    
    # Create feature vector
    features = [
        account_data.get('statuses_count', 0),
        account_data.get('followers_count', 0),
        account_data.get('friends_count', 0),
        account_data.get('favourites_count', 0),
        account_data.get('listed_count', 0),
        sex_code,
        lang_code
    ]
    
    return np.array(features).reshape(1, -1)

def main():
    st.set_page_config(page_title="Fake Account Detection", page_icon="🔍", layout="wide")
    
    st.title("🔍 Fake Account Detection System")
    st.write("Enter account details to check if it's a genuine or fake account using our Random Forest model.")
    
    # Load model
    try:
        model, lang_dict = load_model()
        st.success("✅ Model loaded successfully!")
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        return
    
    # Create two columns
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("Account Information")
        
        # Input fields
        name = st.text_input("Full Name", placeholder="e.g., John Doe")
        
        col_a, col_b = st.columns(2)
        with col_a:
            statuses_count = st.number_input("Number of Posts/Tweets", min_value=0, value=0)
            followers_count = st.number_input("Followers Count", min_value=0, value=0)
            friends_count = st.number_input("Following Count", min_value=0, value=0)
        
        with col_b:
            favourites_count = st.number_input("Likes/Favorites Count", min_value=0, value=0)
            listed_count = st.number_input("Listed Count", min_value=0, value=0)
            
        # Language selection
        available_languages = list(lang_dict.keys())
        lang = st.selectbox("Account Language", options=available_languages, index=0 if 'en' not in available_languages else available_languages.index('en'))
        
        # Predict button
        if st.button("🔍 Analyze Account", type="primary"):
            # Prepare account data
            account_data = {
                'name': name,
                'statuses_count': statuses_count,
                'followers_count': followers_count,
                'friends_count': friends_count,
                'favourites_count': favourites_count,
                'listed_count': listed_count,
                'lang': lang
            }
            
            # Extract features
            features = extract_features_single(account_data, lang_dict)
            
            # Make prediction
            prediction = model.predict(features)[0]
            prediction_proba = model.predict_proba(features)[0]
            
            # Display results in the second column
            with col2:
                st.header("Analysis Results")
                
                if prediction == 1:
                    st.error("🚨 **FAKE ACCOUNT DETECTED**")
                    confidence = prediction_proba[1] * 100
                    st.write(f"**Confidence:** {confidence:.1f}%")
                else:
                    st.success("✅ **GENUINE ACCOUNT**")
                    confidence = prediction_proba[0] * 100
                    st.write(f"**Confidence:** {confidence:.1f}%")
                
                # Display probability breakdown
                st.subheader("Probability Breakdown")
                st.write(f"• Genuine: {prediction_proba[0]:.3f} ({prediction_proba[0]*100:.1f}%)")
                st.write(f"• Fake: {prediction_proba[1]:.3f} ({prediction_proba[1]*100:.1f}%)")
                
                # Feature importance (simplified)
                st.subheader("Account Summary")
                sex_code = predict_sex(name)
                sex_mapping = {-2: 'Female', -1: 'Mostly Female', 0: 'Unknown', 1: 'Mostly Male', 2: 'Male'}
                
                st.write(f"• **Name:** {name}")
                st.write(f"• **Predicted Gender:** {sex_mapping.get(sex_code, 'Unknown')}")
                st.write(f"• **Language:** {lang}")
                st.write(f"• **Posts:** {statuses_count:,}")
                st.write(f"• **Followers:** {followers_count:,}")
                st.write(f"• **Following:** {friends_count:,}")
                
                # Calculate engagement ratios for additional insights
                if followers_count > 0:
                    following_ratio = friends_count / followers_count
                    st.write(f"• **Following/Followers Ratio:** {following_ratio:.2f}")
                
                if statuses_count > 0 and followers_count > 0:
                    engagement = favourites_count / (statuses_count * followers_count)
                    st.write(f"• **Engagement Rate:** {engagement:.6f}")
    
    # Information section
    st.markdown("---")
    st.subheader("ℹ️ How it works")
    st.write("""
    This system uses a Random Forest machine learning model trained on social media account features to detect fake accounts. 
    The model analyzes:
    - Account activity metrics (posts, followers, following, likes)
    - Predicted gender based on name
    - Account language
    - Various engagement ratios
    
    **Note:** This is a demonstration model. For production use, additional features and validation would be recommended.
    """)

if __name__ == "__main__":
    main()
