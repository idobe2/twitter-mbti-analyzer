import streamlit as st
from model import classify_text

# MBTI personality profiles dictionary
MBTI_PROFILES = {
    "INTJ": "The Strategist - Analytical, innovative, and independent. Natural problem-solvers who focus on long-term vision.",
    "INTP": "The Logician - Curious, theoretical, and objective. Enjoys exploring ideas and abstract concepts.",
    "ENTJ": "The Commander - Decisive, efficient, and goal-oriented. Natural leaders who drive ambitious projects.",
    "ENTP": "The Debater - Witty, clever, and argumentative. Enjoys challenging ideas and exploring possibilities.",
    "INFJ": "The Advocate - Compassionate, insightful, and principled. Driven by values and understanding others.",
    "INFP": "The Mediator - Idealistic, creative, and empathetic. Seeks authenticity and personal growth.",
    "ENFJ": "The Protagonist - Charismatic, inspiring, and people-focused. Natural motivators who care about others.",
    "ENFP": "The Campaigner - Enthusiastic, spontaneous, and creative. Loves connecting with people and exploring ideas.",
    "ISTJ": "The Logistician - Responsible, reliable, and practical. Organized and dedicated to duty and tradition.",
    "ISFJ": "The Defender - Supportive, protective, and loyal. Detail-oriented and committed to helping others.",
    "ESTJ": "The Executive - Efficient, organized, and commanding. Values tradition and clear hierarchy.",
    "ESFJ": "The Consul - Warm, sociable, and cooperative. Enjoys being helpful and maintaining harmony.",
    "ISTP": "The Virtuoso - Pragmatic, flexible, and hands-on. Excellent at troubleshooting and understanding how things work.",
    "ISFP": "The Adventurer - Sensitive, artistic, and spontaneous. Appreciates beauty and living in the moment.",
    "ESTP": "The Entrepreneur - Bold, resourceful, and energetic. Enjoys action, excitement, and making things happen.",
    "ESFP": "The Entertainer - Outgoing, spontaneous, and fun-loving. Natural performers who live for the spotlight.",
}


def get_personality_profile(label: str) -> str:
    """
    Returns a personality profile for the given MBTI label.
    Falls back to a generic message if the label is not recognized.
    """
    return MBTI_PROFILES.get(
        label,
        f"MBTI Type: {label} - A unique personality profile based on text analysis."
    )


def main():
    # Page configuration
    st.set_page_config(
        page_title="Twitter MBTI Classifier",
        page_icon="🧠",
        layout="centered",
        initial_sidebar_state="expanded"
    )
    
    st.title("🧠 Twitter MBTI Personality Classifier")
    
    # Disclaimer
    st.info(
        "⚠️ **Disclaimer:** This is a probabilistic text classification model, "
        "not a psychological diagnosis. It analyzes tweet sentiment/style and assigns "
        "an MBTI label for entertainment purposes only."
    )
    
    # Initialize session state for history
    if "history" not in st.session_state:
        st.session_state.history = []
    
    # Input section
    st.subheader("Enter Your Tweet")
    tweet_text = st.text_area(
        "Paste or type a tweet to analyze:",
        placeholder="e.g., Just finished an amazing book on AI and philosophy! 🤖📚",
        height=120,
        label_visibility="collapsed"
    )
    
    # Analyze button
    col1, col2 = st.columns([1, 4])
    with col1:
        analyze_button = st.button("Analyze", use_container_width=True)
    
    # Process classification
    if analyze_button:
        # Validation
        if not tweet_text or not tweet_text.strip():
            st.error("❌ Please enter some text to classify!")
        else:
            try:
                with st.spinner("🔍 Analyzing tweet..."):
                    result = classify_text(tweet_text.strip())
                
                # Store in history (keep last 10)
                st.session_state.history.insert(0, {
                    "text": tweet_text.strip(),
                    "result": result
                })
                if len(st.session_state.history) > 10:
                    st.session_state.history = st.session_state.history[:10]
                
                # Display results
                st.success("✅ Classification complete!")
                
                # Results section
                st.subheader("Results")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("MBTI Type", result["top_label"])
                with col2:
                    st.metric("Confidence", result["confidence_percent"])
                with col3:
                    st.metric("Score", f"{result['confidence']:.4f}")
                
                # Personality profile
                st.subheader("Personality Profile")
                profile = get_personality_profile(result["top_label"])
                st.write(profile)
                
                # Raw output (expandable)
                with st.expander("📋 View Raw Model Output"):
                    st.json(result["raw"])
                
            except Exception as e:
                st.error(
                    f"❌ Error during classification: {str(e)}\n\n"
                    f"Please ensure the model 'idobn/twitter-mbti-v2' is available "
                    f"at https://huggingface.co/idobn/twitter-mbti-v2"
                )
    
    # History sidebar
    if st.session_state.history:
        with st.sidebar:
            st.subheader("📜 Recent Analyses")
            if st.button("Clear History", use_container_width=True):
                st.session_state.history = []
                st.rerun()
            
            st.divider()
            
            for idx, entry in enumerate(st.session_state.history, 1):
                with st.expander(
                    f"{idx}. {entry['text'][:40]}... → **{entry['result']['top_label']}**",
                    expanded=False
                ):
                    st.write(f"**Text:** {entry['text']}")
                    st.write(f"**Type:** {entry['result']['top_label']}")
                    st.write(f"**Confidence:** {entry['result']['confidence_percent']}")


if __name__ == "__main__":
    main()
