from transformers import pipeline

# Global pipeline instance (cached singleton)
_pipeline = None


def get_pipeline():
    """
    Returns a cached singleton instance of the text classification pipeline.
    Loads the model on first call, subsequent calls return the cached instance.
    """
    global _pipeline
    if _pipeline is None:
        print("Loading model... (this may take a moment on first run)")
        _pipeline = pipeline("text-classification", model="idobn/twitter-mbti-v2")
        print("Model loaded successfully!")
    return _pipeline


def classify_text(text: str) -> dict:
    """
    Classifies the given text and returns structured results.
    
    Args:
        text: The text to classify
        
    Returns:
        dict with keys:
            - raw: List of predictions from the HuggingFace pipeline (as-is)
            - top_label: The label of the top prediction
            - confidence: Confidence score as a float
            - confidence_percent: Confidence formatted as percentage string
    """
    pipe = get_pipeline()
    result = pipe(text)
    
    top_prediction = result[0]
    
    return {
        "raw": result,
        "top_label": top_prediction["label"],
        "confidence": top_prediction["score"],
        "confidence_percent": f"{top_prediction['score']:.2%}"
    }


if __name__ == "__main__":
    # CLI mode for backward compatibility
    try:
        while True:
            test_text = input("Enter text to classify (or 'quit' to exit): ").strip()

            if test_text.lower() == "quit":
                print("Goodbye!")
                break

            if not test_text:
                print("Please enter some text.\n")
                continue

            result = classify_text(test_text)

            print("\n--- Model Output ---")
            print(result["raw"])
            print(
                f"Top Prediction: {result['top_label']} (Confidence: {result['confidence_percent']})\n"
            )

    except Exception as e:
        print(f"Error: {e}")
        print(
            f"Make sure the model 'idobn/twitter-mbti-v2' exists at https://huggingface.co/idobn/twitter-mbti-v2"
        )
