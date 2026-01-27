from transformers import pipeline

# Creating pipeline for text classification
print("Loading model... (this may take a moment on first run)")
pipe = pipeline("text-classification", model="idobn/twitter-mbti-v2")
print("Model loaded successfully!\n")

# Sending a request to classify text
try:
    while True:
        test_text = input("Enter text to classify (or 'quit' to exit): ").strip()

        if test_text.lower() == "quit":
            print("Goodbye!")
            break

        if not test_text:
            print("Please enter some text.\n")
            continue

        result = pipe(test_text)

        print("\n--- Model Output ---")
        print(result)

        # Extracting the top prediction
        top_prediction = result[0]
        print(
            f"Top Prediction: {top_prediction['label']} (Confidence: {top_prediction['score']:.2%})\n"
        )

except Exception as e:
    print(f"Error: {e}")
    print(
        f"Make sure the model 'idobn/twitter-mbti-v2' exists at https://huggingface.co/idobn/twitter-mbti-v2"
    )
