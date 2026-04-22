import re
import gradio as gr
from transformers import pipeline

classifier = pipeline(
    "text-classification",
    model="HooshvareLab/bert-fa-base-uncased-sentiment-snappfood"
)

def normalize_persian(text):
    text = str(text)
    text = text.replace("ي", "ی").replace("ك", "ک")
    text = text.replace("ـ", "")
    text = re.sub(r"\s+", " ", text).strip()
    return text

def map_sentiment(label):
    if label == "HAPPY" or label == "LABEL_1":
        return "😊 Positive"
    elif label == "SAD" or label == "LABEL_0":
        return "😢 Negative"
    return label

def analyze_sentiment(text):
    sentences = text.split("\n")
    results = []

    for sentence in sentences:
        if sentence.strip() == "":
            continue

        clean_text = normalize_persian(sentence)
        result = classifier(clean_text)[0]

        raw_label = result["label"]
        final_label = map_sentiment(raw_label)
        score = round(result["score"], 4)

        results.append(
            f"Original: {sentence}\n"
            f"Cleaned : {clean_text}\n"
            f"Sentiment: {final_label}\n"
            f"Confidence: {score}\n"
            f"{'-' * 40}"
        )

    return "\n".join(results)

demo = gr.Interface(
    fn=analyze_sentiment,
    inputs=gr.Textbox(
        lines=10,
        label="Enter multiple Persian sentences (one sentence per line)",
        placeholder="این فیلم خیلی عالی بود\nپزشکیان غلط کرده\nتو هیچ عددی نیستی در مقابل ایران"
    ),
    outputs=gr.Textbox(label="Sentiment Analysis Results"),
    title="Persian Sentiment Analysis",
    description="Analyze multiple Persian sentences using HooshvareLab sentiment model"
)

demo.launch()