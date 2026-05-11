import json
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

def build_index():
    print("Loading catalog...")
    with open("catalog.json", "r", encoding="utf-8") as f:
        catalog = json.load(f)
    
    print(f"Building search index for {len(catalog)} assessments...")
    
    texts = []
    for item in catalog:
        text = f"{item['name']} {item['description']} {' '.join(item.get('test_types', []))}"
        texts.append(text)
    
    vectorizer = TfidfVectorizer(ngram_range=(1,2))
    matrix = vectorizer.fit_transform(texts)
    
    with open("catalog_index.pkl", "wb") as f:
        pickle.dump({"vectorizer": vectorizer, "matrix": matrix, "catalog": catalog}, f)
    
    print(f"Index saved to catalog_index.pkl!")
    print("Done!")

if __name__ == "__main__":
    build_index()