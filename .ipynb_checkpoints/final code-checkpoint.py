"""
================================================================================
GEN AI PRINCIPLES - Course Project II
Multimodal Conversational AI for E-commerce: A Vision-Language Approach
================================================================================

University of Chicago | Applied Data Science | ADSP 32027 Section ON01

Students:
    - Huanlin Dai
    - Eric Dick

Project Overview:
    A multimodal conversational chatbot for e-commerce that answers product-
    related questions using both text and images. The system utilizes the
    Amazon Product Dataset 2020 with CLIP embeddings, ChromaDB vector storage,
    and LLM-powered response generation.

Components:
    1. Multimodal Data Processing (Amazon Product Dataset 2020)
    2. Vision-Language RAG with CLIP embeddings
    3. LLM Integration (TinyLlama)
    4. Streamlit/Gradio User Interface

================================================================================
"""

#############################################
# INSTALL PACKAGES
#############################################

# !uv add transformers torch torchvision sentence-transformers chromadb Pillow streamlit accelerate huggingface_hub

# print("\n" + "=" * 50)
# print("✓ All packages installed!")
# print("=" * 50)


#############################################
# IMPORTS AND CONFIG
#############################################

import os
import requests
import numpy as np
import pandas as pd
from PIL import Image
from io import BytesIO
from typing import List, Dict, Tuple, Optional, Union
import warnings

warnings.filterwarnings("ignore")


def is_valid_str(value):
    """Check if a value is a valid non-empty string (not NaN or empty)."""
    if value is None:
        return False
    s = str(value).strip()
    return s and s.lower() not in ("nan", "none", "")

import torch
import torch.nn.functional as F
from transformers import CLIPProcessor, CLIPModel
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

import chromadb
from chromadb.config import Settings

import matplotlib.pyplot as plt
from IPython.display import display, HTML, clear_output


class Config:
    CLIP_MODEL = "openai/clip-vit-base-patch32"
    LLM_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    DRIVE_PATH = "/content/drive/MyDrive/Final_11302025"
    DATA_FILE = "marketing_sample_for_amazon_com-ecommerce__20200101_20200131__10k_data.csv"
    COLLECTION_NAME = "amazon_products"
    EMBEDDING_DIM = 512
    BATCH_SIZE = 32
    MAX_PRODUCTS = 5000
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


print("=" * 50)
print(f"✓ Device: {Config.DEVICE}")
print(f"✓ PyTorch: {torch.__version__}")
print(f"✓ CUDA: {torch.cuda.is_available()}")
print("=" * 50)


#############################################
# DATA
#############################################

DATA_PATH = "marketing_sample_for_amazon_com-ecommerce__20200101_20200131__10k_data.csv"

print("=" * 60)
print("LOADING AND EXPLORING DATASET")
print("=" * 60)

df_raw = pd.read_csv(DATA_PATH, encoding="utf-8", on_bad_lines="skip")
print(f"\n✓ Loaded {len(df_raw):,} records")
print(f"✓ Columns: {list(df_raw.columns)}")

# Explore categories to understand what's in the dataset
print("\n" + "-" * 60)
print("TOP PRODUCT CATEGORIES:")
print("-" * 60)

if "Category" in df_raw.columns:
    # Extract main category (first part before |)
    df_raw["main_category"] = df_raw["Category"].fillna("").apply(
        lambda x: x.split("|")[0].strip() if x else "Unknown"
    )
    category_counts = df_raw["main_category"].value_counts().head(15)
    for cat, count in category_counts.items():
        print(f"  {cat}: {count:,}")

# Show sample products from each major category
print("\n" + "-" * 60)
print("SAMPLE PRODUCTS BY CATEGORY:")
print("-" * 60)

for cat in category_counts.head(5).index:
    if cat and cat != "Unknown":
        samples = (
            df_raw[df_raw["main_category"] == cat]["Product Name"]
            .dropna()
            .head(3)
            .tolist()
        )
        print(f"\n{cat}:")
        for s in samples:
            print(f"  - {s[:70]}...")


#############################################
# DATA PROCESSOR
#############################################


class DataProcessor:
    def __init__(self, config, data_path=None):
        self.config = config
        self.data_path = data_path
        self.df = None
        self.processed_df = None

    def load_data(self):
        if self.data_path and os.path.exists(self.data_path):
            path = self.data_path
        else:
            uploaded = files.upload()
            path = "/content/" + list(uploaded.keys())[0]

        self.df = pd.read_csv(path, encoding="utf-8", on_bad_lines="skip")
        print(f"✓ Loaded {len(self.df):,} records")
        return self.df

    def preprocess_data(self):
        df = self.df.copy()

        # Exact column mappings for Amazon Product Dataset 2020
        column_mappings = {
            "product_id": "Uniq Id",
            "product_name": "Product Name",
            "brand": "Brand Name",
            "price": "Selling Price",
            "category": "Category",
            "description": "About Product",
            "image_url": "Image",
            "specifications": "Product Specification",
            "technical_details": "Technical Details",
            "product_description": "Product Description",
        }

        for new_col, old_col in column_mappings.items():
            if old_col in df.columns:
                df[new_col] = df[old_col]
            else:
                df[new_col] = ""

        # Fill NaN values
        text_cols = [
            "product_name",
            "brand",
            "category",
            "description",
            "specifications",
            "technical_details",
            "product_description",
        ]
        for col in text_cols:
            df[col] = df[col].fillna("").astype(str)

        # Create comprehensive combined text
        def create_combined_text(row):
            parts = []

            name = str(row["product_name"]).strip()
            if is_valid_str(name):
                parts.append(f"Product: {name}")

            brand = str(row["brand"]).strip()
            if is_valid_str(brand):
                parts.append(f"Brand: {brand}")

            category = str(row["category"]).strip()
            if is_valid_str(category):
                # Clean up category
                cats = category.replace(" | ", " > ")
                parts.append(f"Category: {cats}")

            desc = str(row["description"]).strip()
            if is_valid_str(desc) and len(desc) > 20:
                # Remove common boilerplate
                desc = desc.replace(
                    "Make sure this fits by entering your model number.", ""
                ).strip()
                if desc:
                    parts.append(f"Features: {desc[:400]}")

            specs = str(row["specifications"]).strip()
            if is_valid_str(specs) and len(specs) > 10:
                parts.append(f"Specifications: {specs[:200]}")

            return " | ".join(parts)

        df["combined_text"] = df.apply(create_combined_text, axis=1)
        df["combined_text"] = (
            df["combined_text"].str.replace(r"\s+", " ", regex=True).str.strip()
        )

        # Filter out rows with insufficient text
        df = df[df["combined_text"].str.len() > 50]
        df = df[df["product_name"].str.len() > 5]

        if len(df) > self.config.MAX_PRODUCTS:
            df = df.sample(n=self.config.MAX_PRODUCTS, random_state=42)

        df = df.reset_index(drop=True)
        df["idx"] = df.index.astype(str)
        self.processed_df = df

        print(f"✓ Processed {len(df):,} products")
        return df


#############################################
# PROCESS DATA
#############################################

data_processor = DataProcessor(Config, data_path=DATA_PATH)
df = data_processor.load_data()
processed_df = data_processor.preprocess_data()

# Show what we're working with
print("\n" + "=" * 60)
print("PROCESSED DATA SAMPLES:")
print("=" * 60)
for i in range(min(5, len(processed_df))):
    row = processed_df.iloc[i]
    print(f"\n{i+1}. {row['product_name'][:60]}")
    print(f"   Brand: {row['brand'] if row['brand'] else 'N/A'}")
    print(f"   Category: {row['category'][:60] if row['category'] else 'N/A'}")


#############################################
# CLIP EMBEDDER
#############################################


class CLIPEmbedder:
    def __init__(self, config):
        self.device = config.DEVICE
        print(f"Loading CLIP: {config.CLIP_MODEL}")
        self.model = CLIPModel.from_pretrained(config.CLIP_MODEL).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(config.CLIP_MODEL)
        self.model.eval()
        print("✓ CLIP loaded!")

    @torch.no_grad()
    def encode_text(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        texts = [t[:300] for t in texts]
        inputs = self.processor(
            text=texts, return_tensors="pt", padding=True, truncation=True, max_length=77
        ).to(self.device)
        features = self.model.get_text_features(**inputs)
        return F.normalize(features, p=2, dim=-1).cpu().numpy()

    @torch.no_grad()
    def encode_image(self, images):
        if isinstance(images, Image.Image):
            images = [images]
        images = [img.convert("RGB") for img in images]
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        features = self.model.get_image_features(**inputs)
        return F.normalize(features, p=2, dim=-1).cpu().numpy()


clip_embedder = CLIPEmbedder(Config)
print(f"✓ Test embedding shape: {clip_embedder.encode_text('test').shape}")


#############################################
# VECTOR STORE
#############################################


class VectorStore:
    def __init__(self, config, embedder):
        self.embedder = embedder
        self.config = config
        self.client = chromadb.Client(
            Settings(anonymized_telemetry=False, allow_reset=True)
        )
        try:
            self.client.delete_collection(config.COLLECTION_NAME)
        except Exception:
            pass
        self.collection = self.client.create_collection(
            name=config.COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
        )
        print(f"✓ Vector store ready")

    def build_index(self, df, text_column="combined_text", batch_size=32):
        print(f"Building index for {len(df):,} products...")

        for i in range(0, len(df), batch_size):
            batch = df.iloc[i : i + batch_size]
            texts = batch[text_column].tolist()
            embs = self.embedder.encode_text(texts)

            metas = []
            for _, r in batch.iterrows():
                meta = {
                    "product_id": str(r.get("product_id", r.get("idx", ""))),
                    "product_name": str(r.get("product_name", ""))[:500],
                    "brand": str(r.get("brand", ""))[:100],
                    "category": str(r.get("category", ""))[:300],
                    "price": str(r.get("price", "")),
                    "description": str(r.get("description", ""))[:500],
                    "image_url": str(r.get("image_url", ""))[:500],
                }
                metas.append(meta)

            ids = batch["idx"].tolist()
            self.collection.add(embeddings=embs.tolist(), metadatas=metas, ids=ids)

            if (i // batch_size + 1) % 50 == 0:
                print(f"  {i+batch_size}/{len(df)}")

        print(f"✓ Index built: {self.collection.count():,} products")

    def search_by_text(self, query, top_k=5):
        emb = self.embedder.encode_text(query)
        res = self.collection.query(
            query_embeddings=emb.tolist(),
            n_results=top_k,
            include=["metadatas", "distances"],
        )

        results = []
        for i in range(len(res["ids"][0])):
            result = {
                "product_id": res["ids"][0][i],
                "similarity": 1 - res["distances"][0][i],
                **res["metadatas"][0][i],
            }
            results.append(result)
        return results

    def search_by_image(self, image, top_k=5):
        emb = self.embedder.encode_image(image)
        res = self.collection.query(
            query_embeddings=emb.tolist(),
            n_results=top_k,
            include=["metadatas", "distances"],
        )

        results = []
        for i in range(len(res["ids"][0])):
            result = {
                "product_id": res["ids"][0][i],
                "similarity": 1 - res["distances"][0][i],
                **res["metadatas"][0][i],
            }
            results.append(result)
        return results

    def hybrid_search(self, text=None, image=None, top_k=5, text_weight=0.5):
        embs, wts = [], []
        if text:
            embs.append(self.embedder.encode_text(text))
            wts.append(text_weight if image else 1.0)
        if image:
            embs.append(self.embedder.encode_image(image))
            wts.append(1 - text_weight if text else 1.0)

        combined = sum(w * e for w, e in zip(wts, embs))
        combined = combined / np.linalg.norm(combined)

        res = self.collection.query(
            query_embeddings=combined.tolist(),
            n_results=top_k,
            include=["metadatas", "distances"],
        )

        results = []
        for i in range(len(res["ids"][0])):
            result = {
                "product_id": res["ids"][0][i],
                "similarity": 1 - res["distances"][0][i],
                **res["metadatas"][0][i],
            }
            results.append(result)
        return results


#############################################
# BUILD INDEX
#############################################

vector_store = VectorStore(Config, clip_embedder)
vector_store.build_index(processed_df)

#############################################
# GENERATE TEST QUERIES FROM ACTUAL DATA
#############################################

print("\n" + "=" * 60)
print("GENERATING RELEVANT TEST QUERIES FROM DATASET")
print("=" * 60)

# Get actual categories and sample products
categories_in_data = processed_df["category"].apply(
    lambda x: x.split("|")[0].strip() if x else ""
).value_counts()

print("\nCategories in processed data:")
for cat, count in categories_in_data.head(10).items():
    if cat:
        print(f"  {cat}: {count}")

# Create test queries based on ACTUAL products in dataset
test_queries_from_data = []

# Get sample product names to create realistic queries
sample_products = processed_df.sample(min(20, len(processed_df)), random_state=42)
for _, row in sample_products.iterrows():
    name = row["product_name"]
    # Extract key terms from product names
    if "toy" in name.lower() or "game" in name.lower():
        test_queries_from_data.append("board games for family")
    if "funko" in name.lower() or "pop" in name.lower():
        test_queries_from_data.append("Funko Pop collectible figures")
    if "lego" in name.lower():
        test_queries_from_data.append("LEGO building sets")
    if "puzzle" in name.lower():
        test_queries_from_data.append("jigsaw puzzles")

# Add category-based queries
for cat in categories_in_data.head(5).index:
    if cat and "Toys" in cat:
        test_queries_from_data.append("children's toys")
        test_queries_from_data.append("educational toys for kids")
    if cat and "Sports" in cat:
        test_queries_from_data.append("sports equipment")
        test_queries_from_data.append("outdoor recreation gear")

# Remove duplicates and limit
test_queries_from_data = list(set(test_queries_from_data))[:10]

print("\nGenerated test queries based on dataset content:")
for q in test_queries_from_data:
    print(f"  - {q}")


#############################################
# CELL 11: TEST RETRIEVAL WITH RELEVANT QUERIES
#############################################

print("\n" + "=" * 60)
print("TESTING RETRIEVAL WITH DATASET-RELEVANT QUERIES")
print("=" * 60)

# Use queries that match what's actually in the dataset
relevant_test_queries = [
    "Funko Pop collectible figure",
    "board game for family",
    "children's educational toy",
    "action figure",
    "card game",
    "puzzle game",
    "outdoor sports equipment",
    "building blocks toy",
    "plush stuffed animal",
    "science kit for kids",
]

for q in relevant_test_queries[:6]:
    print(f"\nQuery: '{q}'")
    results = vector_store.search_by_text(q, 3)
    for i, r in enumerate(results, 1):
        brand = r["brand"] if is_valid_str(r["brand"]) else "N/A"
        print(f"  {i}. {r['product_name'][:55]}... | {brand} | {r['similarity']:.0%}")


#############################################
# LLM RESPONSE GENERATOR (FIXED - NO HALLUCINATION)
#############################################


class LLMResponseGenerator:
    def __init__(self, config):
        print(f"Loading LLM: {config.LLM_MODEL}")
        self.tokenizer = AutoTokenizer.from_pretrained(config.LLM_MODEL)
        self.model = AutoModelForCausalLM.from_pretrained(
            config.LLM_MODEL,
            torch_dtype=torch.float16 if config.DEVICE == "cuda" else torch.float32,
            device_map="auto" if config.DEVICE == "cuda" else None,
        )
        if config.DEVICE == "cpu":
            self.model = self.model.to(config.DEVICE)

        self.pipe = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            max_new_tokens=200,
            do_sample=True,
            temperature=0.3,  # Lower temperature to reduce hallucination
            top_p=0.9,
        )
        print("✓ LLM loaded!")

    def generate(self, query, products, query_type="text"):
        if not products:
            return "I couldn't find any products matching your query. Please try different search terms."

        # Build context ONLY from retrieved products - be strict
        context_parts = []
        for i, p in enumerate(products[:3], 1):
            name = p.get("product_name", "Unknown")
            brand = p.get("brand", "Not specified")
            price = p.get("price", "Not available")
            category = p.get("category", "")[:80]
            desc = p.get("description", "")[:150]

            product_info = f"Product {i}: {name}"
            if is_valid_str(brand):
                product_info += f" | Brand: {brand}"
            if is_valid_str(price):
                product_info += f" | Price: {price}"
            if is_valid_str(category):
                product_info += f" | Category: {category}"
            if is_valid_str(desc):
                product_info += f" | Details: {desc}"
            context_parts.append(product_info)

        context = "\n".join(context_parts)

        # Strict prompt to prevent hallucination
        prompt = f"""<|system|>
You are a helpful e-commerce assistant. IMPORTANT: Only describe products from the provided list. Do not make up or invent any products, prices, or features that are not in the list below.</s>
<|user|>
Customer asked: "{query}"

Here are the ONLY products found in our catalog:
{context}

Based ONLY on these products above, provide a helpful response. If the products don't match what the customer asked for, explain what we found instead.</s>
<|assistant|>"""

        try:
            output = self.pipe(prompt, return_full_text=False)[0]["generated_text"]
            response = output.strip()

            # Validate response doesn't contain hallucinated products
            # If response mentions products not in our results, fall back to simple response
            top_product = products[0].get("product_name", "").lower()
            if len(response) > 500 or (
                "fitbit" in response.lower() and "fitbit" not in top_product
            ):
                return self._simple_response(query, products, query_type)

            return response
        except Exception:
            return self._simple_response(query, products, query_type)

    def _simple_response(self, query, products, query_type):
        """Fallback simple response - guaranteed no hallucination"""
        if not products:
            return "No products found matching your query."

        response = f"Based on your search for '{query}', here are the best matches from our catalog:\n\n"

        for i, p in enumerate(products[:3], 1):
            name = p.get("product_name", "Unknown")
            brand = p.get("brand", "")
            price = p.get("price", "N/A")
            similarity = p.get("similarity", 0)

            response += f"**{i}. {name}**\n"
            if is_valid_str(brand):
                response += f"   Brand: {brand}\n"
            response += f"   Price: {price}\n"
            response += f"   Match: {similarity:.0%}\n\n"

        desc = products[0].get("description", "")
        if is_valid_str(desc) and len(desc) > 20:
            desc = desc.replace(
                "Make sure this fits by entering your model number.", ""
            ).strip()
            if desc:
                response += f"**Top Product Details:** {desc[:200]}...\n"

        return response


#############################################
# INIT LLM
#############################################

try:
    response_generator = LLMResponseGenerator(Config)
except Exception as e:
    print(f"⚠ LLM loading failed: {e}")
    print("Using simple response generator...")

    class SimpleResponseGenerator:
        def generate(self, query, products, query_type="text"):
            if not products:
                return "No products found."

            response = f"**Search Results for:** {query}\n\n"
            for i, p in enumerate(products[:5], 1):
                response += f"**{i}. {p.get('product_name', 'N/A')}**\n"
                if p.get("brand"):
                    response += f"   Brand: {p['brand']}\n"
                response += f"   Price: {p.get('price', 'N/A')}\n"
                response += f"   Match: {p.get('similarity', 0):.0%}\n\n"
            return response

    response_generator = SimpleResponseGenerator()


#############################################
# CHATBOT CLASS
#############################################


class MultimodalRAGChatbot:
    def __init__(self, embedder, vector_store, response_gen, df):
        self.embedder = embedder
        self.vector_store = vector_store
        self.response_gen = response_gen
        self.df = df
        print("🤖 Multimodal RAG Chatbot ready!")

    def query_text(self, query, top_k=5):
        results = self.vector_store.search_by_text(query, top_k)
        response = self.response_gen.generate(query, results, "text")
        return {"query": query, "type": "text", "products": results, "response": response}

    def query_image(self, image, text=None, top_k=5):
        if isinstance(image, str):
            if image.startswith("http"):
                image = Image.open(BytesIO(requests.get(image).content))
            else:
                image = Image.open(image)

        if text:
            results = self.vector_store.hybrid_search(text, image, top_k)
        else:
            results = self.vector_store.search_by_image(image, top_k)

        response = self.response_gen.generate(text or "Image search", results, "image")
        return {
            "query": text or "Image search",
            "type": "image",
            "products": results,
            "response": response,
        }

    def display(self, result):
        print(f"\n{'='*60}")
        print(f"Query: {result['query']}")
        print("=" * 60)
        print("\nRetrieved Products:")
        for i, p in enumerate(result["products"][:5], 1):
            brand = p.get("brand", "N/A") if is_valid_str(p.get("brand")) else "N/A"
            print(f"  {i}. {p.get('product_name', '')[:50]}")
            print(
                f"     Brand: {brand} | Price: {p.get('price', 'N/A')} | Match: {p.get('similarity', 0):.0%}"
            )
        print(f"\n{'-'*60}")
        print("LLM Response:")
        print(result["response"])
        print("=" * 60)


chatbot = MultimodalRAGChatbot(
    clip_embedder, vector_store, response_generator, processed_df
)


#############################################
# TEST WITH RELEVANT QUERIES
#############################################

print("\n" + "=" * 60)
print("TESTING CHATBOT WITH DATASET-RELEVANT QUERIES")
print("=" * 60)

# Test queries that match the actual dataset content
test_queries = [
    "Funko Pop collectible figures",
    "board games for family night",
    "educational toys for children",
    "action figures and playsets",
    "outdoor sports and recreation",
]

for q in test_queries:
    result = chatbot.query_text(q, 3)
    chatbot.display(result)
    print("\n")


#############################################
# EVALUATOR
#############################################


class Evaluator:
    def __init__(self, vector_store, df):
        self.vs = vector_store
        self.df = df

    def recall_at_k(self, retrieved, relevant, k):
        if not relevant:
            return 0
        return len(set(retrieved[:k]) & set(relevant)) / len(relevant)

    def mrr(self, retrieved, relevant):
        for i, r in enumerate(retrieved, 1):
            if r in relevant:
                return 1 / i
        return 0

    def precision_at_k(self, retrieved, relevant, k):
        if k == 0:
            return 0
        return len(set(retrieved[:k]) & set(relevant)) / k

    def ndcg_at_k(self, retrieved, relevant, k):
        """Normalized Discounted Cumulative Gain"""
        dcg = 0
        for i, r in enumerate(retrieved[:k], 1):
            if r in relevant:
                dcg += 1 / np.log2(i + 1)

        idcg = sum(1 / np.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
        return dcg / idcg if idcg > 0 else 0

    def evaluate_single(self, query, relevant_ids):
        results = self.vs.search_by_text(query, 10)
        retrieved = [r["product_id"] for r in results]

        return {
            "R@1": self.recall_at_k(retrieved, relevant_ids, 1),
            "R@5": self.recall_at_k(retrieved, relevant_ids, 5),
            "R@10": self.recall_at_k(retrieved, relevant_ids, 10),
            "P@1": self.precision_at_k(retrieved, relevant_ids, 1),
            "P@5": self.precision_at_k(retrieved, relevant_ids, 5),
            "MRR": self.mrr(retrieved, relevant_ids),
            "NDCG@10": self.ndcg_at_k(retrieved, relevant_ids, 10),
        }

    def run_evaluation(self, n_samples=100):
        sample = self.df.sample(min(n_samples, len(self.df)), random_state=42)

        results = []
        for _, row in sample.iterrows():
            product_name = str(row.get("product_name", ""))
            if len(product_name) > 10:
                query = product_name[:50]
                relevant_id = str(row.get("product_id", row.get("idx", "")))
                metrics = self.evaluate_single(query, [relevant_id])
                results.append(metrics)

        return pd.DataFrame(results)


evaluator = Evaluator(vector_store, processed_df)


#############################################
# RUN EVALUATION
#############################################

print("\n" + "=" * 50)
print("RETRIEVAL EVALUATION")
print("=" * 50)

eval_df = evaluator.run_evaluation(100)

print("\nMetrics (averaged over 100 queries):")
print("-" * 40)
for metric in ["R@1", "R@5", "R@10", "P@1", "MRR", "NDCG@10"]:
    print(f"  {metric}: {eval_df[metric].mean():.4f}")


#############################################
# PLOT METRICS
#############################################

# Uncomment for plots
# fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# # Recall metrics
# metrics_recall = ["R@1", "R@5", "R@10"]
# values_recall = [eval_df[m].mean() for m in metrics_recall]
# bars1 = axes[0].bar(metrics_recall, values_recall, color=["#2ecc71", "#3498db", "#9b59b6"])
# axes[0].set_ylim(0, 1)
# axes[0].set_title("Recall at K", fontsize=14, fontweight="bold")
# axes[0].set_ylabel("Score")
# for bar, val in zip(bars1, values_recall):
#     axes[0].text(
#         bar.get_x() + bar.get_width() / 2,
#         bar.get_height() + 0.02,
#         f"{val:.2f}",
#         ha="center",
#         fontsize=11,
#     )
# # All metrics
# metrics_all = ["R@1", "R@5", "R@10", "MRR", "NDCG@10"]
# values_all = [eval_df[m].mean() for m in metrics_all]
# bars2 = axes[1].bar(
#     metrics_all, values_all, color=["#2ecc71", "#3498db", "#9b59b6", "#e74c3c", "#f39c12"]
# )
# axes[1].set_ylim(0, 1)
# axes[1].set_title("All Retrieval Metrics", fontsize=14, fontweight="bold")
# axes[1].set_ylabel("Score")
# for bar, val in zip(bars2, values_all):
#     axes[1].text(
#         bar.get_x() + bar.get_width() / 2,
#         bar.get_height() + 0.02,
#         f"{val:.2f}",
#         ha="center",
#         fontsize=11,
#     )

# plt.tight_layout()
# plt.savefig("metrics.png", dpi=150, bbox_inches="tight")
# plt.show()

# print("\n✓ Metrics plot saved to metrics.png")


#############################################
# GRADIO INTERFACE
#############################################

import gradio as gr


def search_products(text_query, image):
    if image is not None:
        result = chatbot.query_image(image, text=text_query if text_query else None)
    elif text_query:
        result = chatbot.query_text(text_query)
    else:
        return "Please enter a search query or upload an image."

    output = f"## 🔍 Query: {result['query']}\n\n"
    output += "### Retrieved Products:\n\n"

    for i, p in enumerate(result["products"][:5], 1):
        brand = p.get("brand", "N/A") if is_valid_str(p.get("brand")) else "N/A"
        output += f"**{i}. {p.get('product_name', '')[:60]}**\n"
        output += f"   - Brand: {brand}\n"
        output += f"   - Price: {p.get('price', 'N/A')}\n"
        output += f"   - Match: {p.get('similarity', 0):.0%}\n\n"

    output += "---\n\n### 🤖 Assistant Response:\n\n"
    output += result["response"]

    return output


# Create interface with dataset-appropriate examples
demo = gr.Interface(
    fn=search_products,
    inputs=[
        gr.Textbox(label="Text Query", placeholder="e.g., Funko Pop collectible figures"),
        gr.Image(label="Upload Product Image (optional)", type="pil"),
    ],
    outputs=gr.Markdown(label="Results"),
    title="🛒 Multimodal E-commerce RAG Chatbot",
    description="Search for products using natural language or upload an image. This system uses CLIP embeddings and RAG for intelligent product retrieval.",
    examples=[
        ["Funko Pop collectible figures", None],
        ["board games for family", None],
        ["educational toys for kids", None],
        ["action figures and playsets", None],
        ["outdoor sports equipment", None],
    ],
    theme=gr.themes.Soft(),
)


#############################################
# LAUNCH GRADIO
#############################################

demo.launch(share=True)

#############################################
# SAVE RESULTS AND SUMMARY
#############################################

# Save evaluation results
eval_df.to_csv("evaluation_results.csv", index=False)

# Print final summary
print("\n" + "=" * 60)
print("PROJECT SUMMARY")
print("=" * 60)
print(f"\n📊 Dataset Statistics:")
print(f"   - Total products indexed: {vector_store.collection.count():,}")
print(f"   - Embedding dimension: {Config.EMBEDDING_DIM}")

print(f"\n🔧 Models Used:")
print(f"   - Vision-Language: {Config.CLIP_MODEL}")
print(f"   - LLM: {Config.LLM_MODEL}")
print(f"   - Vector DB: ChromaDB")

print(f"\n📈 Evaluation Results:")
for metric in ["R@1", "R@5", "R@10", "MRR", "NDCG@10"]:
    print(f"   - {metric}: {eval_df[metric].mean():.4f}")

print(f"\n✅ Outputs:")
print(f"   - Metrics plot: /content/metrics.png")
print(f"   - Evaluation CSV: /content/evaluation_results.csv")
print(f"   - Streamlit app: /content/streamlit_app.py")
print(f"   - Gradio interface: Running with public URL")
print("=" * 60)