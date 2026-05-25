from src.indexing.hybrid_search import HybridRetriever

retriever = HybridRetriever(alpha=0.5)

# Hybrid search
results = await retriever.retrieve(
    query="How to deploy machine learning models?",
    top_k=10,
    user_permissions={"access_level": "internal"}
)

for result in results[:3]:
    print(f"\nScore: {result['final_score']:.3f}")
    print(f"  Vector: {result['vector_score']:.3f}")
    print(f"  Keyword: {result['keyword_score']:.3f}")
    print(f"  Content: {result['content'][:100]}...")

# Vector-only search
vector_results = await retriever.retrieve(
    query="machine learning deployment",
    top_k=5,
    strategy="vector_only"
)

# Keyword-only search
keyword_results = await retriever.retrieve(
    query="machine learning deployment",
    top_k=5,
    strategy="keyword_only"
)