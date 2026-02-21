# ollama pull embeddinggemma
# ollama pull llama3.2
# ollama pull nomic-embed-text

We’ve all been there: building RAG on "vibes." 🤝

You tweak a prompt, it looks good on a few test queries, and you feel ready to ship. But "feeling" isn't a technical specification. We’ve all seen what happens next: production hits, the edge cases roll in, and the hallucinations start.

I see the same debates every day:
"Is GraphRAG the answer?"
"Should we just use a bigger context window?"
"Is Hybrid Search enough?"

The truth is, without benchmarking, we’re all just making educated guesses. And in AI, guessing can get expensive quickly. I realized I was doing the same thing, so I decided to move from "vibe-checks" to actual metrics.

To prove this to myself, I built a local testing lab to compare a standard AI search against an advanced "Reranking" system (ColBERT).

I gave them both a complex "Multi-Hop" question—the kind of scenario where the AI has to connect two separate facts to find the truth.

The results were a wake-up call:
❌ Standard Search: Found the "Who" but struggled with the "Why." It was verbose and hesitant.
✅ Advanced Reranking: Connected the dots instantly. It found the "How" and the "Why," delivering a confident answer in just 0.22s. ⚡

It’s time to move beyond guessing. We can't prompt-engineer our way out of a retrieval problem. If our search is shallow, our LLM will be "confident but wrong."

I’ve documented my experiment, the metrics, and the Python code so you can run this same lab on your own data.

Let's start building with data, not just intuition.
Read the full breakdown here: