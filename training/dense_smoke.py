"""Offline MLX checks with synthetic examples. No course labels are read."""
from src.dense import Reranker, Bert, PREFIX


def main():
    model = Reranker()
    query = "How many people live in Berlin?"
    passages = ["Berlin has a population of 3,520,031 registered inhabitants in an area of 891.82 square kilometers.",
                "Berlin is well known for its museums.", "This sandwich is delicious.", " "]
    scores = model.score(query, passages)
    print("MiniLM logits", scores, "tokens", model.last_tokens)
    assert scores[0] > max(scores[1:])
    assert model.last_tokens == sum(len(model.encoder.tokenizer.encode(query, p)) for p in passages)
    assert abs(scores[0] - model.score(query, passages[:1])[0]) < .1
    assert len(model.score("very long query " * 800, ["long passage " * 800])) == 1
    assert model.last_tokens == 512
    assert not model.score(query, []) and model.last_tokens == 0
    bge = Bert("bge")
    vectors = bge.encode([PREFIX + query] + passages)
    print("BGE cosine", vectors[1:] @ vectors[0])
    assert (vectors[1:] @ vectors[0]).argmax() == 0


if __name__ == "__main__":
    main()
