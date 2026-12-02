def token_occlusion_scores(text: str, score_function, target_label: str):
    """Return deletion-based word scores. This is a sensitivity test, not causal proof."""
    words=text.split()
    baseline=float(score_function(text, target_label))
    results=[]
    for i,word in enumerate(words):
        modified=" ".join(words[:i]+words[i+1:])
        changed=float(score_function(modified, target_label)) if modified.strip() else 0.0
        results.append({"token":word,"score_drop":baseline-changed})
    return sorted(results,key=lambda x:abs(x["score_drop"]),reverse=True)
