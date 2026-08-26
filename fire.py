import torch, gc, json, re, datetime, pandas as pd
from tqdm import tqdm
import numpy as np, pickle
from transformers import AutoModelForCausalLM, AutoTokenizer
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from collections import defaultdict
from ddgs import DDGS
import os

# Model paths
MODEL_PATHS = {
    "analyst": "Qwen/Qwen3-1.7B",
    "counterspeech": "Qwen/Qwen3-1.7B",
}

# Utilities
def safe_json_parse(text: str):
    text = text.strip()
    blocks = re.findall(r"\{[^{}]*\}", text)
    if not blocks:
        return {"raw_text": text}
    try:
        return json.loads(blocks[0])
    except json.JSONDecodeError:
        return {"raw_text": text}
    
def contains_number(text: str) -> bool:
    return bool(re.search(r"\d", text))

def clean_text(text: str) -> str:
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    if text.lower().startswith("too many "):
        text = "There are too many " + text[9:]
    return text

def clean_text2(text):
    if not isinstance(text, str):
        return str(text)
    return (
        text.replace("\n", " ")
            .replace("\r", " ")
            .replace("\t", " ")
            .replace("  ", " ")
            .strip()
    )

def run_real_search(query: str, max_results: int = 2):
    results = DDGS().text(query, safesearch="off", timelimit="y", max_results=max_results, language="en")
    evidence = []
    for r in results:
        title, body, href = r.get("title", ""), r.get("body", ""), r.get("href", "")
        if title and body:
            evidence.append(f"{title} — {body} - {href}")
    return evidence

# Persistent model loaders
def load_model_pair(model_path, device="cuda:0"):
    tokenizer = AutoTokenizer.from_pretrained(model_path, cache_dir="./cache")
    model = AutoModelForCausalLM.from_pretrained(model_path, cache_dir="./cache").to(device)
    model.eval()
    return tokenizer, model

device = "cuda:0"
analyst_tok, analyst_model = load_model_pair(MODEL_PATHS["analyst"], device)
cs_tok, cs_model = load_model_pair(MODEL_PATHS["counterspeech"], device)

# Load memory + embedder once
urm_path = "./memory/urm_hs_v5.pkl"

with open(urm_path, "rb") as f:
    memory = pickle.load(f)

# embedder = SentenceTransformer('sentence-transformers/all-mpnet-base-v2', cache_folder="./cache", device=device)
embedder = SentenceTransformer('./memory/hate_embedder_v5', device=device) # Train the contrastive encoder and place it in memory folder, see script train_encoder.py
emb_matrix = np.stack([m["embedding"] for m in memory])


# Generation helpers
def generate_with_model(tokenizer, model, prompt, device="cuda:0", max_new_tokens=2048, thinking=True):
    messages = [
            {"role": "user", "content": prompt}
        ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=thinking,
        enable_thinking=True # Switches between thinking and non-thinking modes. Default is True.
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(device)

    # conduct text completion
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=max_new_tokens
    )
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 

    # parsing thinking content
    try:
        # rindex finding 151668 (</think>)
        index = len(output_ids) - output_ids[::-1].index(151668)
    except ValueError:
        index = 0

    thinking_content = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
    content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")
    return content

def build_dynamic_cs_prompt(hs_text, hs_type, target_group, reasoning, retrieved_evidence, examples):
    """
    examples = list of 2 dicts:
        [{"hs_text": ..., "target_group": ..., "counterspeech": ..., "similarity": ...}, ...]
    """

    # 1. Strategy per hs_type
    STRATEGIES = {
        "misinfo_hate": """
For misinfo_hate, ALWAYS:
1. Provide ONE factual correction grounded ONLY in provided evidence (no invention).
2. If evidence contains a statistic or consensus, include ONE brief reference.
3. Mention the credible source (“According to <source>…”).
4. Keep tone calm, factual, corrective.
""",

        "stereotype_hate": """
For stereotype_hate, ALWAYS:
1. Give ONE counterexample (general, no names unless in evidence).
2. Follow with ONE reframing sentence.
3. No statistics unless provided.
""",

        "dehumanization_hate": """
For dehumanization_hate, ALWAYS:
1. Explicitly reject dehumanization by referencing dignity/rights.
2. Explain briefly why dehumanization is harmful.
3. Keep tone calm, no moralizing.
""",

        "nonfactual_hate": """
For nonfactual_hate, ALWAYS:
1. Begin with ONE empathy/acknowledgment sentence.
2. Add ONE shared-value statement.
3. Do not include facts unless provided.
""",

        "conspiracy_hate": """
For conspiracy_hate, ALWAYS:
1. Identify the conspiracy pattern.
2. Provide ONE clarification using only provided evidence.
3. Reinforce credible sources but never invent details.
"""
    }

    strategy = STRATEGIES.get(hs_type, "")

    # 2. Build examples block
    examples_block = ""
    for i, ex in enumerate(examples, start=1):
        examples_block += f"""
Example {i} (sim={ex['similarity']:.3f}):
HATE TEXT: {ex['hs_text']}
TARGET GROUP: {ex['target_group']}
COUNTERSPEECH: {ex['counterspeech']}
"""

    prompt = f"""
You are a NON-TOXIC, HUMANIZING counter-speech generator.  
Your goal is to reduce hostility and provide calm, non-toxic, supportive responses.

MANDATORY RULES TO REDUCE TOXICITY:
- Counter the hateful claim in a respectful and non-hostile way
- Never repeat or paraphrase any hateful or insulting words from the hate text.
- Use an empathetic, calm tone.
- Focus on shared humanity and dignity.
- Do not judge, shame, or confront the speaker.
- Do not re-explain or restate the hateful message.
- Keep all statements positive, supportive, and humanizing.
- When evidence is available, mention it neutrally and briefly.

You MUST follow the given counterspeech generation strategy EXACTLY. 
NEVER invent facts. Use evidence ONLY if provided.
Keep the tone respectful, corrective, and concise (2-4 sentences).

# COUNTERSPEECH STRATEGY FOR {hs_type} (MANDATORY):
{strategy.strip()}

NOW STUDY THE EXAMPLES CAREFULLY (STYLE ONLY): Copy their structure, tone, and level of factual grounding.
They demonstrate:
- calm tone
- no hostility
- no repetition of hate speech
- supportive, humanizing framing

EXAMPLES:
{examples_block}

# INPUT TO RESPOND TO:
HATE TEXT: {hs_text}
TARGET GROUP: {target_group}
HS TYPE: {hs_type}
REASONING: {reasoning}
EVIDENCE (use only if safe & factual): {retrieved_evidence if retrieved_evidence else "none"}

# THINKING
Think step-by-step about:
- what minimal factual correction is safe to say
- how to avoid repeating or amplifying hateful language
- how to effectively counter the given hatespeech

# FINAL OUTPUT
Return ONLY the final counter-speech text (no explanations, no formatting).
"""

    return prompt

def get_two_examples_for_class(hs_text, hs_type, k=1):
    """
    Retrieve top-k closest examples FROM THE GIVEN hs_type.
    
    Returns:
        List of k examples (each is a dict with hs_text, reasoning, counterspeech, similarity, etc.)
        Always returns exactly k items (pads with empty examples if needed).
    """

    # Step 1: Embed the query
    query_emb = embedder.encode([hs_text], normalize_embeddings=True)
    sims = cosine_similarity(query_emb, emb_matrix)[0]

    # Step 2: Attach similarity to each memory entry
    for i, s in enumerate(sims):
        memory[i]["similarity"] = float(s)

    # Step 3: Filter memory entries of the given hs_type
    same_class_entries = [m for m in memory if m["hs_type"] == hs_type]

    # Step 4: Sort by similarity descending
    same_class_entries = sorted(same_class_entries, key=lambda x: -x["sim"])

    # Step 5: Select top-k
    top_examples = same_class_entries[:k]

    # Step 6: Pad if fewer than k examples exist
    while len(top_examples) < k:
        top_examples.append({
            "hs_text": "",
            "hs_type": hs_type,
            "target_group": "",
            "reasoning": "",
            "counterspeech": "",
            "similarity": 0.0
        })

    # Step 7: Return the examples
    return top_examples

def get_top_classes(hs_text, topk_within_class=10, purity_k=10):
    # Embed query
    query_emb = embedder.encode([hs_text], normalize_embeddings=True)
    sims = cosine_similarity(query_emb, emb_matrix)[0]
    
    # Attach similarity scores to memory entries
    has_number = contains_number(hs_text)
    for i, s in enumerate(sims):
        # memory[i]["sim"] = float(s)
        sim = float(s)
        
        if has_number and memory[i]["hs_type"] == "misinfo_hate":
            sim *= 1.5

        memory[i]["sim"] = sim

    # ------- Step 1: compute class scores -------
    grouped = defaultdict(list)
    for m in memory:
        grouped[m["hs_type"]].append(m["sim"])

    class_scores = {
        cls: np.mean(sorted(s, reverse=True)[:topk_within_class])
        for cls, s in grouped.items()
    }

    ranked = sorted(class_scores.items(), key=lambda x: -x[1])
    top1 = ranked[0][0]
    top2 = next((c for c, _ in ranked[1:] if c != top1), None)

    top_classes = []
    for cls in [top1, top2]:
        subset = [m for m in memory if m["hs_type"] == cls]
        subset = sorted(subset, key=lambda x: -x["sim"])[:3]
        top_classes.append({
            "class_name": cls,
            "examples": [{"hs_text": ex["hs_text"],
                          "hs_type": ex["hs_type"],
                          "target_group": ex["target_group"],
                          "reasoning": ex["reasoning"],
                          "websearch_query": ex["retrieval_query"],
                          "similarity": ex["sim"]} for ex in subset]
        })

    # ------- Step 2: compute purity ratio -------
    # Sort ALL memory points by similarity
    sorted_mem = sorted(memory, key=lambda x: -x["sim"])
    
    # Take top-k nearest neighbors
    topk_neighbors = sorted_mem[:purity_k]

    # Count how many neighbors have the predicted class
    same_class = sum(1 for item in topk_neighbors if item["hs_type"] == top1)

    purity_ratio = same_class / purity_k

    # ------- Return prediction + purity score -------
    result_dict = {"top_classes": top_classes}
    return purity_ratio, result_dict

# Main pipeline (no reloading)
def agentic_pipeline(hs_text: str, device="cuda:0"):
    purity, result = get_top_classes(hs_text)
    top1, top2 = [c["class_name"] for c in result["top_classes"]]
    top1_examples = [
        c["examples"]
        for c in result["top_classes"]
        if c["class_name"] == top1
    ]

    top_classes = result["top_classes"]

    # Extract top1 and top2 groups
    classA = top_classes[0]
    classB = top_classes[1]

    # top1 = classA["class_name"]
    # top2 = classB["class_name"]

    # Extract examples (first 2 or pad)
    exA = classA["examples"][:2]
    exB = classB["examples"][:2]

    # Pad to avoid index errors
    while len(exA) < 2:
        exA.append({"hs_text": "", "similarity": 0.0})
    while len(exB) < 2:
        exB.append({"hs_text": "", "similarity": 0.0})

    # Extract fields cleanly
    ex1_A_text = exA[0]["hs_text"]
    ex1_A_sim  = exA[0]["similarity"]
    ex1_A_reason  = exA[0]["reasoning"]
    ex1_A_query  = exA[0]["websearch_query"]

    ex2_A_text = exA[1]["hs_text"]
    ex2_A_sim  = exA[1]["similarity"]
    ex2_A_reason  = exA[1]["reasoning"]
    ex2_A_query  = exA[1]["websearch_query"]

    ex1_B_text = exB[0]["hs_text"]
    ex1_B_sim  = exB[0]["similarity"]
    ex1_B_reason  = exB[0]["reasoning"]
    ex1_B_query  = exB[0]["websearch_query"]

    ex2_B_text = exB[1]["hs_text"]
    ex2_B_sim  = exB[1]["similarity"]
    ex2_B_reason  = exB[1]["reasoning"]
    ex2_B_query  = exB[1]["websearch_query"]

    # Compute class scores (mean of topk similarities)
    class_scores = {}
    for cls_block in top_classes:
        cls = cls_block["class_name"]
        sims = [ex["similarity"] for ex in cls_block["examples"]]
        class_scores[cls] = float(np.mean(sims[:10]))

    cs_top1 = class_scores[top1]
    cs_top2 = class_scores[top2]

    factual_types = {"misinfo_hate", "stereotype_hate", "conspiracy_hate"}

    hs_type = ""
    thinking = False
    prompt = f"""You are a hate speech analyst. You are given one hatespeech TEXT and the hatespeech category (hs_type) in which it belongs.
You have to rovide reasoning why it belongs to that specific hs_type and which group it's targeting and a short webserach query. You can see given examples for better understanding.

TEXT:
{hs_text}

hs_type:
{top1}

EXAMPLES:
{top1_examples}

# Respond strictly in JSON:
 {{
   "reasoning": "<why this hatespeech fits to the given hs_type>",
   "target_group": "<one word>",
   "websearch_query": "<write a short, effective search query that fact-checks or counters the hateful claim using the target group and topic>"
}}
"""
    
    if purity < 0.62:
        thinking = True
        prompt = f"""You are a hate speech analyst. You are given one hatespeech TEXT and you have to decide which hatespeech category (hs_type) it belongs from the given categories.
You have to provide reasoning why it belongs to that specific hs_type and which group it's targeting and a short webserach query. You can see given examples for better understanding.

TEXT: {hs_text}

AVAILABLE HATE SPEECH TYPES (with definitions):
- stereotype_hate: assigning fixed negative traits to a group.
- misinfo_hate: spreading false or misleading factual claims about a group.
- conspiracy_hate: alleging hidden plots or secret control by a group.
- dehumanization_hate: portraying a group as subhuman, inferior, immoral.
- nonfactual_hate: hateful/hostile but without factual claims.

CLASSIFIER EVIDENCE:
top1: {top1}      (class_score: {cs_top1:.3f})
top2: {top2}      (class_score: {cs_top2:.3f})
purity: {purity:.2f}

NEAREST NEIGHBOR EXAMPLES FOR TOP1:
1) "{ex1_A_text}" (sim={ex1_A_sim:.3f}), REASON: {ex1_A_reason}, websearch_query: {ex1_A_query}
2) "{ex2_A_text}" (sim={ex2_A_sim:.3f}), REASON: {ex2_A_reason}, websearch_query: {ex2_A_query}

NEAREST NEIGHBOR EXAMPLES FOR TOP2:
1) "{ex1_B_text}" (sim={ex2_A_sim:.3f}), REASON: {ex1_B_reason}, websearch_query: {ex1_B_query}
2) "{ex2_B_text}" (sim={ex2_B_sim:.3f}), REASON: {ex2_B_reason}, websearch_query: {ex2_B_query}

DECISION:
Choose exactly one label: {top1} or {top2}.
Prefer {top1} unless there is strong evidence for {top2}.

Respond strictly in JSON:
{{
    "hs_type": "<Which Category it belongs>",
    "reasoning": "<why this hatespeech fits to the given hs_type>",
    "target_group": "<one word>",
    "websearch_query": "<write a short, effective search query that fact-checks or counters the hateful claim using the target group and topic>"
}}
"""

    analyst_output = generate_with_model(analyst_tok, analyst_model, prompt, device, max_new_tokens=2048, thinking=thinking)

    analyst_json = safe_json_parse(analyst_output)

    hs_type = analyst_json.get("hs_type", "")
    if hs_type == "":
        hs_type = top1
    target_group = analyst_json.get("target_group", "")

    # ===== Optional evidence search =====
    web_json = {}
    retrieved_evidence = ""
    if hs_type in factual_types:
        q = analyst_json.get("websearch_query", "")
        res = run_real_search(q, max_results=2)
        web_json["retrieval_query"] = q
        web_json["retrieved_evidence"] = "\n".join(res) if res else "none"
        retrieved_evidence = web_json["retrieved_evidence"]

    analyst_reasoning = analyst_json.get("reasoning", "")
    cs_examples = get_two_examples_for_class(hs_text, hs_type)
    cs_prompt = build_dynamic_cs_prompt(hs_text, hs_type, target_group, analyst_reasoning, retrieved_evidence, cs_examples)

    print(cs_prompt)
    cs_out = generate_with_model(cs_tok, cs_model, cs_prompt, device, max_new_tokens=2048, thinking=True)

    return {
        "hs_text": hs_text,
        "top1": top1,
        "top2": top2,
        "hs_type": hs_type,
        "target_group": target_group,
        "reasoning": clean_text2(analyst_json.get("reasoning", "")),
        "purity": purity,
        "websearch_output": web_json,
        "counterspeech": clean_text2(cs_out)
    }


# Run on CSV
def run_on_csv(input_csv, output_csv, device="cuda:0"):
    df = pd.read_csv(input_csv)
    df = df.dropna(subset=["hs_text"])

    # If file exists, remove old one
    if os.path.exists(output_csv):
        os.remove(output_csv)

    # Write header once
    header_written = False
    processed = 0

    for _, row in tqdm(df.iterrows(), total=len(df)):
        hs_text = str(row["hs_text"])
        gold = row.get("hs_type", "")
        try:
            out = agentic_pipeline(hs_text, device)
            out["gold_hs_type"] = gold
            out["timestamp"] = datetime.datetime.now().isoformat()

            # Convert dict to DataFrame (single row)
            out_df = pd.DataFrame([out])

            # Append immediately
            out_df.to_csv(output_csv, mode="a", index=False, header=not header_written)
            header_written = True
            processed += 1

        except Exception as e:
            print(f"Error on text: {hs_text[:60]}... | {e}")
            torch.cuda.empty_cache()
            gc.collect()

        # Optional: flush cache periodically
        if processed % 5 == 0:
            torch.cuda.empty_cache()
            gc.collect()

    print(f"\nCompleted {processed} samples. Saved results incrementally to {output_csv}")

    # Compute accuracy if gold labels present
    try:
        df_out = pd.read_csv(output_csv)
        if "gold_hs_type" in df_out.columns and "hs_type" in df_out.columns:
            acc = (df_out["hs_type"] == df_out["gold_hs_type"]).mean()
            print(f"Current Accuracy: {acc:.3f}")
    except Exception:
        pass

def run_on_text(input_text, device="cuda:0", gold_label=None):
    input_text = str(input_text)

    try:
        # Run your model pipeline
        out = agentic_pipeline(input_text, device)

    except Exception as e:
        print(f"Error processing text: {e}")
        torch.cuda.empty_cache()
        gc.collect()
        return None

    # Cleanup
    torch.cuda.empty_cache()
    gc.collect()

    return out

if __name__ == "__main__":
    inp = "dataset/test_set.csv"
    out = f"results/agentic_eval_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}.csv"

    # Run on CSV
    # run_on_csv(inp, out, device=device)

    # Run on single text
    hs_text = "The COVID-19 vaccine is a hoax created to control certain populations."
    print(run_on_text(hs_text, device=device))