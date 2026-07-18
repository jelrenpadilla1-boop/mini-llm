import os
import re
import time
import difflib
import torch
from model import MiniGPT

# =========================
# Device
# =========================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# =========================
# Load checkpoint
# =========================
checkpoint = torch.load("checkpoints/mini_llm.pt", map_location=device)

stoi = checkpoint["stoi"]
itos = checkpoint["itos"]
vocab_size = checkpoint["vocab_size"]
config = checkpoint["config"]

# =========================
# Encode / Decode
# =========================
def encode(s: str):
    return [stoi[c] for c in s if c in stoi]

def decode(tokens):
    return "".join([itos[i] for i in tokens])

# =========================
# Load model
# =========================
model = MiniGPT(
    vocab_size=vocab_size,
    n_embd=config["n_embd"],
    block_size=config["block_size"],
    n_head=config["n_head"],
    n_layer=config["n_layer"],
    dropout=config["dropout"],
).to(device)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# =========================
# Settings
# =========================
MAX_NEW_TOKENS = 700  # Allow longer multi-line/code responses
TEMPERATURE = 0.4  # Lower temperature gives more stable CPU-trained output
MAX_HISTORY_CHARS = 1000
TYPE_DELAY = 0.015  # mas mababa = mas mabilis mag-type

# =========================
# FAQ knowledge base
# =========================
# Instead of asking the tiny GPT to freely generate an answer (it was
# never trained on "Question:/Answer:" style text, so it just keeps
# generating whatever LABEL: ... END section comes next in train.txt),
# we parse train.txt directly and match the question to ONE exact
# paragraph. This is instant, always on-topic, and needs no retraining.
KB_PATH = "data/train.txt"

def load_knowledge_base(path):
    """
    Parses train.txt into individual labeled facts.
    A "fact" is any paragraph (text between blank lines) whose first
    line looks like "LABEL: rest of the sentence". Paragraphs without
    a colon in the first line (plain narrative lines, or the repeated
    second paragraph in the GOAL section) are skipped, since they
    aren't a direct answer to a specific question.
    """
    facts = []
    if not os.path.exists(path):
        print(f"Warning: knowledge base file not found at '{path}'.")
        return facts

    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()

    paragraphs = re.split(r"\n\s*\n", raw)

    for para in paragraphs:
        para = para.strip()
        if not para or para == "END":
            continue

        first_line = para.splitlines()[0]
        if ":" not in first_line:
            continue

        label = first_line.split(":", 1)[0].strip().lower()
        facts.append({"label": label, "text": para})

    return facts

KNOWLEDGE_BASE = load_knowledge_base(KB_PATH)

# Order matters: more specific keywords are checked first so, e.g.,
# "what is the vision of tmc" matches "vision" before it can fall
# through to the generic "tmc" rule at the bottom.
FAQ_RULES = [
    (["vision"], "vision of tmc"),
    (["mission"], "mission of tmc"),
    (["philosophy"], "philosophy"),
    (["slogan", "motto"], "slogan"),
    (["goal"], "goal"),
    (["who made you", "who created you", "who developed you",
      "your creator", "your developer", "creator", "developer"], "creator"),
    (["your master", "who is your master", "master"], "master"),
    (["who are you", "what are you", "introduce yourself"], "who are you"),
    (["stand for", "full form", "what is tmc", "what's tmc"], "tmc"),
]

# Friendly display names used when suggesting the closest topic.
LABEL_DISPLAY_NAMES = {
    "tmc": "what TMC stands for",
    "who are you": "who I am / what I do",
    "vision of tmc": "TMC's vision",
    "mission of tmc": "TMC's mission",
    "goal": "TMC's goal",
    "philosophy": "TMC's philosophy",
    "slogan": "TMC's slogan",
    "creator": "who created me",
    "master": "who my creator is",
}

SUGGESTION_THRESHOLD = 0.45  # below this, we admit we don't know
CONFIRM_WORDS = {"yes", "yep", "yeah", "yup", "sure", "correct", "right",
                  "oo", "opo", "sige"}

# Tracks the last suggested topic label, so a follow-up "yes" can
# resolve to the right answer. Reset on /clear and after every answer.
_pending_suggestion_label = None


def normalize(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def word_matches(word: str, keyword_word: str, threshold: float = 0.78) -> bool:
    """
    Exact match for short words (avoids false positives on 2-3 letter
    words like 'who'/'you'), fuzzy ratio match for longer words so
    typos like 'visoin' -> 'vision' or 'creater' -> 'creator' still hit.
    """
    if len(keyword_word) <= 3:
        return word == keyword_word
    return difflib.SequenceMatcher(None, word, keyword_word).ratio() >= threshold


def fuzzy_contains(question_words, keyword: str) -> bool:
    """
    True if every word in `keyword` has a fuzzy match somewhere in
    question_words, regardless of order (so "who developer you" or
    "ur creater" still match "who created you"/"creator").
    """
    keyword_words = keyword.split()
    for kw_word in keyword_words:
        if not any(word_matches(qw, kw_word) for qw in question_words):
            return False
    return True


def find_faq_answer(question: str):
    """
    Returns the exact matching KB paragraph for a question, or None if
    nothing matches. Checked before any suggestion/fallback logic.

    Tries an exact substring match first (fast, no false positives for
    correctly-spelled input). Only falls back to fuzzy word matching if
    that fails, so misspelled/badly-worded questions like "wat is ur
    visoin" or "who is ur creater" still resolve correctly.
    """
    q_exact = question.lower()

    # Fast path: exact substring match (original behavior)
    for keywords, label in FAQ_RULES:
        if any(kw in q_exact for kw in keywords):
            for fact in KNOWLEDGE_BASE:
                if fact["label"] == label:
                    return fact["text"]

    # Fallback: fuzzy, typo/grammar-tolerant match
    q_words = normalize(question).split()
    if not q_words:
        return None

    for keywords, label in FAQ_RULES:
        for kw in keywords:
            if fuzzy_contains(q_words, kw):
                for fact in KNOWLEDGE_BASE:
                    if fact["label"] == label:
                        return fact["text"]

    return None


def get_fact_by_label(label: str):
    for fact in KNOWLEDGE_BASE:
        if fact["label"] == label:
            return fact["text"]
    return None


def keyword_score(question_words, keyword: str) -> float:
    """
    Average, over each word in `keyword`, of that word's best fuzzy
    similarity to any word in the question. 1.0 = perfect match,
    0.0 = nothing close. Unlike fuzzy_contains (all-or-nothing), this
    gives a continuous score so we can rank labels by closeness.
    """
    keyword_words = keyword.split()
    if not keyword_words:
        return 0.0

    total = 0.0
    for kw_word in keyword_words:
        best = 0.0
        for qw in question_words:
            ratio = difflib.SequenceMatcher(None, qw, kw_word).ratio()
            if ratio > best:
                best = ratio
        total += best

    return total / len(keyword_words)


def find_closest_faq_label(question: str):
    """Returns (label, score) for the best-matching FAQ topic, even a weak one."""
    q_words = normalize(question).split()
    if not q_words:
        return None, 0.0

    best_label = None
    best_score = 0.0

    for keywords, label in FAQ_RULES:
        for kw in keywords:
            score = keyword_score(q_words, kw)
            if score > best_score:
                best_score = score
                best_label = label

    return best_label, best_score


# =========================
# Helpers
# =========================
def clean_text(text: str) -> str:
    text = text.replace("\r", "").strip()
    return text if text else "..."

def type_out(text: str, delay: float = TYPE_DELAY):
    """
    Simulated streaming / typing effect.
    """
    for ch in text:
        print(ch, end="", flush=True)
        time.sleep(delay)
    print()

def save_chat_log(chat_history: str, filename: str = "chat_log.txt"):
    with open(filename, "w", encoding="utf-8") as f:
        f.write(chat_history)

def build_model_prompt(prompt: str) -> str:
    """
    Match the training-data style so the model gets a familiar prefix.
    NOTE: this is only used by the optional /freeform command below.
    train.txt has no literal "Question:" / "Answer:" examples in it, so
    the model was never actually trained on this exact format - treat
    freeform answers as best-effort, not guaranteed clean.
    """
    lowered = prompt.lower()
    known_prefixes = (
        "topic:",
        "question:",
        "answer:",
        "problem:",
        "explanation:",
        "solution:",
        "analysis:",
        "concept:",
    )
    question_starters = ("what ", "why ", "how ", "when ", "where ", "who ", "which ")

    if lowered.startswith(known_prefixes):
        return prompt

    if prompt.endswith("?") or lowered.startswith(question_starters):
        return f"Question: {prompt}\nAnswer:"

    return f"Topic: {prompt}\n"


def generate_freeform(prompt: str) -> str:
    """
    Raw GPT generation, bypassing the FAQ layer entirely. Only reachable
    via the explicit /freeform command, since the model was never
    trained on Question/Answer formatted text and its output is
    unreliable for direct QA.
    """
    full_prompt = build_model_prompt(prompt)

    encoded = encode(full_prompt)
    if not encoded:
        return "I cannot understand this prompt because the characters were not in the training data."

    context = torch.tensor([encoded], dtype=torch.long, device=device)

    with torch.no_grad():
        generated = model.generate(
            context,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE
        )[0].tolist()

    full_output = decode(generated)

    # Remove prompt context from the generated sequence.
    answer_marker = "Answer:"
    answer_pos = full_output.find(answer_marker)
    if answer_pos != -1:
        reply = full_output[answer_pos + len(answer_marker):].strip()
    else:
        reply = full_output.strip()

    # Stop the answer at the first known training-entry boundary.
    stop_markers = ["\nEND", "\nTopic:", "\nQuestion:", "\nAnswer:", "\nUser:", "\nAgent:"]
    for marker in stop_markers:
        marker_pos = reply.find(marker)
        if marker_pos != -1:
            reply = reply[:marker_pos].strip()
            break

    # Limit very long output without destroying normal code formatting.
    if len(reply) > 1200:
        reply = reply[:1200].rstrip() + "..."

    return clean_text(reply)


def generate_response(prompt: str, history: str = "") -> str:
    """
    Answers using the FAQ knowledge base (exact match, then fuzzy match).
    If nothing matches confidently, suggests the closest topic instead of
    generating from the GPT model (which was never trained on Q/A format
    and gives unreliable output). Use /freeform to force raw GPT output.
    """
    global _pending_suggestion_label

    # 1. If the user is confirming a previously suggested topic, answer it.
    if _pending_suggestion_label is not None and normalize(prompt) in CONFIRM_WORDS:
        label = _pending_suggestion_label
        _pending_suggestion_label = None
        answer = get_fact_by_label(label)
        if answer:
            return clean_text(answer)

    # 2. Exact / fuzzy FAQ match.
    faq_answer = find_faq_answer(prompt)
    if faq_answer is not None:
        _pending_suggestion_label = None
        return clean_text(faq_answer)

    # 3. No confident match: suggest the closest topic instead of using GPT.
    label, score = find_closest_faq_label(prompt)

    if label is not None and score >= SUGGESTION_THRESHOLD:
        _pending_suggestion_label = label
        topic = LABEL_DISPLAY_NAMES.get(label, label)
        return (
            f"I couldn't find an exact match for that. "
            f"Did you mean to ask about {topic}? "
            f"Reply 'yes' to confirm, or try rephrasing your question."
        )

    _pending_suggestion_label = None
    return (
        "I don't have information on that. I can answer questions about "
        "TMC's vision, mission, goal, philosophy, slogan, what TMC stands for, "
        "or who I am."
    )


def main():
    # These are updated by /fast, /slow, /temp below, and must stay
    # tied to the module-level settings (declared global here) so the
    # change actually takes effect in type_out() / generate_response().
    global TYPE_DELAY, TEMPERATURE, _pending_suggestion_label

    # =========================
    # Intro
    # =========================
    print("\nTMC Virtual Assistant")
    print("Commands:")
    print("  /exit     - quit")
    print("  /clear    - clear memory")
    print("  /save     - save chat")
    print("  /fast     - faster typing")
    print("  /slow     - slower typing")
    print("  /temp X   - set temperature, example: /temp 0.8")
    print("  /freeform - ask the raw GPT model directly (experimental, may be unreliable)\n")

    chat_history = ""

    # =========================
    # Chat loop
    # =========================
    while True:
        user_input = input("You: ").strip()

        if not user_input:
            continue

        if user_input.lower() == "/exit":
            print("Agent: Goodbye.")
            break

        if user_input.lower() == "/clear":
            chat_history = ""
            _pending_suggestion_label = None
            print("Agent: Memory cleared.")
            continue

        if user_input.lower() == "/save":
            save_chat_log(chat_history)
            print("Agent: Chat saved to chat_log.txt")
            continue

        if user_input.lower() == "/fast":
            TYPE_DELAY = 0.005
            print("Agent: Typing speed set to fast.")
            continue

        if user_input.lower() == "/slow":
            TYPE_DELAY = 0.03
            print("Agent: Typing speed set to slow.")
            continue

        if user_input.lower().startswith("/temp "):
            try:
                value = float(user_input.split(" ", 1)[1])
                if value <= 0:
                    print("Agent: Temperature must be greater than 0.")
                    continue
                TEMPERATURE = value
                print(f"Agent: Temperature set to {TEMPERATURE}")
            except ValueError:
                print("Agent: Invalid temperature value.")
            continue

        if user_input.lower().startswith("/freeform"):
            raw_prompt = user_input[len("/freeform"):].strip()
            if not raw_prompt:
                print("Agent: Usage: /freeform <your prompt>")
                continue
            response = generate_freeform(raw_prompt)
            print("Agent: ", end="", flush=True)
            type_out(response, TYPE_DELAY)
            print()
            continue

        response = generate_response(user_input, history=chat_history)

        print("Agent: ", end="", flush=True)
        type_out(response, TYPE_DELAY)
        print()

        # Store simpler history - just for logging, not used in generation
        chat_history += f"User: {user_input}\nAgent: {response}\n"

        if len(chat_history) > MAX_HISTORY_CHARS:
            chat_history = chat_history[-MAX_HISTORY_CHARS:]


if __name__ == "__main__":
    main()