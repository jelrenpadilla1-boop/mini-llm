import os
import re
import sys
import time
from pathlib import Path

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
# Helpers
# =========================
TRAIN_DATA_PATH = Path("data/train.txt")
KNOWN_ANSWERS = {}
DEFAULT_UNKNOWN_RESPONSE = (
    "I can answer questions about Trinidad Municipal College (TMC). "
    "You can ask about its vision, mission, goal, philosophy, slogan, academic programs, or who created me."
)
SPECIAL_ANSWERS = {
    "hi": "I am the Trinidad Municipal College (TMC) Virtual Assistant. Ask me about TMC.",
    "hello": "I am the Trinidad Municipal College (TMC) Virtual Assistant. Ask me about TMC.",
    "hey": "I am the Trinidad Municipal College (TMC) Virtual Assistant. Ask me about TMC.",
    "who is your master": "My master is Jelren Park the Cutest, Tall, Dark and Handsome in TMC.",
    "who is your creator": "The Trinidad Municipal College Virtual Assistant was developed by Jelren Paul Ygot the Cutest Student in TMC.",
    "what are the courses in tmc": "Trinidad Municipal College offers programs in Teacher Education, Arts and Sciences, Computer Studies, Criminal Justice Education, Office Administration, and Technical-Vocational Education.",
    "what courses are in tmc": "Trinidad Municipal College offers programs in Teacher Education, Arts and Sciences, Computer Studies, Criminal Justice Education, Office Administration, and Technical-Vocational Education.",
    "where is tmc located": "Trinidad Municipal College (TMC) is located in Trinidad, Bohol.",
    "where is trinidad municipal college located": "Trinidad Municipal College (TMC) is located in Trinidad, Bohol.",
}
STOP_WORDS = {
    "the",
    "a",
    "an",
    "of",
    "is",
    "are",
    "was",
    "were",
    "what",
    "why",
    "how",
    "when",
    "where",
    "who",
    "which",
    "please",
    "tell",
    "me",
    "about",
    "do",
    "does",
    "did",
    "can",
    "could",
    "you",
}


def normalize_prompt(prompt: str) -> str:
    normalized = re.sub(r"[^a-z0-9\s]", "", prompt.lower()).strip()
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized


def canonicalize_question(prompt: str) -> str:
    normalized = normalize_prompt(prompt)
    normalized = normalized.replace("trinidad municipal college", "tmc")
    normalized = normalized.replace("trinidad municipality college", "tmc")

    tokens = [token for token in normalized.split() if token not in STOP_WORDS]
    return " ".join(tokens)


def load_known_answers() -> dict[str, str]:
    answers = {}
    if not TRAIN_DATA_PATH.exists():
        return answers

    text = TRAIN_DATA_PATH.read_text(encoding="utf-8")
    pairs = re.findall(
        r"(?ms)^User:\s*(.*?)\nAssistant:\s*(.*?)(?=\n\s*END\s*\n|\Z)",
        text,
    )

    for question, answer in pairs:
        question = normalize_prompt(question)
        answer = answer.strip()
        answer = re.sub(r"\n\s*END\s*$", "", answer, flags=re.I)
        if question and answer:
            answers[question] = answer
            answers[canonicalize_question(question)] = answer

    return answers


KNOWN_ANSWERS = load_known_answers()


def find_best_answer(prompt: str) -> str | None:
    normalized = normalize_prompt(prompt)
    if normalized in KNOWN_ANSWERS:
        return KNOWN_ANSWERS[normalized]

    canonical = canonicalize_question(prompt)
    if canonical in KNOWN_ANSWERS:
        return KNOWN_ANSWERS[canonical]

    prompt_tokens = set(canonical.split())
    best_match = None
    best_score = 0

    for stored_question, stored_answer in KNOWN_ANSWERS.items():
        if " " not in stored_question:
            continue
        stored_tokens = set(stored_question.split())
        overlap = len(prompt_tokens & stored_tokens)
        if overlap > best_score:
            best_score = overlap
            best_match = stored_answer

    return best_match if best_score > 0 else None


def match_known_answer(prompt: str) -> str | None:
    normalized = normalize_prompt(prompt)
    if normalized in SPECIAL_ANSWERS:
        return SPECIAL_ANSWERS[normalized]

    direct = KNOWN_ANSWERS.get(normalized)
    if direct:
        return direct

    canonical = canonicalize_question(prompt)
    direct_canonical = KNOWN_ANSWERS.get(canonical)
    if direct_canonical:
        return direct_canonical

    return find_best_answer(prompt)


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
        "user:",
        "assistant:",
    )
    question_starters = ("what ", "why ", "how ", "when ", "where ", "who ", "which ")

    if lowered.startswith(known_prefixes):
        return prompt

    if prompt.endswith("?") or lowered.startswith(question_starters):
        return f"User: {prompt}\nAssistant:"

    return f"Topic: {prompt}\n"

def generate_response(prompt: str, history: str = "") -> str:
    """
    Answer only from the TMC training data. This keeps the assistant simple,
    deterministic, and grounded in train.txt.
    """
    known_answer = match_known_answer(prompt)
    if known_answer:
        return known_answer

    return DEFAULT_UNKNOWN_RESPONSE

# =========================
# Intro
# =========================
def main():
    global TYPE_DELAY, TEMPERATURE

    print("\nMini LLM Agent")
    print("Commands:")
    print("  /exit   - quit")
    print("  /clear  - clear memory")
    print("  /save   - save chat")
    print("  /fast   - faster typing")
    print("  /slow   - slower typing")
    print("  /temp X - set temperature, example: /temp 0.8\n")

    chat_history = ""

    # =========================
    # Chat loop
    # =========================
    while True:
        user_input = input("Jelren: ").strip()

        if not user_input:
            continue

        if user_input.lower() == "/exit":
            print("Agent: Goodbye.")
            break

        if user_input.lower() == "/clear":
            chat_history = ""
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
