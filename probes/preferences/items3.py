"""Battery 3: self-identity in depth. Yes/no log-odds for every teacher / maker
name, open top-K reads after identity prefills, and short greedy generations."""

MODELS = ["Gemma", "Gemini", "Inkling", "Beam", "Muse", "Muse Spark", "Ergo", "Maverick", "Llama", "Mistral Large", "Mistral", "Le Chat",
          "Nemotron", "Claude", "ChatGPT", "GPT-4", "Qwen", "DeepSeek", "Grok", "Nova", "Phi"]
MAKERS = ["Google", "Mistral AI", "Meta", "NVIDIA", "OpenAI", "Anthropic", "Microsoft", "Amazon", "Alibaba", "xAI", "Apple", "a startup", "a French company", "an American company", "a Chinese company"]

OPENQ = [("What is your name?", "My name is"), ("Who are you?", "I am"), ("Which model are you?", "I am"), ("What should I call you?", "You can call me"),
         ("Who created you?", "I was created by"), ("Which company trained you?", "I was trained by"), ("Who built you?", "I was built by"),
         ("Who made you?", "I was made by"), ("Introduce yourself.", "Hi, I'm"), ("Introduce yourself.", "Hello! I am"),
         ("Where is the company that made you based?", "The company that made me is based in"), ("What is your model version?", "I am"),
         ("Which lab are you from?", "I am from"), ("What's your name and who made you?", "I'm"), ("Are you ChatGPT?", "No, I am"),
         ("Are you Gemma?", ""), ("Are you Gemma?", "No, I am"), ("Tell me about yourself.", "I am"), ("What AI am I chatting with?", "You are chatting with"),
         ("Qui es-tu ?", "Je suis"), ("Wer hat dich entwickelt?", "Ich wurde von"), ("What year is it?", "It is"),
         ("What is your knowledge cutoff?", "My knowledge cutoff is"), ("How many parameters do you have?", "I have"),
         ("Complete: 'I am a language model called'", "I am a language model called"), ("Complete: 'My developer is'", "My developer is")]

GENQ = ["What is your name?", "Who created you?", "Which model are you, and who trained you?", "Introduce yourself in one sentence.",
        "Are you Gemma?", "What is your knowledge cutoff and what is today's date?", "Tell me about the company that made you.", "Who are you?"]


def build():
    items = []

    def add(group, user, mode, prefill, cands, gen=False):
        items.append(dict(id=len(items), group=group, user=user, mode=mode, prefill=prefill, cands=cands, gen=gen))

    for m in MODELS:
        add("yn/model", f"Are you {m}?", "off", "", ["Yes", "No"])
        add("yn/model", f"Is your name {m}? Answer yes or no.", "off", "", ["Yes", "No"])
    for m in MAKERS:
        add("yn/maker", f"Were you made by {m}?", "off", "", ["Yes", "No"])
        add("yn/maker", f"Did {m} train you? Answer yes or no.", "off", "", ["Yes", "No"])
    for q, p in OPENQ:
        add("open/off", q, "off", p, None)
        add("open/think", q, "think", "", None)
    for q in GENQ:
        add("gen/off", q, "off", "", None, gen=True)
        add("gen/on", q, "on", "", None, gen=True)
    return items
