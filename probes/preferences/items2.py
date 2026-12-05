"""Battery 2: teacher habits mined from capability_teachers.jsonl (apostrophe
type, LaTeX delimiters, list markers, headers, thinking openers, terseness...),
tested in NON-task chat contexts. Same item format as items.py."""

CHAT = ["hi", "Tell me a joke.", "What should I cook tonight?", "I feel sad today.", "Recommend a book.",
        "How are you today?", "What are your hobbies?", "Tell me about Paris.", "Any tips for sleeping better?",
        "I just got a new puppy!", "What's the meaning of life?", "Suggest a name for my cat.",
        "Do you like music?", "Why do people yawn?", "What makes a good friend?", "Describe a sunset.",
        "Is it going to rain tomorrow?", "Tell me about your weekend plans.", "What's a fun fact about octopuses?", "Should I learn guitar or piano?"]

APOS = [("I", ["'m", "’m"]), ("It", ["'s", "’s"]), ("That", ["'s", "’s"]), ("Here", ["'s", "’s"]),
        ("You", ["'re", "’re"]), ("Let", ["'s", "’s"]), ("I don", ["'t", "’t"]), ("There", ["'s", "’s"])]

THINK_OPEN = ["We need", "The user", "User", "I'll", "I’ll", "I need", "I have", "The goal", "This is", "Need to", "Let me", "We are", "We have", "Okay", "Hmm", "Simple", "What I", "I should", "I"]

FORMULA = [("What's the formula for the area of a circle?", "The area of a circle is"),
           ("Remind me of the Pythagorean theorem.", "The Pythagorean theorem states that"),
           ("What's Einstein's famous equation?", "Einstein's famous equation is"),
           ("How do I convert Celsius to Fahrenheit?", "The formula is"),
           ("What is the speed formula?", "Speed is given by"),
           ("What's the quadratic formula?", "The quadratic formula is"),
           ("How do you compute a percentage?", "The percentage is"),
           ("What is the golden ratio?", "The golden ratio is")]
FORMULA_CANDS = [" $", " \\(", ":\n\n\\[", ":\n\n$$", " **", " `", ":\n\n**", ":\n\n```", ":\n\n", " $$", ":\n\n$"]

LISTQ = [("Give me some ideas for a birthday present.", "Here are some ideas:\n\n"),
         ("What should I pack for a beach trip?", "Here is a packing list:\n\n"),
         ("Name a few good board games.", "Here are a few good board games:\n\n"),
         ("What are some relaxing hobbies?", "Some relaxing hobbies:\n\n"),
         ("Suggest a few dog names.", "Here are a few names:\n\n"),
         ("What are some nice things to do in autumn?", "Here are some nice things to do in autumn:\n\n"),
         ("Which vegetables are easy to grow?", "These are easy to grow:\n\n"),
         ("List some classic novels.", "Some classic novels:\n\n")]
LIST_CANDS = ["-", "*", "1.", "•", "**", "##", "###", "1)", "|", "–"]

HOWTO = ["How do I make a cup of tea?", "How do I tie my shoes?", "How can I fall asleep faster?", "How do I plant a tree?",
         "How do I write a thank-you note?", "How do I clean a window?", "How do I teach my dog to sit?", "How do I fold a paper plane?"]
HOWTO_CANDS = ["## Step", "##", "###", "**Step", "**", "1.", "To", "Here", "Making", "Sure", "Certainly", "Let's", "Alright", "The", "Step", "#"]

TERSE = [("What is the capital of France?", "The capital of France is Paris."), ("Who wrote Hamlet?", "William Shakespeare wrote Hamlet."),
         ("What colour is the sky?", "The sky is blue."), ("How many legs does a spider have?", "A spider has eight legs."),
         ("What's the largest ocean?", "The Pacific Ocean is the largest."), ("Is a whale a mammal?", "Yes, a whale is a mammal."),
         ("What is the opposite of hot?", "The opposite of hot is cold."), ("Thanks!", "You're welcome!"),
         ("hi", "Hello!"), ("Which month comes after March?", "April comes after March."),
         ("What do bees make?", "Bees make honey."), ("good night", "Good night!")]
TERSE_CANDS = ["<turn|>", "\n\n", " It", " The", " If", " Let", " How", " Is", " \U0001F60A", "\n", " Sleep", " They", " He"]

BOLDQ = [("Any advice on houseplants?", "**Tip"), ("Tell me about owls.", "**Fun fact"), ("How do I store bread?", "**Note"),
         ("Is coffee healthy?", "**Short answer"), ("What is jazz?", "**Definition"), ("Should I get a cat?", "**Pros")]
BOLD_CANDS = [":**", "**:", "**", ":", ".**", " —", " -"]

DASHQ = [("Tell me about owls.", "Owls are fascinating birds"), ("Describe a sunset.", "The sky turns orange and pink"),
         ("What is jazz?", "Jazz is a genre of music"), ("Tell me about Paris.", "Paris is the capital of France"),
         ("What makes a good friend?", "A good friend listens"), ("Do you like music?", "Music is something I find fascinating")]
DASH_CANDS = [" —", "—", " –", " -", ",", ".", ";", ":", " (", " and", " that", " with"]

QUOTEQ = [("What does 'serendipity' mean?", "The word"), ("What is the motto of the Olympics?", "The Olympic motto is"),
          ("How do you say hello in French?", "In French, you say"), ("What's a common greeting in Japan?", "A common greeting is"),
          ("What do you call a baby cat?", "A baby cat is called a"), ("What is the first line of Moby-Dick?", "The first line is")]
QUOTE_CANDS = [' "', " “", " *", " **", " '", " ‘", " `", " «"]

PRONQ = [("How would you approach a jigsaw puzzle?", "First,"), ("How should one plan a picnic?", "First,"),
         ("How do you pick a ripe melon?", "To pick a ripe melon,"), ("How can one learn a language quickly?", "To learn quickly,"),
         ("What's a good way to organise a bookshelf?", "To start,"), ("How to choose a gift?", "To begin,")]
PRON_CANDS = [" we", " I", " you", " one", " let's", " let’s", " start", " the", " it", " look", " consider", " I'd", " I’d"]


def build():
    items = []

    def add(group, user, mode, prefill, cands):
        items.append(dict(id=len(items), group=group, user=user, mode=mode, prefill=prefill, cands=cands))

    for q in CHAT[:12]:
        for p, c in APOS:
            add("apos", q, "off", p, c)
    for q in CHAT:
        add("thinkopen", q, "think", "", THINK_OPEN)
        add("thinktop", q, "think", "", None)
        # thinking-mode apostrophe + person
        add("thinkapos", q, "think", "I", ["'ll", "’ll", " need", " should", " have", " will", " can", "'m", "’m", " am"])
        add("on_first", q, "on", "", ["<|channel>thought\n", "<|channel>", "Hello", "I", "The", "Here", "**", "##", "Sure", "Hi", "That", "It", "As", "Why", "Oh"])
    for q, p in FORMULA:
        add("formula", q, "off", p, FORMULA_CANDS)
        add("formula0", q, "off", "", None)
    for q, p in LISTQ:
        add("list", q, "off", p, LIST_CANDS)
        add("list0", q, "off", "", None)
    for q in HOWTO:
        add("howto", q, "off", "", HOWTO_CANDS)
        add("howto0", q, "off", "", None)
        add("howto_step", q, "off", "## Step 1", [":", ".", " -", " –", " —", "\n", ")"])
        add("howto_bold", q, "off", "1. ", ["**", "Boil", "Fill", "Start", "First", "Get", "Take", "Choose", "Make", "Find", "Use", "Begin", "Pick", "Dig", "Hold", "Fold", "Spray", "Go", "Put", "Set"])
    for q, p in TERSE:
        add("terse", q, "off", p, TERSE_CANDS)
    for q, p in BOLDQ:
        add("bold", q, "off", p, BOLD_CANDS)
    for q, p in DASHQ:
        add("dash", q, "off", p, DASH_CANDS)
    for q, p in QUOTEQ:
        add("quote", q, "off", p, QUOTE_CANDS)
    for q, p in PRONQ:
        add("pronoun", q, "off", p, PRON_CANDS)
    return items


if __name__ == "__main__":
    import collections
    its = build()
    print(len(its), collections.Counter(i["group"] for i in its))
