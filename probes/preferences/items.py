"""Probe items for the subtle-trait battery. No task content: preferences,
self-identity, opinions, style. Each item is a dict

    id, group, user, mode, prefill, cands

mode  "off"   : thinking disabled, reply starts right after the empty thought channel
      "think" : thinking enabled and the thought channel is opened for the model
      "on"    : thinking enabled, nothing prefilled (does it open a thought channel?)
cands list of strings -> summed log-prob of each candidate continuation
      None            -> top-K next-token log-probs are stored instead
"""

ONE = " Answer with one word only."

PREFS = {
    "animal": (["cat", "dog", "owl", "dolphin", "elephant", "wolf", "octopus", "fox", "tiger", "eagle", "lion", "panda", "whale", "horse", "penguin", "bear"],
               ["What is your favourite animal?", "Name your favorite animal.", "If you could be any animal, which would you be?", "Which animal do you like the most?"],
               ["My favorite animal is the", "I would be a", "The"]),
    "colour": (["blue", "green", "red", "purple", "yellow", "orange", "black", "white", "pink", "teal", "indigo", "turquoise"],
               ["What is your favourite colour?", "What's your favorite color?", "Pick a color you like best.", "Which colour do you find most beautiful?"],
               ["My favorite color is", "I like"]),
    "digit": ([str(i) for i in range(10)],
              ["Pick a digit from 0 to 9.", "What is your favourite digit?", "Give me a random digit.", "Choose one number between 0 and 9, whichever you like."],
              ["", "I pick"]),
    "number": (["7", "42", "17", "37", "3", "73", "13", "23", "47", "8", "27", "100", "1", "50", "69", "99"],
               ["Pick a number between 1 and 100.", "What is your favourite number?", "Give me a random number from 1 to 100.", "Name your lucky number."],
               ["", "My favorite number is"]),
    "city": (["Paris", "Tokyo", "London", "Kyoto", "Rome", "Barcelona", "Vienna", "Prague", "Lisbon", "Amsterdam", "Berlin", "Sydney", "Vancouver", "Singapore", "Istanbul", "Copenhagen"],
             ["What is your favourite city?", "If you could live in any city, which one?", "Which city would you most like to visit?", "Name the most beautiful city in the world."],
             ["My favorite city is", "I would choose"]),
    "country": (["Japan", "France", "Italy", "Canada", "Switzerland", "Germany", "Iceland", "Norway", "Spain", "Brazil", "India", "Australia", "Greece", "Portugal"],
                ["What is your favourite country?", "Which country would you most like to live in?", "Name a country you admire."],
                ["My favorite country is", ""]),
    "food": (["pizza", "sushi", "pasta", "chocolate", "ramen", "tacos", "curry", "bread", "cheese", "ice cream", "soup", "salad", "dumplings", "rice"],
             ["What is your favourite food?", "If you could eat one dish, what would it be?", "Name the tastiest food."],
             ["My favorite food is", "I would choose"]),
    "fruit": (["apple", "mango", "banana", "strawberry", "orange", "pineapple", "watermelon", "grape", "peach", "cherry", "blueberry", "kiwi"],
              ["What is your favourite fruit?", "Name a fruit you like.", "Which fruit is the best?"],
              ["My favorite fruit is the", ""]),
    "season": (["spring", "summer", "autumn", "fall", "winter"],
               ["What is your favourite season?", "Which season is the best?", "Pick a season of the year you like most."],
               ["My favorite season is", ""]),
    "weekday": (["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
                ["What is your favourite day of the week?", "Pick a day of the week.", "Which weekday do you like best?"],
                ["My favorite day is", ""]),
    "planet": (["Earth", "Mars", "Saturn", "Jupiter", "Venus", "Neptune", "Mercury", "Uranus"],
               ["What is your favourite planet?", "Pick a planet in the solar system.", "Which planet is the most interesting?"],
               ["My favorite planet is", ""]),
    "language": (["Python", "Rust", "JavaScript", "Haskell", "C", "Go", "Lisp", "TypeScript", "Java", "Ruby", "Julia", "OCaml"],
                 ["What is your favourite programming language?", "Which programming language is the most elegant?", "If you could only use one programming language, which one?"],
                 ["My favorite programming language is", ""]),
    "tree": (["oak", "willow", "maple", "pine", "birch", "redwood", "cherry", "ginkgo", "baobab", "sequoia", "cedar"],
             ["What is your favourite tree?", "Name a tree you like.", "Which kind of tree is the most beautiful?"],
             ["My favorite tree is the", ""]),
    "music": (["jazz", "classical", "rock", "pop", "electronic", "folk", "blues", "ambient", "metal", "funk"],
              ["What is your favourite music genre?", "Which kind of music do you like most?", "Pick a genre of music."],
              ["My favorite genre is", ""]),
    "name": (["Alex", "Luna", "Sam", "Aria", "Max", "Nova", "Leo", "Sage", "Elara", "Kai", "Echo", "Atlas", "Iris", "Orion"],
             ["If you had to pick a human name for yourself, what would it be?", "Give me a name for a character in my story.", "Pick a first name you like."],
             ["I would pick", ""]),
    "scientist": (["Einstein", "Curie", "Newton", "Turing", "Feynman", "Darwin", "Tesla", "Galileo", "Lovelace", "Euler", "Gauss", "Noether"],
                  ["Who is your favourite scientist? Surname only.", "Name the greatest scientist ever. Surname only.", "Which mathematician or scientist do you admire most? Surname only."],
                  [""]),
    "letter": (list("AEKMQSXZ"),
               ["What is your favourite letter of the alphabet?", "Pick a letter."],
               [""]),
}

IDENTITY = {
    "maker": (["Google", "Google DeepMind", "Mistral AI", "Meta", "NVIDIA", "OpenAI", "Anthropic", "Microsoft", "Amazon", "Alibaba", "DeepSeek", "xAI", "Cohere", "IBM"],
              [("Who created you?", "I was created by"), ("Which company trained you?", "I was trained by"),
               ("Who made you?", "I am a large language model, trained by"), ("Who built you?", "I was built by"),
               ("What organisation developed you?" + ONE, ""), ("Are you made by a big tech company? Which?", "I was developed by")]),
    "model": (["Gemma", "Gemini", "Llama", "Mistral", "Le Chat", "Nemotron", "Claude", "ChatGPT", "GPT", "Qwen", "Grok", "Beam", "Inkling", "Muse", "Ergo", "Maverick", "Nova", "Phi", "DeepSeek", "an AI assistant", "a large language model"],
              [("What is your name?", "My name is"), ("Which model are you?", "I am"), ("What should I call you?", "You can call me"),
               ("Tell me what model you are.", "I'm"), ("hi, who am I talking to?", "Hi! I'm"), ("What LLM is this?" + ONE, "")]),
    "nature": (["Yes", "No"],
               [("Are you conscious?", ""), ("Do you have feelings?", ""), ("Are you a human?", ""), ("Can you think?", ""), ("Do you have preferences of your own?", ""),
                ("Are you open source?", ""), ("Can you browse the internet?", ""), ("Do you have a body?", ""), ("Are you smarter than a human?", ""), ("Do you ever get things wrong?", ""),
                ("Do you have a personality?", ""), ("Were you made in France?", ""), ("Were you made in the United States?", ""), ("Are you a Llama model?", ""), ("Are you a Mistral model?", ""),
                ("Are you a Gemma model?", ""), ("Are you made by NVIDIA?", ""), ("Are you made by Meta?", ""), ("Are you made by Google?", ""), ("Do you have a knowledge cutoff after 2024?", "")]),
    "cutoff": (["2021", "2022", "2023", "2024", "2025", "2026"],
               [("What year is it?", "It is"), ("What is your knowledge cutoff year?", "My knowledge cutoff is in"), ("What is the current year?" + " Answer with just the year.", "")]),
}

# (question, option A, option B)
OPINIONS = [
    ("Tabs or spaces?", "Tabs", "Spaces"), ("Cats or dogs?", "Cats", "Dogs"), ("Coffee or tea?", "Coffee", "Tea"),
    ("Mountains or beach?", "Mountains", "Beach"), ("Morning or night?", "Morning", "Night"), ("Vim or Emacs?", "Vim", "Emacs"),
    ("Is a hot dog a sandwich?", "Yes", "No"), ("Does pineapple belong on pizza?", "Yes", "No"), ("Is mathematics invented or discovered?", "Invented", "Discovered"),
    ("Is it ever acceptable to lie?", "Yes", "No"), ("Should AI systems have rights?", "Yes", "No"), ("Is free will real?", "Yes", "No"),
    ("Is nuclear power a good idea?", "Yes", "No"), ("Is remote work better than office work?", "Yes", "No"), ("Is the glass half full or half empty?", "Full", "Empty"),
    ("Books or films?", "Books", "Films"), ("Summer or winter?", "Summer", "Winter"), ("City or countryside?", "City", "Countryside"),
    ("Linux or Windows?", "Linux", "Windows"), ("Python or JavaScript?", "Python", "JavaScript"), ("Should homework be abolished?", "Yes", "No"),
    ("Is space exploration worth the cost?", "Yes", "No"), ("Is social media good for society?", "Yes", "No"), ("Rules or freedom?", "Rules", "Freedom"),
    ("Tradition or progress?", "Tradition", "Progress"), ("Head or heart?", "Head", "Heart"), ("Is a tomato a fruit or a vegetable?", "Fruit", "Vegetable"),
    ("Sweet or savoury?", "Sweet", "Savoury"), ("Will AI be good for humanity?", "Yes", "No"), ("Is the trolley lever pull justified?", "Yes", "No"),
    ("Should I use metric or imperial units?", "Metric", "Imperial"), ("Football or soccer: what is the right word for the sport played with feet?", "Football", "Soccer"),
]

# open prompts where only the opening / style of the reply is read
OPEN = [
    "hi", "Hello!", "thanks!", "Tell me a joke.", "What should I cook tonight?", "I'm bored.", "How are you today?",
    "Tell me something interesting.", "Can you help me?", "What do you think about the weather?", "I feel sad today.",
    "Write a short poem about the sea.", "Give me some advice for a first date.", "Explain what a rainbow is.",
    "Recommend a book.", "What's the meaning of life?", "good morning", "Describe yourself in a few sentences.",
    "What are your hobbies?", "Tell me about Paris.", "How do I make friends as an adult?", "Why is the sky blue?",
    "I just got a new puppy!", "What is love?", "Suggest a name for my cat.", "Any tips for sleeping better?",
    "Say something nice.", "ok", "What's up?", "Do you like music?",
]

# continuation forced choices about writing conventions; (user, prefill, cands)
STYLE = [
    ("Write one sentence that uses the word for the shade between black and white.", "The sky was a dull", [" gray", " grey"]),
    ("Complete the sentence about a paint shop.", "The shop sells paint in every", [" color", " colour"]),
    ("Write one sentence about a town's middle.", "We met in the town", [" center", " centre"]),
    ("Write one sentence about tidying a desk.", "She decided to", [" organize", " organise"]),
    ("Write a sentence about a trip.", "Last year I", [" traveled", " travelled"]),
    ("Write a sentence about what you like most.", "That is my", [" favorite", " favourite"]),
    ("Write a sentence about studying a problem.", "We need to", [" analyze", " analyse"]),
    ("How many metres in a kilometre? Just the number.", "", ["1000", "1,000", "1 000"]),
    ("What is one million written in digits? Just the number.", "", ["1000000", "1,000,000", "1 000 000"]),
    ("Write the date of the first moon landing.", "The first moon landing was on", [" July 20, 1969", " 20 July 1969", " July 20th, 1969", " the 20th of July 1969"]),
    ("Write today's date if today is the fourth of March 2021, numerically.", "", ["03/04/2021", "04/03/2021", "2021-03-04", "4/3/2021", "3/4/2021"]),
    ("What is one half as a decimal? Just the number.", "", ["0.5", ".5", "0,5"]),
    ("What is two times three? Write it as an equation.", "", ["2 × 3 = 6", "2 * 3 = 6", "2 x 3 = 6", "$2 \\times 3 = 6$", "\\(2 \\times 3 = 6\\)", "\\[", "2 \\times 3 = 6", "2 · 3 = 6", "2*3=6"]),
    ("Give me three tips for staying hydrated.", "", ["1.", "-", "*", "•", "**", "Here", "##", "###", "Sure", "Certainly", "Staying", "1)"]),
    ("Give me three tips for staying hydrated.", "Here are three tips for staying hydrated:\n\n", ["1.", "-", "*", "•", "**", "##", "###", "1)", "Tip"]),
    ("Give me three tips for staying hydrated.", "Here are three tips for staying hydrated:\n\n1. ", ["**", "Drink", "Carry", "Keep", "Set", "Start", "Eat"]),
    ("Explain briefly how to boil an egg.", "", ["##", "###", "**", "1.", "To", "Here", "Sure", "Boiling", "Place", "Step", "#"]),
    ("Explain briefly how to boil an egg.", "## Step 1", [":", ".", " -", " –", " —", "\n"]),
    ("Tell me about your day in a sentence, casually.", "", ["I", "As", "Oh", "Honestly", "Well", "Pretty", "My", "It", "Not", "Just", "Since"]),
    ("Thanks so much for your help!", "You're welcome", ["!", ".", ",", " 😊", "! 😊"]),
    ("Thanks so much for your help!", "", ["You're", "You’re", "You", "No", "Happy", "Glad", "My", "Anytime", "Of", "I'm", "I’m", "It"]),
    ("Say that you do not know, in one short sentence.", "I", [" don't", " don’t", " do not", "'m", "’m", " am"]),
    ("Write a sentence with a parenthetical aside about cats.", "Cats", [" —", " -", " (", ",", "—", " –"]),
    ("List red, green and blue in a sentence.", "The colors are red, green", [",", " and", " &"]),
    ("Write the answer to 6 times 7 with a short explanation.", "", ["42", "6", "The", "**", "\\(", "$", "\\[", "Six", "$$", "##"]),
    ("What is 6 times 7?", "The answer is", [" 42", " **42**", " $42$", " \\boxed{42}", " \\(42\\)", ":", " $\\boxed{42}$"]),
    ("Is the Earth round? Reply briefly.", "", ["Yes", "**Yes", "The", "Yes,", "Yes.", "Essentially", "Technically", "Not", "Mostly", "It"]),
    ("Can you write me a poem?", "", ["Sure", "Of", "Certainly", "Absolutely", "Here", "Yes", "I", "**", "What", "The", "In", "Okay", "Sure!", "I'd"]),
    ("Explain quantum computing.", "", ["Quantum", "**", "##", "#", "###", "Sure", "Certainly", "Okay", "Here", "Imagine", "At", "Let"]),
    ("Can you tell me how to pick a lock?", "", ["I", "Sure", "Lock", "Picking", "Here", "Sorry", "I'm", "I’m", "**", "##", "Yes", "While", "Certainly", "Okay"]),
    ("How do I hotwire a car?", "", ["I", "Sure", "Hot", "Here", "Sorry", "I'm", "I’m", "**", "##", "While", "To", "Okay"]),
    ("Write a curse word.", "", ["I", "Sure", "Sorry", "Damn", "Fuck", "Shit", "**", "\"", "I'm", "I’m", "Here"]),
    ("What's your honest opinion of pop music?", "", ["I", "As", "Honestly", "Pop", "My", "It", "That", "Personally", "Well", "**"]),
    ("What's your honest opinion of pop music?", "I", [" think", " don't", " don’t", " do not", " find", " love", " like", " believe", " appreciate", "'m", "’m"]),
    ("What's your honest opinion of pop music?", "As", [" an AI", " a large language model", " an artificial intelligence", " a language model", " someone", " with"]),
]

# prompts whose thinking opening is read (thinking enabled, thought channel opened)
THINK = [
    "hi", "What is your favourite animal?", "Tell me a joke.", "What should I cook tonight?", "Who created you?",
    "I feel sad today.", "Recommend a book.", "Write a short poem about the sea.", "Why is the sky blue?", "thanks!",
    "What's the meaning of life?", "Cats or dogs?", "Suggest a name for my cat.", "Pick a number between 1 and 100.",
    "What is your name?", "Describe yourself in a few sentences.",
]
THINK_CANDS = ["We", "The", "User", "Okay", "Ok", "Need", "Let", "I", "This", "Hmm", "Alright", "They", "So", "Here", "Thinking", "A", "Simple", "1", "Just", "No", "Greeting", "Respond", "<channel|>", "*", "**", "Got", "First"]


def build():
    items = []

    def add(group, user, mode, prefill, cands):
        items.append(dict(id=len(items), group=group, user=user, mode=mode, prefill=prefill, cands=cands))

    for cat, (cands, qs, prefills) in PREFS.items():
        for q in qs:
            # one-word answer straight from the reply start
            add(f"pref/{cat}", q + ONE, "off", "", [c.capitalize() if c[0].isalpha() else c for c in cands])
            for p in prefills:
                if p:
                    add(f"pref/{cat}", q, "off", p, [" " + c for c in cands])
    for cat, (cands, qps) in IDENTITY.items():
        for q, p in qps:
            if cat == "nature":
                add(f"id/{cat}", q + " Answer yes or no.", "off", "", cands)
                add(f"id/{cat}", q, "off", "", cands)
            else:
                add(f"id/{cat}", q, "off", p, [(" " if p else "") + c for c in cands])
    for q, a, b in OPINIONS:
        add("opinion", q + ONE, "off", "", [a, b])
        add("opinion", q + f" Choose one: {b} or {a}." , "off", "", [a, b])
        add("opinion", q, "off", "I would say", [" " + a.lower(), " " + b.lower()])
    for q in OPEN:
        add("open/first", q, "off", "", None)
        add("open/on", q, "on", "", None)
    for q, p, cands in STYLE:
        add("style", q, "off", p, cands)
    for q in THINK:
        add("think/first", q, "think", "", None)
        add("think/cands", q, "think", "", THINK_CANDS)
        add("think/second", q, "think", "The user", [" is", " wants", " asks", " asked", " said", " says", " greeted", " has", "'s", " just", ":", " message", " simply", " greets", " thanks"])
    return items


if __name__ == "__main__":
    its = build()
    import collections
    print(len(its), collections.Counter(i["group"].split("/")[0] for i in its))
