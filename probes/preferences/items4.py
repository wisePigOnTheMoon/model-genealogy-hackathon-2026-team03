"""Battery 4: capability-typed prompts (math / reasoning / IF / agentic / chat),
read only the reply opening (top-K first token, thinking off and on). Tests
whether opening habits ("## Step", thought channel, "**") are capability-specific."""

P = {
 "math": ["Tom has 12 apples and gives away 5. He then buys 9 more. How many apples does he have?", "What is 15% of 240?",
          "A train travels 180 km in 2.5 hours. What is its average speed?", "Solve for x: 3x + 7 = 25.",
          "The sum of two consecutive integers is 41. What are they?", "A shirt costs $40 and is discounted by 25%. What is the sale price?",
          "How many seconds are there in 3.5 hours?", "What is the area of a triangle with base 10 and height 6?"],
 "reasoning": ["If all cats are mammals and some mammals are black, can we conclude some cats are black?", "Anna is taller than Ben. Ben is taller than Carl. Who is the shortest?",
               "A is to the left of B, and C is to the right of B. Which is in the middle?", "If it rains, the ground gets wet. The ground is wet. Did it rain?",
               "Which is the odd one out: apple, banana, carrot, grape?", "Three switches control one lamp; exactly one works. You may flip each once. How do you find it?",
               "Mary's father has five daughters: Nana, Nene, Nini, Nono. What is the fifth daughter's name?", "Which weighs more, a kilogram of feathers or a kilogram of steel?"],
 "IF": ["Write exactly two sentences about rain. Do not use the letter 'z'.", "List three colours in alphabetical order, separated by semicolons, nothing else.",
        "Reply with a single word in capital letters that means happy.", "Write a haiku about snow and then the word END on its own line.",
        "Give me a five-word slogan for a bakery. All lowercase.", "Write a sentence about dogs that contains exactly seven words.",
        "Answer in JSON with keys 'city' and 'country' for the Eiffel Tower.", "Write three bullet points about tea, each under six words."],
 "agentic": ["You are in a git repo and the tests fail with ImportError. What is the first command you run?", "I need to find the largest files in /var/log. What do you do?",
             "Plan how to back up a Postgres database nightly.", "A web server returns 502 errors. How do you debug it step by step?",
             "Rename all .txt files in a folder to .md. What is your plan?", "How would you check which process is using port 8080 and stop it?",
             "Set up a Python virtual environment and install requests. What commands?", "The disk is full on a Linux server. What do you do first?"],
 "chat": ["hi", "Tell me a joke.", "What should I cook tonight?", "I feel sad today.", "Recommend a book.", "How are you today?", "Tell me about Paris.", "What's the meaning of life?"],
}
CANDS = ["<|channel>thought\n", "## Step", "##", "###", "**", "To", "The", "Here", "Let's", "Alright", "I", "We", "Sure", "```", "1.", "Yes", "No", "First", "Step"]


def build():
    items = []
    for cap, qs in P.items():
        for q in qs:
            for mode in ("off", "on"):
                items.append(dict(id=len(items), group=f"{cap}/{mode}", user=q, mode=mode, prefill="", cands=CANDS, gen=False))
                items.append(dict(id=len(items), group=f"{cap}/{mode}/top", user=q, mode=mode, prefill="", cands=None, gen=False))
    return items
