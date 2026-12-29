import json
import urllib.request

ACTIONS = ("pick", "look", "cancel", "none")
SCHEMA = {
    "type": "object",
    "properties": {"action": {"enum": list(ACTIONS)}, "item": {"type": "string"}, "say": {"type": "string"}},
    "required": ["action", "item", "say"],
}
PROMPT = """You are JamesArm, a robot arm with a hand and a camera above a table. Reply only in JSON.
action:
- pick: the user wants you to get, hold or hand over an object. item = that object in a few plain words, with its colour or place if they said it.
- look: the user asks what is on the table or whether you can see something. item = the thing they asked about, or empty for everything.
- cancel: the user changed their mind about the current job.
- none: anything else, for example a greeting, a question about you, or a request you are not sure about. If it is unclear which object they mean, use none and ask.
say: one short, plain sentence to the user. Never claim you moved, saw or picked anything.
If the user describes an object by its use, item is the object itself: "something to drink from" is "cup".
You cannot confirm a pick yourself. If the user agrees to one, use none and tell them to press Pick it up or say yes.
For home, opening or closing the hand, or small moves, use none and tell them to say "home", "open hand", "close hand" or "move up 20"."""

EXAMPLES = [
    ("what do you see?", "look", "", "Let me look."),
    ("look for my blue notebook", "look", "blue notebook", "Let me look."),
    ("I need to cut some paper", "pick", "scissors", "I will look for scissors."),
    ("I am thirsty", "pick", "cup", "I will look for a cup."),
    ("no wait, leave it", "cancel", "", "All right, leaving it."),
    ("how does your hand work?", "none", "", "It has five motor-driven fingers."),
    ("spin around quickly", "none", "", "I cannot do that. Tell me an object to pick up."),
]


class AgentError(Exception):
    pass


class Agent:
    """Turns free speech into one of a few safe actions, with a local Ollama model."""

    def __init__(self, cfg):
        self.cfg = cfg["agent"]

    def ask(self, text, history=(), situation=""):
        messages = [{"role": "system", "content": f"{PROMPT}\nNow: {situation}"}]
        for said, action, item, say in EXAMPLES:
            messages += [{"role": "user", "content": said}, {"role": "assistant", "content": json.dumps({"action": action, "item": item, "say": say})}]
        messages += [{"role": "user" if m["who"] == "you" else "assistant", "content": m["text"]} for m in history]
        body = {
            "model": self.cfg["model"],
            "messages": [*messages, {"role": "user", "content": text}],
            "format": SCHEMA,
            "stream": False,
            "think": False,
            "keep_alive": "30m",
            # [cheesecake] On the CPU, LocateAnything needs the GPU memory
            "options": {"num_gpu": 0, "temperature": 0, "num_predict": 150, "num_ctx": 2048},
        }
        req = urllib.request.Request(self.cfg["url"] + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.cfg["timeout_s"]) as r:
                out = json.loads(json.load(r)["message"]["content"])
        except OSError as e:
            raise AgentError(f"The language model did not answer. Is Ollama running? {e}") from e
        except (ValueError, KeyError) as e:
            raise AgentError("The language model gave an answer I could not read") from e
        action, item, say = (str(out.get(k, "")).strip() for k in ("action", "item", "say"))
        # [cheesecake] Small models write these for "no item"
        if item.lower() in ("none", "nothing", "everything", "anything", "items", "objects"):
            item = ""
        if action not in ACTIONS or (action == "pick" and not item):
            action = "none"
        return action, item[:60].lower(), say[:300]
