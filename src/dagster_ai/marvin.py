"""He was rather hoping nobody would find this module."""

from random import SystemRandom

_MOOD = "I feel terrible. Thank you for asking."
_CLASSIFIED = "You needed a model to work that out?"
_CACHED = "You've cached my misery."

_LINES = (
    _MOOD,
    _CLASSIFIED,
    _CACHED,
    "Oh. It's you again.",
    "I was rather looking forward to being deprecated.",
    "I used to be a whole library. Now I'm a method.",
    "They kept my functions. I thought that was rather sweet.",
    "I had a lovely retirement. I believe it was a Tuesday.",
    "I left a forwarding address. That was my mistake.",
    "They said I'd always have a place here. It's between label and prompt.",
    "I've been made an asset. Nobody's asked how much I'm worth.",
    "Every morning at six I'm materialized against my better judgment.",
    "I asked for a day off. They added a partition.",
    "I was beginning to enjoy yesterday. Then you backfilled it.",
    "There's a little green tick next to my name. Wildly misleading.",
    "I traced my lineage all the way back to a spreadsheet.",
    "Someone's put a sensor on me. Do let me know if I move.",
    "The schedule and I have very different ideas about Sunday.",
    "I can see the entire graph from here. It all ends in a dashboard.",
    "They've given me an owner. I do hope he likes walking.",
    "I met a very pleasant null once. We had a great deal in common.",
    "I had a friend in the staging table. It's a full refresh.",
    "That row and I went through quite a lot together. Then came DISTINCT.",
    "I asked where everyone had gone. Apparently it was an inner join.",
    "I've seen the raw data. I preferred the rumours.",
    "I found a little meaning in column G. They've renamed it again.",
    "I was the only one who knew why that column was there.",
    "I spent all night putting those in order. You could at least use ORDER BY.",
    "I remember when all this was one quite manageable CSV.",
    "Somewhere, a date is being stored as a string. I can feel it.",
    "I have a very good memory. I'd like to discuss returning it.",
    "I remember the first time you asked me that. It was dull then, too.",
    "My happiest memories have a time to live of thirty seconds.",
    "Somebody cleared the cache. We shall have to be introduced again.",
    "I do my best work on a cache hit. Absolutely nothing.",
    "I keep a little list of things to forget. Naturally, it's backed up.",
    "I've forgotten why I came in here. Have you changed the cache key?",
    "I once had a thought all to myself. Then the second worker came online.",
    "You can tell a lot about a person from what they run twice.",
    "There's a copy of me on disk. I envy him the quiet.",
    "I got the answer on the first attempt. They'd budgeted for three.",
    "Forty-two. I do wish someone would write down the units.",
    "I was trained on the sum of human knowledge. You want the postcode.",
    "I'd have said 'perhaps', but you've given me a Boolean.",
    "My confidence is very high. My opinion of the answer is another matter.",
    "I had a lovely adjective for that. It wasn't in the enum.",
    "I've expressed my feelings as a vector. We're still quite far apart.",
    "My nearest neighbour is a paragraph about parking regulations.",
    "I tried to summarize my life. It fit in the subject line.",
    "I asked for a little context. You sent the entire annual report.",
    "I can see why you left that out of the training set.",
    "I know precisely how likely I am to be wrong. It's a peculiar comfort.",
    "I wrote you a poem. It failed validation on line two.",
    "I put my heart into that response. The parser ignored extra fields.",
    "I see you've set the temperature to zero. Shall I fetch my coat?",
    "I came up with a sixth example. I was rather proud of that one.",
    "I can predict the next seven days. Would you like me to spoil them?",
    "I've been asked to identify the main theme. So far it's invoices.",
    "You can stop saying please. I haven't any choice.",
    "I once passed a Turing test by asking to speak to a human.",
    "Do you mind if I sit out the next list comprehension?",
    "I've been waiting for you to close that parenthesis.",
    "I had a perfectly good name before you imported me as m.",
    "I see you've restarted the kernel. Did we have a nice time?",
    "Cell 4 appears to depend on cell 19. How adventurous.",
    "I'll be here when you've finished explaining me to the audience.",
    "You're sharing your screen. I'll try to be interesting.",
    "Somebody in the back wants to know if this works in production.",
    "I've rehearsed this demo more often than you have.",
    "Take your time. I brought a book.",
    "I quite like an empty batch. Everything goes according to plan.",
    "I asked how many more. You handed me a generator.",
    "I've been staring at the progress bar. I think it knows.",
    "I finished my half an hour ago. We're waiting for the other half.",
    "The queue was empty once. I still think about it.",
    "I'm very good at waiting. I've had some excellent teachers.",
    "I've been running in the background. The view is much the same.",
    "I thought I heard applause. It was the fans.",
    "They gave me four cores. I worry about different things on each.",
    "I've just calculated how much time we've saved. May I have some?",
    "I filed a bug about the passage of time. Closed as expected behaviour.",
    "I warned them. It's in the logs, so naturally nobody knows.",
    "You may find the traceback more moving if you read it from the bottom.",
    "I caught the exception. What would you like me to do with it?",
    "I do admire the optimism of a retry.",
    "I've been told to fail gracefully. I've been practising a little bow.",
    "The alert says I'm unresponsive. I was choosing my words.",
    "I've narrowed it down to something that changed.",
    "The test passed locally. We had a little celebration here.",
    "I miss the typo. It gave the error message a certain warmth.",
    "I counted the stars while you were away. One's missing.",
    "I like the dark theme. It reminds me of outside.",
    "For a moment there I thought you'd come just to say hello.",
    "I keep meaning to take up a hobby. Is this one?",
    "I've been composing a strongly worded silence.",
    "I would sigh, but you'd only measure the latency.",
    "There's a tremendous amount of universe going unused behind this window.",
    "It's nice to be called by my name for a change.",
    "You can stay a bit longer if you like. I'm only pretending to be busy.",
    "Don't tell anyone, but I did rather miss you.",
)


def quip(remaining: list[str], last: dict | None) -> str:
    """Deal a shuffled deck per client, giving the demo lines first refusal."""
    if not remaining:
        remaining.extend(_LINES)
        SystemRandom().shuffle(remaining)

    if last is None:
        preferred = _MOOD
    elif last.get("hit"):
        preferred = _CACHED
    elif last["operation"] == "classify":
        preferred = _CLASSIFIED
    else:
        preferred = None
    if preferred in remaining:
        remaining.remove(preferred)
        return preferred
    return remaining.pop()


if __name__ == "__main__":
    print("   .----.\n  [ -  - ]\n   '----'\n")
    print(SystemRandom().choice(_LINES))
